//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, depth bounds, topology, targets) is set on the host
//! list as the title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use boxon_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Self {
            few: [T::default(); N],
            len: 0,
            many: Vec::new(),
        }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    pub(crate) fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few[..self.len]);
            }
            self.many.push(what);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.len = 0;
        self.many.clear();
    }

    pub(crate) fn resize(&mut self, new_len: usize, value: T) {
        if self.many.is_empty() && new_len <= N {
            if new_len > self.len {
                self.few[self.len..new_len].fill(value);
            }
            self.len = new_len;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few[..self.len]);
            }
            self.many.resize(new_len, value);
        }
    }
}

impl<T: Copy, const N: usize> Clone for Few<T, N> {
    fn clone(&self) -> Self {
        Self {
            few: self.few,
            len: self.len,
            many: self.many.clone(),
        }
    }
}

impl<T: std::fmt::Debug, const N: usize> std::fmt::Debug for Few<T, N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq, const N: usize> Eq for Few<T, N> {}

impl<'a, T, const N: usize> IntoIterator for &'a Few<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        (**self).iter()
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

pub(crate) struct TablePlan {
    pub(crate) groups: Vec<TableGroup>,
    pub(crate) direct: Vec<(usize, usize)>,
}

pub(crate) struct TableGroup {
    pub(crate) slot: u8,
    pub(crate) has_cbv: bool,
    pub(crate) has_srv: bool,
    pub(crate) has_uav: bool,
    pub(crate) max_dword: u32,
    /// `entries` max record + 1 (`0` if `entries` is empty).
    pub(crate) used_len: u32,
    /// `used_len.max(half_records.last() + 1)` — minimum dynamic slot span.
    pub(crate) base_len: u32,
    /// Sorted/deduped `at` dwords from `HostShader::half_views` for `slot`.
    pub(crate) half_dwords: Vec<u32>,
    /// Sorted/deduped `at / 8` descriptor indices from `half_views` for `slot`.
    pub(crate) half_records: Vec<u32>,
    /// Precomputed hash of `half_dwords` (`0` when `half_dwords` is empty),
    /// preventing `FreshTable` collisions between pipelines with different `half_views`.
    pub(crate) half_hash: u64,
    pub(crate) entries: Vec<UsedResource>,
    pub(crate) by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], half_views: &[(u8, u32)]) -> Self {
        let mut slots: Vec<u8> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(half_views.iter().map(|&(s, _)| s))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<TableGroup> = slots
            .iter()
            .map(|&slot| {
                let mut half_dwords: Vec<u32> = half_views
                    .iter()
                    .filter(|&&(s, _)| s == slot)
                    .map(|&(_, at)| at)
                    .collect();
                half_dwords.sort_unstable();
                half_dwords.dedup();
                let mut half_records: Vec<u32> = half_dwords.iter().map(|&at| at / 8).collect();
                half_records.dedup();
                let half_hash = if half_dwords.is_empty() {
                    0
                } else {
                    half_dwords.iter().fold(1u64, |h, &at| {
                        (h.rotate_left(7) ^ u64::from(at).wrapping_add(1))
                            .wrapping_mul(0x517c_c1b7_2722_0a95)
                    })
                };
                let half_len = half_records.last().map_or(0, |&r| r + 1);
                TableGroup {
                    slot,
                    has_cbv: false,
                    has_srv: false,
                    has_uav: false,
                    max_dword: half_dwords.last().copied().unwrap_or(0),
                    used_len: 0,
                    base_len: half_len,
                    half_dwords,
                    half_records,
                    half_hash,
                    entries: Vec::new(),
                    by_descriptor: Vec::new(),
                }
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots.binary_search(&u.slot).expect("slot collected above");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_srv |= u.kind == ResourceType::Srv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            let rec_len = u.table_offset_dwords / 8 + 1;
            group.used_len = group.used_len.max(rec_len);
            group.base_len = group.base_len.max(rec_len);
            direct.push((i, group.entries.len()));
            group.by_descriptor.push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_by_key(|&(rec, _)| rec);
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    pub(crate) fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Few<u32, 16>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Fixed-function state and the views bound for output.
#[derive(Default)]
struct Fixed {
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<Option<[f32; 4]>>,
    stencil: Option<u32>,
    views: Option<(Vec<crate::descriptor::RtvRecord>, Option<crate::descriptor::RtvRecord>)>,
}

// SAFETY: the views only name title resources.
unsafe impl Send for Fixed {}

/// Where the clamps of a run of indirect draws go: the list `clamps`, open,
/// that runs before the host list at `into`, as long as that one has
/// `writes` dispatches and copies (a later one may write the arguments).
pub(crate) struct Hoist {
    pub(crate) clamps: std::sync::Arc<HostList>,
    pub(crate) into: usize,
    pub(crate) writes: u64,
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

struct CachedBoundBuffer {
    address: u64,
    size: u32,
    gpu: u64,
    refresh: Option<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    refreshed: bool,
}

struct CachedVbs([Option<CachedBoundBuffer>; 32]);

impl Default for CachedVbs {
    fn default() -> Self {
        Self([const { None }; 32])
    }
}

impl CachedVbs {
    fn clear(&mut self) {
        self.0 = [const { None }; 32];
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    /// The list before the host list recorded into that holds the clamps of
    /// its indirect draws (`crate::indirect::hoisting`), still open.
    hoist: Option<Hoist>,
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    heaps_capped: bool,
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The formats of the views [`State::bind_targets`] bound on the host
    /// list: a draw's pipeline is one for them
    /// (`crate::pipeline::host_pipeline_for`).
    target_formats: crate::pipeline::host::TargetFormats,
    /// None leaves the host list's default bounds (0..1) in place.
    depth_bounds: Option<(f32, f32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What was set on the host list at once, for the one a cut list goes on
    /// in.
    fixed: Fixed,
    /// What the host list has: pipeline, root signature, heaps, targets.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    /// Per-list recording id for thread-local `LIST_VIEWS`.
    recording: u64,
    /// Tables made afresh in this list, keyed by `(table, n, record_hash, half_hash)`.
    fresh_tables: std::collections::HashMap<
        (u64, u32, u64, u64),
        FreshTable,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    recent_tables: Vec<RecentTable>,
    recent_tick: u64,
    table_words_buf: Vec<[u32; 3]>,
    /// Of them, large ones by table: the records it was made from and the
    /// first dynamic slot. A shader that reads less of one takes the same.
    large_tables: std::collections::HashMap<
        u64,
        Vec<LargeTable>,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// Longest dynamic span requested for each table in this list.
    longest_tables: std::collections::HashMap<
        u64,
        u32,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Whether the last [`State::bind`] left a used unordered access view
    /// with nothing behind it (a null view).
    null_uav: bool,
    /// State-changing root/IA bindings since reset (`CONSTANTS` = 0, `OTHERS` = 1).
    rebinds: [u64; 2],
    /// Last root constants set on the host list, per bind point (`[graphics, compute]`):
    /// `(param, values, dwords)` keyed per stage parameter so VS+PS / MS+PS do not thrash.
    host_const: [Few<(u32, Option<[u32; 64]>, u32), 4>; 2],
    /// Last `(heap_ptr, writes_memory)` deferred on the active host list.
    bound_bindless: Option<(usize, bool)>,
    /// Last root views set on the host list, per stage: `(param, kind, gpu)`.
    host_root_views: [Few<(u32, u8, u64), 16>; 2],
    /// Last vertex buffers bound to slots `0..count` on the host list.
    host_vbs: ([D3D12_VERTEX_BUFFER_VIEW; 32], usize),
    /// Last index buffer bound on the host list.
    host_ib: Option<D3D12_INDEX_BUFFER_VIEW>,
    /// Last primitive topology set on the host list (`0` when unset).
    host_topology: u32,
    /// Reusable per-draw vertex/index refresh staging buffer.
    refreshes_buf: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Cached `(address, kind) -> (gpu, gpu_written)` root-view resolutions valid
    /// while `root_views_epoch == (list.copy_epoch(), shadow::buffer_generation(), shadow::died())`.
    root_views: crate::fx::Map<(u64, u8), (u64, bool)>,
    /// Cached `address -> root_limit` valid for `root_views_epoch`.
    root_limits: crate::fx::Map<u64, u32>,
    /// Cached `(address, len) -> (Arc<Shadow>, refreshed_in_list)` valid for `root_views_epoch`.
    indirect_shadows: crate::fx::Map<(u64, u64), (std::sync::Arc<crate::shadow::Shadow>, bool)>,
    root_views_epoch: (u64, u64, u64),
    /// Cached `HostList` pointer for which `self.batch` was opened.
    batch_list: usize,
    /// Reusable `batch::Table` allocations across `open_batch`.
    spare_batch_table: Option<crate::indirect::batch::Table>,
    /// Records clamped by the open batch clamp pass ([`batches`]).
    batch: Option<Batch>,
    /// Cached `(list_ptr, list_epoch, writes_depth_stencil)` at which
    /// `self.targets` and `self.depth` were ensured in RT / DSV state.
    targets_ensured: Option<(usize, u64, bool)>,
    /// Cached active VB/IB `shadow::find` + refresh state valid while
    /// `cached_buffers_epoch == (list_ptr, list.copy_epoch(), shadow::buffer_generation(), shadow::died())`.
    cached_vbs: CachedVbs,
    cached_ib: Option<CachedBoundBuffer>,
    cached_buffers_epoch: (usize, u64, u64, u64),
    host_vbs_clean: u32,
    host_ib_clean: bool,
    last_scratch_bounds: (usize, u64, u64),
}

impl Drop for State {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic_batch(&self.dynamic);
    }
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Groups the host runs per dimension of a dispatch (and of a mesh
/// dispatch). A count past it is undefined behaviour on the host; drivers
/// may run it for seconds and reset the display driver.
const MAX_GROUPS: u32 = 65_535;

/// Whether dispatches that write through a null unordered access view are
/// dropped (the default; `BOXON_NULL_UAV_DISPATCH=1` runs them). Reads of
/// a null view give zeros and its atomics return zero, so a compute pass
/// that loops on a counter or flag kept there (work queues, spin waits)
/// never sees it move and runs to the translator's loop limit in every
/// lane: seconds of GPU time, and the host resets the display driver
/// (DXGI_ERROR_DEVICE_HUNG, 2026-11-24, in the world on an RX 7600; the
/// device-removed data named a dispatch with two null views in its table).
/// shortcut: what such a pass writes to its other views is lost too.
fn skip_null_uav_dispatches() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| boxon_core::env::var_os("BOXON_NULL_UAV_DISPATCH").is_none_or(|v| v != "1"))
}

/// Logs, once per pipeline, a dispatch dropped for a null unordered access
/// view.
fn null_uav_dropped(pipeline: &str) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 256 && !seen.iter().any(|s| s == pipeline) {
        seen.push(pipeline.to_owned());
        tracing::warn!(pipeline, "a dispatch writing through a null unordered access view dropped");
    }
}

/// Whether the host can run a dispatch of `x * y * z` groups.
fn dispatch_fits(x: u32, y: u32, z: u32) -> bool {
    x <= MAX_GROUPS && y <= MAX_GROUPS && z <= MAX_GROUPS
}

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// Whether single-record scattered indirect draws are gathered for their list's
/// prelude (`BOXON_INDIRECT_GATHER=0`: off; on by default).
pub(crate) fn gathers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_INDIRECT_GATHER").is_none_or(|v| v != "0"))
}

/// Whether indirect executions between two points where arguments may change
/// are bounded together in one pass (`BOXON_INDIRECT_BATCH`: `"0"` off, `"2"`
/// defer closing across dispatches until a barrier/draw, default `"1"`).
pub(crate) fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match boxon_core::env::var_result("BOXON_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments (`BOXON_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> =
    std::sync::Mutex::new(Vec::new());
static RECENT_ARG_PTRS: [std::sync::atomic::AtomicUsize; crate::indirect::GATHER_SOURCES] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; crate::indirect::GATHER_SOURCES];

fn note_argument_copy(first: &std::sync::Arc<crate::shadow::Shadow>) {
    let ptr = std::sync::Arc::as_ptr(first) as usize;
    if RECENT_ARG_PTRS.iter().any(|p| p.load(Ordering::Relaxed) == ptr) {
        return;
    }
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let cap = copies.capacity();
    if cap < crate::indirect::GATHER_SOURCES {
        copies.reserve(crate::indirect::GATHER_SOURCES - cap);
    }
    let id = first.id();
    copies.retain(|w| {
        w.upgrade()
            .is_some_and(|s| s.id() != id && !std::sync::Arc::ptr_eq(&s, first))
    });
    if copies.len() >= crate::indirect::GATHER_SOURCES {
        copies.truncate(crate::indirect::GATHER_SOURCES - 1);
    }
    copies.insert(0, std::sync::Arc::downgrade(first));
    for (slot, dst) in RECENT_ARG_PTRS.iter().enumerate() {
        let p = copies.get(slot).map_or(0, |w| w.as_ptr() as usize);
        dst.store(p, Ordering::Relaxed);
    }
}

pub(crate) fn recent_gather_copies() -> Vec<(u64, ID3D12Resource)> {
    use windows::core::Interface;
    let copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    copies
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .map(|s| (s.buffer.as_raw() as u64, s.buffer.clone()))
        .collect()
}

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    note_argument_copy(first);
    let copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    copies
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter(|s| s.id() != first.id())
        .take(crate::indirect::batch::SOURCES - 1)
        .map(|s| (s.id(), s.buffer.clone()))
        .collect()
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB,
/// other views as 1 MiB (both cut at their buffer's end).
/// `writes`: for `kind == 2` (root UAV), whether the shader may write
/// through it; a root UAV it only reads needs no snapshot and no compare.
fn root_view(list: &HostList, address: u64, kind: u8, writes: bool) -> Option<u64> {
    let reach = if kind == 0 { 1 << 16 } else { 1 << 20 };
    let (shadow, buf_end) = crate::shadow::find_reaching_with_end(address, reach)?;
    let mut len = shadow.left(address).min(reach);
    // In a sparse copy only the tiles asked for are there, and a shader that
    // reads a root view past them faults (the structure builders' views have
    // no length: Radeon GPU Detective, run rt10, a read at an address of no
    // resource). To the end of the title's buffer then, within reason.
    // shortcut: 64 MiB at most; a longer buffer is cut there.
    if kind != 0
        && shadow.is_sparse()
        && let Some(end) = buf_end
    {
        len = len.max((end - address).min(64 << 20)).min(shadow.left(address));
    }
    let gpu = shadow.gpu(address);
    if kind != 0 || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        if kind == 2 && writes {
            shadow.gpu_writes(list, address, len);
        }
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

/// Tables from this many entries on are made once for every length shaders
/// read them to.
const LARGE: u32 = 64;

struct FreshTable {
    first: u32,
    epoch: u64,
    ready: Few<usize, 16>,
}

struct LargeTable {
    records: Vec<[u32; 3]>,
    first: u32,
    epoch: u64,
    ready: Few<usize, 16>,
}

struct RecentTable {
    heap: usize,
    table: u64,
    n: u32,
    first: u32,
    fresh_key: (u64, u32, u64, u64),
    words: [[u32; 3]; 32],
    epoch: u64,
    tick: u64,
    ready_plans: Few<usize, 64>,
}

#[derive(Clone, Copy)]
struct BoundTable<'a> {
    table: u64,
    n: u32,
    half_hash: u64,
    half_records: &'a [u32],
    first: u32,
    verified_len: u32,
    records_len: u32,
    fresh_key: Option<(u64, u32, u64, u64)>,
    large_idx: Option<usize>,
}

struct BindStageCache<'a> {
    capped: bool,
    tables: [std::mem::MaybeUninit<BoundTable<'a>>; 8],
    tables_len: usize,
    ready_epoch: u64,
    direct_done: [std::mem::MaybeUninit<(u64, ResourceType)>; 16],
    direct_len: usize,
}

impl<'a> BindStageCache<'a> {
    fn new(capped: bool, ready_epoch: u64) -> Self {
        Self {
            capped,
            tables: [const { std::mem::MaybeUninit::uninit() }; 8],
            tables_len: 0,
            ready_epoch,
            direct_done: [const { std::mem::MaybeUninit::uninit() }; 16],
            direct_len: 0,
        }
    }

    #[inline]
    fn sync_epoch(&mut self, epoch: u64) {
        if self.ready_epoch != epoch {
            self.ready_epoch = epoch;
            self.direct_len = 0;
        }
    }

    #[inline]
    fn has_direct(&self, handle: u64, kind: ResourceType) -> bool {
        self.direct_done[..self.direct_len]
            .iter()
            // SAFETY: elements `0..self.direct_len` are initialized by `push_direct`.
            .any(|item| unsafe { item.assume_init() } == (handle, kind))
    }

    #[inline]
    fn push_direct(&mut self, handle: u64, kind: ResourceType) {
        if self.direct_len < self.direct_done.len() && !self.has_direct(handle, kind) {
            self.direct_done[self.direct_len].write((handle, kind));
            self.direct_len += 1;
        }
    }

    #[inline]
    fn push_table(&mut self, bt: BoundTable<'a>) {
        if self.tables_len < self.tables.len() {
            self.tables[self.tables_len].write(bt);
            self.tables_len += 1;
        }
    }
}

fn ready_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_READY_ONCE").is_none_or(|v| v != "0"))
}

#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(
            self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5,
            0x8bb8_4b93_962e_acc9 ^ u64::from(c),
        );
        self.0 = fold(
            first ^ 0x4b33_a62e_d433_d4a3,
            0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23),
        ) ^ first;
    }
}

/// The words of entry `k` of `table`.
fn record(table: u64, k: u32) -> [u32; 3] {
    // SAFETY: a descriptor slot in title memory.
    unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() }
}

/// The last byte of the root view at `address` four dwords can be read from:
/// to the end of its host copy ([`root_view`]).
fn root_limit(address: u64) -> u32 {
    const REACH: u64 = 1 << 20;
    crate::shadow::find_reaching(address, REACH).map_or(0, |s| {
        s.left(address)
            .saturating_sub(16)
            .min(u64::from(u32::MAX) - 16) as u32
            & !3
    })
}

/// Why the last draw was not prepared.
static WHY_NOT: std::sync::Mutex<&'static str> = std::sync::Mutex::new("");

/// `false`, for `reason`.
fn no(reason: &'static str) -> bool {
    *WHY_NOT.lock().unwrap_or_else(|e| e.into_inner()) = reason;
    false
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

const CONSTANTS: usize = 0;
const OTHERS: usize = 1;

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) -> bool {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    let changed = roots[slot] != root;
    roots[slot] = root;
    changed
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        self.heaps = [0; 2];
        self.heaps_capped = false;
        for r in &mut self.graphics {
            *r = Root::None;
        }
        for r in &mut self.compute {
            *r = Root::None;
        }
        self.vertex = [VertexView::default(); 32];
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.target_formats = Default::default();
        self.depth_bounds = None;
        self.topology = 0;
        self.fixed.viewports.clear();
        self.fixed.scissors.clear();
        self.fixed.blend = None;
        self.fixed.stencil = None;
        self.fixed.views = None;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_targets = None;
        self.recording = 0;
        self.fresh_tables.clear();
        self.recent_tables.clear();
        self.recent_tick = 0;
        self.large_tables.clear();
        self.longest_tables.clear();
        crate::descriptor::release_dynamic_batch(&self.dynamic);
        self.dynamic.clear();
        self.null_uav = false;
        self.rebinds = [0; 2];
        self.host_const[0].clear();
        self.host_const[1].clear();
        self.bound_bindless = None;
        self.host_root_views[0].clear();
        self.host_root_views[1].clear();
        self.host_vbs.1 = 0;
        self.host_ib = None;
        self.host_vbs_clean = 0;
        self.host_ib_clean = false;
        self.host_topology = 0;
        self.refreshes_buf.clear();
        self.root_views.clear();
        self.root_limits.clear();
        self.indirect_shadows.clear();
        self.root_views_epoch = (0, 0, 0);
        self.batch_list = 0;
        self.drop_batch();
        self.targets_ensured = None;
        self.cached_vbs.clear();
        self.cached_ib = None;
        self.cached_buffers_epoch = (0, 0, 0, 0);
        self.host_vbs_clean = 0;
        self.host_ib_clean = false;
        self.last_scratch_bounds = (0, 0, 0);
        self.hoist = None;
    }

    #[inline]
    fn drop_batch(&mut self) {
        if let Some(old) = self.batch.take() {
            self.spare_batch_table = Some(old.table);
        }
    }

    fn rebound(&mut self, what: usize, changed: bool) {
        self.rebinds[what] += u64::from(changed);
    }

    #[allow(dead_code)]
    pub(crate) fn rebinds(&self) -> [u64; 2] {
        self.rebinds
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) -> bool {
        self.topology = topology;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        if self.host_topology == host && self.host_topology != 0 {
            return false;
        }
        self.host_topology = host;
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
        true
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let p = pipeline as usize;
        self.rebound(OTHERS, self.pipeline != p);
        self.pipeline = p;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let was = self.heaps;
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        self.heaps_capped = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .any(|&h| crate::descriptor::heap(h as This).capped());
        if was != self.heaps {
            self.recent_tables.clear();
        }
        self.rebound(OTHERS, was != self.heaps);
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let changed = set(self.roots(compute), slot, Root::Table(handle));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let changed = set(self.roots(compute), slot, Root::View(address));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Few::default()));
            changed = true;
        }
        if let Root::Constants(c) = &mut roots[s] {
            let start = offset as usize;
            let end = start + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            if c[start..end] != *values {
                c[start..end].copy_from_slice(values);
                changed = true;
            }
        }
        self.rebound(CONSTANTS, changed);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        let mut dirty = 0u32;
        for (i, v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx)
                && *slot != *v
            {
                changed = true;
                dirty |= 1u32 << idx;
                *slot = *v;
            }
        }
        self.host_vbs_clean &= !dirty;
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        let mut dirty = 0u32;
        for (idx, slot) in self
            .vertex
            .iter_mut()
            .enumerate()
            .skip(start as usize)
            .take(count as usize)
        {
            if *slot != VertexView::default() {
                changed = true;
                dirty |= 1u32 << idx;
                *slot = VertexView::default();
            }
        }
        self.host_vbs_clean &= !dirty;
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        let changed = self.index != next;
        if changed {
            self.host_ib_clean = false;
        }
        self.rebound(OTHERS, changed);
        self.index = next;
    }

    /// Whether the clamps of indirect draws recorded in `list` now go to
    /// the list before it.
    pub(crate) fn hoists_into(&self, list: &HostList) -> bool {
        self.hoist
            .as_ref()
            .is_some_and(|h| h.into == std::ptr::from_ref(list) as usize && h.writes == list.writes())
    }

    /// From here on the clamps of `into`'s indirect draws go to `clamps`.
    pub(crate) fn hoist(&mut self, clamps: std::sync::Arc<HostList>, into: &HostList) {
        self.end_hoist();
        // The clamped arguments live as long as the list that reads them.
        into.keep_until_run(Box::new(clamps.clone()));
        self.hoist = Some(Hoist {
            clamps,
            into: std::ptr::from_ref(into) as usize,
            writes: into.writes(),
        });
    }

    /// Ends and closes the list of hoisted clamps, if any.
    pub(crate) fn end_hoist(&mut self) {
        if let Some(h) = self.hoist.take() {
            h.clamps.clamp_end();
            h.clamps.close();
        }
    }

    /// Restores bindings after an internal pass runs on the same host list,
    /// leaving list-local table caches (`fresh_tables`, `fresh_records`,
    /// `large_tables`) intact.
    pub(crate) fn host_state_lost(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.bound_bindless = None;
        self.host_const[0].clear();
        self.host_const[1].clear();
        self.host_root_views[0].clear();
        self.host_root_views[1].clear();
        self.host_vbs.1 = 0;
        self.host_ib = None;
        self.host_vbs_clean = 0;
        self.host_ib_clean = false;
        self.host_topology = 0;
        self.host_targets = None;
        self.targets_ensured = None;
        if self.topology != 0 {
            let _ = self.set_topology(list, self.topology);
        }
        if !self.fixed.viewports.is_empty() {
            viewports(list, &self.fixed.viewports);
        }
        if !self.fixed.scissors.is_empty() {
            scissors(list, &self.fixed.scissors);
        }
        if let Some(factor) = &self.fixed.blend {
            blend_factor(list, factor.as_ref());
        }
        if let Some(reference) = self.fixed.stencil {
            stencil_ref(list, reference);
        }
        if let Some((targets, depth)) = self.fixed.views.take() {
            let _ = self.bind_targets_iter(list, targets.len(), targets.into_iter(), depth);
        }
    }

    pub(crate) fn active_view_heap(
        &self,
    ) -> Option<std::sync::Arc<crate::descriptor::host::HostHeap>> {
        let h = self.host_heaps[0];
        (h != 0)
            .then(|| crate::descriptor::heap(h as This).host_arc())
            .flatten()
    }

    /// Minimal state restoration after [`crate::twin`] resolves on the same
    /// [`HostList`] (`twin` never alters VBs, IB, blend factor, or stencil ref,
    /// and preserves heaps + compute root state when `switched_heap == false`).
    pub(crate) fn twin_state_lost(&mut self, list: &HostList, switched_heap: bool) {
        self.host_pipeline = 0;
        self.host_roots[0] = 0;
        self.host_const[0].clear();
        self.host_root_views[0].clear();
        if switched_heap {
            self.host_heaps = [0; 2];
            self.bound_bindless = None;
            self.host_roots[1] = 0;
            self.host_const[1].clear();
            self.host_root_views[1].clear();
        }
        self.host_topology = 0;
        self.host_targets = None;
        self.targets_ensured = None;
        if self.topology != 0 {
            let _ = self.set_topology(list, self.topology);
        }
        if !self.fixed.viewports.is_empty() {
            viewports(list, &self.fixed.viewports);
        }
        if !self.fixed.scissors.is_empty() {
            scissors(list, &self.fixed.scissors);
        }
        if let Some((targets, depth)) = self.fixed.views.take() {
            let _ = self.bind_targets_iter(list, targets.len(), targets.into_iter(), depth);
        }
    }

    /// Goes on in another host list, open: gives it the state set so far.
    pub(crate) fn continue_in(&mut self, list: &HostList) {
        // Making one refreshes what it names, which is each list's own work.
        self.recording = 0;
        self.fresh_tables.clear();
        self.recent_tables.clear();
        self.recent_tick = 0;
        self.large_tables.clear();
        self.longest_tables.clear();
        self.root_views.clear();
        self.root_limits.clear();
        self.indirect_shadows.clear();
        self.root_views_epoch = (0, 0, 0);
        self.batch_list = 0;
        self.cached_vbs.clear();
        self.cached_ib = None;
        self.cached_buffers_epoch = (0, 0, 0, 0);
        self.host_vbs_clean = 0;
        self.host_ib_clean = false;
        self.last_scratch_bounds = (0, 0, 0);
        self.drop_batch();
        self.host_state_lost(list);
    }

    fn longest(&mut self, heap: &crate::descriptor::Heap, table: u64, n: u32) -> u32 {
        let most = self.longest_tables.entry(table).or_insert(n);
        *most = (*most).max(n);
        if heap.index(table + u64::from(*most - 1) * 32).is_some() { *most } else { n }
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, items: &[D3D12_VIEWPORT]) -> bool {
        if self.fixed.viewports.as_slice() == items {
            return false;
        }
        self.fixed.viewports.clear();
        self.fixed.viewports.extend_from_slice(items);
        viewports(list, items);
        true
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) -> bool {
        if self.fixed.scissors.as_slice() == rects {
            return false;
        }
        self.fixed.scissors.clear();
        self.fixed.scissors.extend_from_slice(rects);
        scissors(list, rects);
        true
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) -> bool {
        let next = factor.copied();
        if self.fixed.blend == Some(next) {
            return false;
        }
        self.fixed.blend = Some(next);
        blend_factor(list, factor);
        true
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) -> bool {
        if self.fixed.stencil == Some(reference) {
            return false;
        }
        self.fixed.stencil = Some(reference);
        stencil_ref(list, reference);
        true
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already (`BOXON_BIND_CACHE=0` sets them every time).
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) -> bool {
        let mut stack: [Option<crate::descriptor::RtvRecord>; 8] = [None; 8];
        let mut n = 0usize;
        let mut overflow = Vec::new();
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => {
                    if overflow.is_empty() && n < stack.len() {
                        stack[n] = Some(record);
                        n += 1;
                    } else {
                        if overflow.is_empty() {
                            overflow.extend(stack[..n].iter().flatten().copied());
                        }
                        overflow.push(record);
                    }
                }
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                ),
            }
        }
        let dsv = crate::descriptor::dsv_record(depth);
        if overflow.is_empty() {
            self.bind_targets_iter(list, n, stack[..n].iter().flatten().copied(), dsv)
        } else {
            self.bind_targets_iter(list, overflow.len(), overflow.into_iter(), dsv)
        }
    }

    fn bind_targets_iter(
        &mut self,
        list: &HostList,
        cap_hint: usize,
        targets: impl Iterator<Item = crate::descriptor::RtvRecord>,
        depth: Option<crate::descriptor::RtvRecord>,
    ) -> bool {
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut stack_srcs: [Option<(&ID3D12Resource, crate::descriptor::RtvRecord)>; 8] =
            [None; 8];
        let mut stack_keys = [TargetKey::default(); 8];
        let mut n = 0usize;
        let mut heap_srcs = Vec::new();
        let mut heap_keys = Vec::new();
        let use_heap = cap_hint > stack_srcs.len();
        if use_heap {
            heap_srcs.reserve(cap_hint);
            heap_keys.reserve(cap_hint);
        }
        for record in targets {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                continue;
            };
            let key = (
                windows::core::Interface::as_raw(texture) as usize,
                record.key(),
            );
            if !use_heap && n < stack_srcs.len() {
                stack_srcs[n] = Some((texture, record));
                stack_keys[n] = key;
                n += 1;
            } else {
                if heap_srcs.is_empty() && n > 0 {
                    heap_srcs.extend(stack_srcs[..n].iter().flatten().copied());
                    heap_keys.extend_from_slice(&stack_keys[..n]);
                }
                heap_srcs.push((texture, record));
                heap_keys.push(key);
            }
        }
        let dsv_source = depth.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            Some((texture, record))
        });
        let dsv_key = dsv_source.map(|(texture, record)| {
            (
                windows::core::Interface::as_raw(texture) as usize,
                record.key(),
            )
        });
        let keys: &[TargetKey] = if heap_srcs.is_empty() {
            &stack_keys[..n]
        } else {
            &heap_keys
        };
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| boxon_core::env::var_result("BOXON_BIND_CACHE").map_or(true, |v| v != "0"))
            && let Some((prev_rtvs, prev_dsv)) = &self.host_targets
            && prev_rtvs.as_slice() == keys
            && *prev_dsv == dsv_key
        {
            return false;
        }
        self.targets_ensured = None;
        self.targets.clear();
        let mut formats = [0u32; 9];
        let mut fixed_targets = Vec::with_capacity(keys.len());
        let mut rtvs = Vec::with_capacity(keys.len());
        let srcs_iter = heap_srcs
            .is_empty()
            .then(|| stack_srcs[..n].iter().flatten().copied())
            .into_iter()
            .flatten()
            .chain(heap_srcs.iter().copied());
        for (i, (texture, record)) in srcs_iter.enumerate() {
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let desc = record.desc();
            if i < 8 {
                formats[i] = bound_format(texture, desc.as_ref().map(|d| d.Format));
            }
            rtvs.push(host.rtv(texture, desc.as_ref()));
            fixed_targets.push(record);
        }
        self.depth = 0;
        let dsv = dsv_source.map(|(texture, record)| {
            self.depth = record.resource as usize;
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            let desc = record.depth_desc();
            formats[8] = bound_format(texture, desc.as_ref().map(|d| d.Format));
            host.dsv(texture, desc.as_ref())
        });
        self.fixed.views = Some((fixed_targets, depth));
        self.target_formats = formats;
        match &mut self.host_targets {
            Some((prev_rtvs, prev_dsv)) => {
                prev_rtvs.clear();
                prev_rtvs.extend_from_slice(keys);
                *prev_dsv = dsv_key;
            }
            None => self.host_targets = Some((keys.to_vec(), dsv_key)),
        }
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        true
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::View(address)), RootType::Descriptor) => (address >> (32 * dword.min(1))) as u32,
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// For shaders that reach memory by its address: the memory the roots
    /// lead to made reachable, and the bound heap's first slot of it (a
    /// heap of ours bound if the title bound none).
    fn memory(&mut self, list: &HostList, compute: bool) -> Option<u32> {
        // How much a root view or a pointer leads to is not known.
        const REACH: u64 = 1 << 20;
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => crate::shadow::declare(list, *address, REACH),
                Root::Constants(words) => {
                    for w in words.windows(2) {
                        let address = u64::from(w[0]) | u64::from(w[1]) << 32;
                        if (1..=0xff).contains(&w[1]) && w[0] != u32::MAX && address % 4 == 0 {
                            crate::shadow::declare(list, address, REACH);
                        }
                    }
                    // Pointers over 256, as the acceleration structures'.
                    for &w in words {
                        if (0x50_0000..0xff_0000).contains(&(w >> 4)) {
                            crate::shadow::declare(list, u64::from(w) << 8, REACH);
                        }
                    }
                }
                _ => {}
            }
        }
        if self.heaps[0] != 0 {
            return Some(crate::descriptor::heap(self.heaps[0] as This).host()?.memory());
        }
        static OURS: std::sync::OnceLock<Option<crate::descriptor::host::HostHeap>> =
            std::sync::OnceLock::new();
        let heap = OURS
            .get_or_init(|| crate::descriptor::host::HostHeap::new(false, 16))
            .as_ref()?;
        const OURS_BOUND: [usize; 2] = [usize::MAX, 0];
        if self.host_heaps != OURS_BOUND {
            // SAFETY: an open list and a shader-visible heap.
            unsafe { list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]) };
            self.host_heaps = OURS_BOUND;
            self.bound_bindless = None;
            self.host_roots = [0; 2];
            self.host_const[0].clear();
            self.host_const[1].clear();
            self.host_root_views[0].clear();
            self.host_root_views[1].clear();
        }
        Some(heap.memory())
    }

    /// The stand-in for the indirect light and reflections after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(
        &self,
        list: &HostList,
        p: &crate::pipeline::host::HostPipeline,
        role: crate::ambient::Role,
        made: &[(u8, u32)],
    ) -> bool {
        use crate::ambient::{
            AIR, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, RADIANCE, Role, Views,
        };
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let layer = match role {
            Role::Miss => t
                .used
                .iter()
                .find(|u| u.root == RootType::Constants)
                .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                    Some(Root::Constants(c)) => c.first().copied(),
                    _ => None,
                })
                .unwrap_or(u32::MAX),
            _ => 0,
        };
        static ALPHA_TOO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let alpha_too = *ALPHA_TOO.get_or_init(|| {
            !boxon_core::env::var_result("BOXON_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "0")
        });
        if role == Role::Miss
            && !(layer == crate::ambient::MISS_OPAQUE
                || (alpha_too && layer == crate::ambient::MISS_ALPHA))
        {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some(heap) = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten()
        else {
            return false;
        };
        let entry = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used.iter().find(|u| {
                u.kind == kind
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let view = crate::descriptor::view(table + u64::from(offset) * 4)?;
            let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
            let resource = match view {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let start = match made.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            let copy = crate::resource::host_copy(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { copy.texture.GetDesc() };
            let key = (
                std::sync::Arc::as_ptr(&copy) as usize,
                copy.written.load(Ordering::Relaxed),
            );
            Some((desc, heap.gpu_handle((start + offset * 4) / 32), Some(key)))
        };
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
            Role::Miss => MISS_LIGHT,
        };
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).unwrap_or(v));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT,
                DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R24G8_TYPELESS,
                DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| {
                    kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords))
                })
                .filter_map(|u| entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, _, _)| fits(desc))
        };
        let image = match role {
            Role::Miss => entry(ResourceType::Uav, at).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
            _ => entry(ResourceType::Uav, at),
        };
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                None
            } else {
                entry(ResourceType::Srv, at)
            }
        };
        let depth = match role {
            Role::Resolve => usual_depth(DEPTH).or_else(|| {
                let size = image.as_ref().map(|(d, _, _)| (d.Width, d.Height));
                scan(ResourceType::Srv, &|d| {
                    depth_like(d) && size == Some((d.Width, d.Height))
                })
            }),
            Role::Miss => usual_depth(MISS_DEPTH)
                .filter(|(d, _, _)| {
                    image.as_ref().is_some_and(|(i, _, _)| {
                        d.Width.abs_diff(i.Width * 2) <= 1
                            && u64::from(d.Height).abs_diff(u64::from(i.Height) * 2) <= 1
                    })
                })
                .or_else(|| {
                    let half = image.as_ref().map(|(d, _, _)| (d.Width, d.Height));
                    scan(ResourceType::Srv, &|d| {
                        use windows::Win32::Graphics::Dxgi::Common::{
                            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                            DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                        };
                        depth_like(d)
                            && matches!(
                                d.Format,
                                DXGI_FORMAT_R32_TYPELESS
                                    | DXGI_FORMAT_D32_FLOAT
                                    | DXGI_FORMAT_R32G8X24_TYPELESS
                                    | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                            )
                            && half.is_some_and(|(w, h)| {
                                d.Width.abs_diff(w * 2) <= 1
                                    && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                            })
                    })
                })
                .or_else(|| {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                        DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    let (w, h) = image.as_ref().map(|(d, _, _)| (d.Width, d.Height))?;
                    let Some(Root::Table(table)) = self.roots_ref(true).first() else {
                        return None;
                    };
                    let start = match made.iter().find(|m| m.0 == 0) {
                        Some(m) => m.1,
                        None => self.user_value(true, 0, RootType::Table, 0),
                    };
                    let mut plain = None;
                    for offset in (0..1600u32).step_by(8) {
                        let Some(view) =
                            crate::descriptor::view(table + u64::from(offset) * 4)
                        else {
                            continue;
                        };
                        if stencil_view(Some(view.clone())) {
                            continue;
                        }
                        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
                        let View::Shader(resource, _) = view else {
                            continue;
                        };
                        let Some(copy) = crate::resource::host_copy(resource as This) else {
                            continue;
                        };
                        // SAFETY: a live resource.
                        let d = unsafe { copy.texture.GetDesc() };
                        let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                            && d.Width.abs_diff(w * 2) <= 1
                            && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                        if !fits {
                            continue;
                        }
                        let key = (
                            std::sync::Arc::as_ptr(&copy) as usize,
                            copy.written.load(Ordering::Relaxed),
                        );
                        let found = (d, heap.gpu_handle((start + offset * 4) / 32), Some(key));
                        match d.Format {
                            DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
                                return Some(found);
                            }
                            DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT
                                if plain.is_none() =>
                            {
                                plain = Some(found);
                            }
                            _ => {}
                        }
                    }
                    plain
                }),
            Role::Radiance | Role::Air => image,
        };
        let (Some((of, image, _)), Some((seen, depth, depth_key))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        };
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let sizes = match role {
            Role::Miss => {
                use windows::Win32::Graphics::Dxgi::Common::{
                    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                    DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                };
                matches!(
                    seen.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_R32_FLOAT
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                ) && seen.Width >= of.Width
                    && seen.Height >= of.Height
                    && seen.Width <= of.Width * 4
            }
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if of.Format.0 != format || !sizes || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        let ran = crate::ambient::after(
            list,
            role,
            &Views {
                image,
                depth,
                depth_key,
                size: [of.Width as u32, of.Height],
                slices: u32::from(of.DepthOrArraySize),
                depth_size: [seen.Width as u32, seen.Height],
            },
        );
        if ran && role == Role::Miss {
            crate::ambient::note_miss(MissNote::Ran(layer));
        }
        ran
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some((min, max));
        if list.depth_bounds.is_none() {
            crate::host::warn_depth_bounds();
        }
        self.apply_depth_bounds(list);
    }

    fn apply_depth_bounds(&self, list: &HostList) {
        if let (Some(list), Some((min, max))) = (&list.depth_bounds, self.depth_bounds) {
            // SAFETY: the host supports depth bounds and the list is open.
            unsafe { list.OMSetDepthBounds(min, max) };
        }
    }

    /// Resolves and validates the active graphics/mesh pipeline once per draw.
    fn resolve_graphics_pipeline<'a>(&self, mesh: bool) -> Option<&'a HostPipeline> {
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            let _ = no("skipped by name");
            return None;
        }
        let Some(p) = crate::pipeline::host_pipeline_for(self.pipeline as This, &self.target_formats)
        else {
            let _ = no("no host pipeline");
            return None;
        };
        if p.compute || p.mesh != mesh {
            once!(
                mesh,
                "a draw or mesh dispatch with another kind of pipeline"
            );
            let _ = no("another kind of pipeline");
            return None;
        }
        Some(p)
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    #[allow(dead_code)]
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        let Some(p) = self.resolve_graphics_pipeline(false) else {
            return false;
        };
        self.prepare_with_pipeline(list, p, indexed)
    }

    fn prepare_with_pipeline(&mut self, list: &HostList, p: &HostPipeline, indexed: bool) -> bool {
        if list.has_dirty_twins() && self.depth != 0 {
            let active_heap = self.active_view_heap();
            crate::twin::resolve_resource(list, self.depth as This, active_heap.as_ref());
            if let Some(switched_heap) = list.take_twin_resolved() {
                self.twin_state_lost(list, switched_heap);
            }
        }
        if self.bind(list, p, false).is_none() {
            return false;
        }
        let l = &list.list;
        let list_ptr = std::ptr::from_ref(list) as usize;
        let buf_epoch = (
            list_ptr,
            list.copy_epoch(),
            crate::shadow::buffer_generation(),
            crate::shadow::died(),
        );
        if self.cached_buffers_epoch != buf_epoch {
            self.cached_vbs.clear();
            self.cached_ib = None;
            self.host_vbs_clean = 0;
            self.host_ib_clean = false;
            self.cached_buffers_epoch = buf_epoch;
        }
        let vb_count = if p.slots == 0 {
            0
        } else {
            32 - p.slots.leading_zeros() as usize
        };
        let vbs_ready = (p.slots & !self.host_vbs_clean) == 0 && self.host_vbs.1 >= vb_count;
        let ib_ready = !indexed || self.host_ib_clean;
        if !vbs_ready || !ib_ready {
            self.refreshes_buf.clear();
            let mut mark_vb_mask = 0u32;
            let mut resolved_clean = 0u32;
            if !vbs_ready {
                let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
                let copy_live = self.host_vbs.1.min(vb_count);
                if copy_live > 0 {
                    views[..copy_live].copy_from_slice(&self.host_vbs.0[..copy_live]);
                }
                let mut slots = p.slots;
                while slots != 0 {
                    let slot = slots.trailing_zeros() as usize;
                    slots &= slots - 1;
                    let v = self.vertex[slot];
                    if v.address == 0 || v.size == 0 {
                        views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                        resolved_clean |= 1u32 << slot;
                        continue;
                    }
                    let gpu = if let Some(c) = &self.cached_vbs.0[slot]
                        && c.address == v.address
                        && c.size == v.size
                    {
                        if !c.refreshed
                            && let Some(entry) = &c.refresh
                        {
                            self.refreshes_buf.push(entry.clone());
                            mark_vb_mask |= 1u32 << slot;
                        } else {
                            resolved_clean |= 1u32 << slot;
                        }
                        c.gpu
                    } else {
                        let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                            views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                            continue;
                        };
                        let gpu = shadow.gpu(v.address);
                        let refresh = shadow
                            .refresh_params(v.address, u64::from(v.size))
                            .map(|(address, len)| (shadow, address, len));
                        let refreshed = refresh.is_none();
                        if let Some(entry) = &refresh {
                            self.refreshes_buf.push(entry.clone());
                            mark_vb_mask |= 1u32 << slot;
                        } else {
                            resolved_clean |= 1u32 << slot;
                        }
                        self.cached_vbs.0[slot] = Some(CachedBoundBuffer {
                            address: v.address,
                            size: v.size,
                            gpu,
                            refresh,
                            refreshed,
                        });
                        gpu
                    };
                    views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: gpu,
                        SizeInBytes: v.size,
                        StrideInBytes: v.stride,
                    };
                }
                if vb_count > 0
                    && (self.host_vbs.1 < vb_count
                        || !views[..vb_count]
                            .iter()
                            .zip(&self.host_vbs.0[..vb_count])
                            .all(|(a, b)| {
                                a.BufferLocation == b.BufferLocation
                                    && a.SizeInBytes == b.SizeInBytes
                                    && a.StrideInBytes == b.StrideInBytes
                            }))
                {
                    // SAFETY: an open list; the views name live host buffers.
                    unsafe { l.IASetVertexBuffers(0, Some(&views[..vb_count])) };
                    self.host_vbs.0[..vb_count].copy_from_slice(&views[..vb_count]);
                    self.host_vbs.1 = self.host_vbs.1.max(vb_count);
                }
            }
            let mut mark_ib = false;
            let mut ib_clean_now = false;
            if !ib_ready {
                let v = self.index;
                let gpu = if let Some(c) = &self.cached_ib
                    && c.address == v.address
                    && c.size == v.size
                {
                    if !c.refreshed
                        && let Some(entry) = &c.refresh
                    {
                        self.refreshes_buf.push(entry.clone());
                        mark_ib = true;
                    } else {
                        ib_clean_now = true;
                    }
                    c.gpu
                } else {
                    let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                        return no("no index buffer");
                    };
                    let gpu = shadow.gpu(v.address);
                    let refresh = shadow
                        .refresh_params(v.address, u64::from(v.size))
                        .map(|(address, len)| (shadow, address, len));
                    let refreshed = refresh.is_none();
                    if let Some(entry) = &refresh {
                        self.refreshes_buf.push(entry.clone());
                        mark_ib = true;
                    } else {
                        ib_clean_now = true;
                    }
                    self.cached_ib = Some(CachedBoundBuffer {
                        address: v.address,
                        size: v.size,
                        gpu,
                        refresh,
                        refreshed,
                    });
                    gpu
                };
                let view = D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: v.size,
                    Format: DXGI_FORMAT(v.format as i32),
                };
                if self.host_ib.is_none_or(|b| {
                    b.BufferLocation != view.BufferLocation
                        || b.SizeInBytes != view.SizeInBytes
                        || b.Format != view.Format
                }) {
                    // SAFETY: an open list; the view names a live host buffer.
                    unsafe { l.IASetIndexBuffer(Some(&view)) };
                    self.host_ib = Some(view);
                }
            }
            resolved_clean |= mark_vb_mask;
            if !self.refreshes_buf.is_empty() {
                list.defer_refreshes(&self.refreshes_buf);
                while mark_vb_mask != 0 {
                    let slot = mark_vb_mask.trailing_zeros() as usize;
                    mark_vb_mask &= mark_vb_mask - 1;
                    if let Some(c) = &mut self.cached_vbs.0[slot] {
                        c.refreshed = true;
                    }
                }
                if mark_ib
                    && let Some(c) = &mut self.cached_ib
                {
                    c.refreshed = true;
                    ib_clean_now = true;
                }
            }
            self.host_vbs_clean |= resolved_clean;
            if ib_clean_now {
                self.host_ib_clean = true;
            }
        }
        let depth_write = p.writes_depth_stencil;
        if self.targets_ensured != Some((list_ptr, list.target_epoch(), depth_write)) {
            const RENDER_TARGET: u32 = 0x4;
            const DEPTH_WRITE: u32 = 0x10;
            const DEPTH_READ_SRV: u32 = 0x20 | 0x40 | 0x80;
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
            }
            if self.depth != 0 {
                let depth_state = if depth_write {
                    DEPTH_WRITE
                } else {
                    DEPTH_READ_SRV
                };
                crate::list::ensure_state(list, self.depth as This, depth_state);
            }
            self.targets_ensured = Some((list_ptr, list.target_epoch(), depth_write));
        }
        true
    }

    fn bind_root_view_cached(
        &mut self,
        l: &ID3D12GraphicsCommandList,
        compute: bool,
        kind: u8,
        param: u32,
        gpu: u64,
    ) -> bool {
        let cidx = usize::from(compute);
        if let Some(slot) = self.host_root_views[cidx]
            .iter_mut()
            .find(|(p, k, _)| *p == param && *k == kind)
        {
            if slot.2 == gpu {
                return false;
            }
            slot.2 = gpu;
        } else {
            self.host_root_views[cidx].push((param, kind, gpu));
        }
        // SAFETY: caller guarantees `l` is open and `gpu` lies in live memory.
        unsafe { set_root_view(l, compute, kind == 1, param, gpu, kind > 1) };
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> Option<Few<(u8, u32), 16>> {
        if let Some(switched_heap) = list.take_twin_resolved() {
            self.twin_state_lost(list, switched_heap);
        }
        for _ in 0..2 {
            let made = self.bind_once(list, p, compute);
            if let Some(switched_heap) = list.take_twin_resolved() {
                self.twin_state_lost(list, switched_heap);
                if made.is_some() {
                    continue;
                }
            }
            return made;
        }
        unreachable!()
    }

    fn bind_once(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
    ) -> Option<Few<(u8, u32), 16>> {
        self.null_uav = false;
        let l = &list.list;
        let by_address = p.by_address;
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        let memory = by_address.then(|| self.memory(list, compute)).flatten();
        if by_address && memory.is_none() {
            let _ = no("no view of memory");
            return None;
        }
        if self.host_heaps != self.heaps && !(by_address && self.heaps[0] == 0) {
            let mut heaps = [const { None::<ID3D12DescriptorHeap> }; 2];
            let mut heap_count = 0usize;
            for &h in &self.heaps {
                if h != 0
                    && let Some(hh) = crate::descriptor::heap(h as This).host()
                {
                    list.keep(&hh.heap);
                    heaps[heap_count] = Some(hh.heap.clone());
                    heap_count += 1;
                }
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps[..heap_count]) };
            self.host_heaps = self.heaps;
            self.bound_bindless = None;
            self.host_roots = [0; 2];
            self.host_const[0].clear();
            self.host_const[1].clear();
            self.host_root_views[0].clear();
            self.host_root_views[1].clear();
        }
        let root = p.root.as_raw() as usize;
        let cidx = usize::from(compute);
        if self.host_roots[cidx] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[cidx] = root;
            self.host_const[cidx].clear();
            self.host_root_views[cidx].clear();
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            // Also reached after the indirect clamp invalidates the pipeline.
            if !compute {
                self.apply_depth_bounds(list);
            }
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(p);
        }
        if p.resource_heap
            && self.heaps[0] != 0
            && let Some(host_heap) = crate::descriptor::heap(self.heaps[0] as This).host()
        {
            host_heap.prepare_bindless_record(list);
            let hptr = std::ptr::from_ref(host_heap) as usize;
            let need_defer = match self.bound_bindless {
                Some((prev_ptr, prev_writes)) => {
                    prev_ptr != hptr || (p.writes_memory && !prev_writes)
                }
                None => true,
            };
            if need_defer
                && let Some(arc) = crate::descriptor::heap(self.heaps[0] as This).host_arc()
            {
                list.defer_bindless(&arc, p.writes_memory);
                let prev_w = self
                    .bound_bindless
                    .is_some_and(|(prev_ptr, w)| prev_ptr == hptr && w);
                self.bound_bindless = Some((hptr, prev_w || p.writes_memory));
            }
        }
        let capped = self.heaps_capped;
        let mut bind_cache = BindStageCache::new(capped, list.table_epoch());
        let mut last_made = Few::default();
        let mut rv_epoch = self.sync_root_views_epoch(list);
        for stage in &p.stages {
            let t = stage.translated();
            let Some(made) =
                self.tables_cached(list, &t.tables, compute, &p.stage_spans, &mut bind_cache)
            else {
                let _ = no("a table not made");
                return None;
            };
            if let Some((param, dwords)) = stage.user_data {
                // A root signature holds at most 64 dwords, constants included.
                let len = dwords as usize;
                let mut stack_raw = [const { std::mem::MaybeUninit::<u32>::uninit() }; 64];
                stack_raw[..len].fill(std::mem::MaybeUninit::new(0));
                // SAFETY: `0..len` are initialized to 0 above.
                let values = unsafe {
                    std::slice::from_raw_parts_mut(stack_raw.as_mut_ptr().cast::<u32>(), len)
                };
                for u in &t.host.user_data {
                    if u.root == RootType::Table {
                        values[u.index as usize] = match made.iter().find(|m| m.0 == u.slot) {
                            Some(&(_, offset)) => offset,
                            None => self.user_value(compute, u.slot, u.root, u.dword),
                        };
                        continue;
                    }
                    if u.root == RootType::MEMORY {
                        values[u.index as usize] = memory.unwrap_or(0);
                        continue;
                    }
                    if u.root == RootType::THREADS {
                        values[u.index as usize] = u32::MAX;
                        continue;
                    }
                    if u.root == RootType::GROUPS {
                        continue;
                    }
                    if u.root == RootType::LIMIT {
                        values[u.index as usize] =
                            match self.roots_ref(compute).get(u.dword as usize) {
                                Some(&Root::View(address)) => {
                                    if self.root_limits.len() >= 4096 {
                                        self.root_limits.clear();
                                    }
                                    *self
                                        .root_limits
                                        .entry(address)
                                        .or_insert_with(|| root_limit(address))
                                }
                                _ => 0,
                            };
                        continue;
                    }
                    if u.root == RootType::ROOT_ADDR_LO || u.root == RootType::ROOT_ADDR_HI {
                        values[u.index as usize] =
                            match self.roots_ref(compute).get(u.dword as usize) {
                                Some(Root::View(address)) => {
                                    if u.root == RootType::ROOT_ADDR_LO {
                                        *address as u32
                                    } else {
                                        (*address >> 32) as u32
                                    }
                                }
                                _ => 0,
                            };
                        continue;
                    }
                    values[u.index as usize] = self.user_value(compute, u.slot, u.root, u.dword);
                }
                let hit = if let Some(slot) = self.host_const[cidx]
                    .iter_mut()
                    .find(|(p_prev, _, _)| *p_prev == param)
                {
                    if slot.2 == dwords
                        && slot
                            .1
                            .as_ref()
                            .is_some_and(|prev| prev[..len] == *values)
                    {
                        true
                    } else {
                        match &mut slot.1 {
                            Some(prev) => prev[..len].copy_from_slice(values),
                            None => {
                                let mut buf = [0u32; 64];
                                buf[..len].copy_from_slice(values);
                                slot.1 = Some(buf);
                            }
                        }
                        slot.2 = dwords;
                        false
                    }
                } else {
                    let mut buf = [0u32; 64];
                    buf[..len].copy_from_slice(values);
                    self.host_const[cidx].push((param, Some(buf), dwords));
                    false
                };
                if !hit {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(
                                param,
                                dwords,
                                values.as_ptr().cast(),
                                0,
                            );
                        }
                    }
                }
            }
            for (views, kind) in [
                (&stage.root_cbvs, 0u8),
                (&stage.root_srvs, 1u8),
                (&stage.root_uavs, 2u8),
            ] {
                for &(slot, param) in views {
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, kind, "a shader reads a root view the title did not set");
                        if kind <= 1 {
                            note_null_root("the title did not set the root view", slot, None);
                            if let Some(gpu) = null_root_view() {
                                self.bind_root_view_cached(l, compute, kind, param, gpu);
                            }
                            continue;
                        }
                        let _ = no("a root view not set");
                        return None;
                    };
                    let writes = kind == 2 && stage.written_root_uavs.contains(&slot);
                    let Some(gpu) =
                        self.resolve_root_view_synced(list, address, kind, writes, &mut rv_epoch)
                    else {
                        once!(
                            slot,
                            kind,
                            address = format_args!("{address:#x}"),
                            "a shader reads a root view outside title buffers"
                        );
                        if kind <= 1 {
                            note_null_root("no host copy holds its address", slot, Some(address));
                            if let Some(gpu) = null_root_view() {
                                self.bind_root_view_cached(l, compute, kind, param, gpu);
                            }
                            continue;
                        }
                        let _ = no("a root view outside title buffers");
                        return None;
                    };
                    self.bind_root_view_cached(l, compute, kind, param, gpu);
                }
            }
            if let Some(param) = stage.stride_table {
                let table = (self.heaps[0] != 0)
                    .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                    .flatten()
                    .and_then(|h| h.stride_table());
                if let Some((gpu, resource)) = table {
                    if self.bind_root_view_cached(l, compute, 1, param, gpu) {
                        list.keep(resource);
                    }
                } else {
                    once!("a shader reads the runtime stride table without a host view heap");
                    note_null_root("no view heap for runtime stride table", 0, None);
                    if let Some(gpu) = null_root_view() {
                        self.bind_root_view_cached(l, compute, 1, param, gpu);
                    }
                }
            }
            if let Some(param) = stage.write_marks {
                let Some(gpu) = crate::marks::gpu_address() else {
                    let _ = no("no write-marks buffer");
                    return None;
                };
                self.bind_root_view_cached(l, compute, 2, param, gpu);
            }
            last_made = made;
        }
        Some(last_made)
    }

    /// Whether the shaders of the pipeline currently bound may write memory:
    /// a draw with them can modify indirect arguments for subsequent draws,
    /// closing list-prelude indirect gathering (`crate::indirect::gather`).
    #[allow(dead_code)]
    fn may_store(&self) -> bool {
        crate::pipeline::host_pipeline_for(self.pipeline as This, &self.target_formats)
            .is_none_or(|p| p.writes_buffer)
    }

    /// Runs a dispatch on the host.
    /// With `threads`, `x` counts threads, not groups (the console's
    /// `USE_THREAD_DIMENSIONS`).
    // shortcut: y and z stay groups; such dispatches are one-dimensional.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            #[cfg(feature = "diagnostics")]
            self.note_dropped(x, y, z);
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        let limit = p.stages.first().and_then(|s| {
            let data = &s.translated().host.user_data;
            let t = data.iter().find(|u| u.root == RootType::THREADS)?;
            Some((s.user_data?.0, t.index, t.dword))
        });
        let (x, most) = match limit {
            Some((_, _, group)) if threads => (x.div_ceil(group.max(1)), Some(x)),
            _ => (x, None),
        };
        if threads && limit.is_none() {
            once!(name = p.name, x, y, z, "a dispatch of threads runs as groups: dropped");
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // Programs that take their groups' start from us run in parts.
        let start = p.stages.first().and_then(|s| {
            let groups = s.translated().host.user_data.iter().find(|u| u.root == RootType::GROUPS);
            Some((s.user_data?.0, groups?.index))
        });
        if !dispatch_fits(if start.is_some() { 1 } else { x }, y, z) {
            #[cfg(feature = "diagnostics")]
            tracing::info!(name = p.name, x, "past the group limits");
            once!(x, y, z, "a dispatch past the host's group limits dropped");
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        crate::twin::begin();
        let Some(made) = self.bind(list, p, true) else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if self.null_uav && skip_null_uav_dispatches() {
            null_uav_dropped(&p.name);
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        list.flush_barriers();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true, false));
        #[cfg(feature = "diagnostics")]
        crate::capture::pass(list, self.targets.first().copied().unwrap_or(0), || self.op_text(format!("dispatch {x}x{y}x{z}"), true, true));
        if let (Some((param, index, _)), Some(most)) = (limit, most) {
            // SAFETY: an open list; a dword of the program's user data.
            unsafe { list.list.SetComputeRoot32BitConstant(param, most, index) };
            self.host_const[1].clear();
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x.min(MAX_GROUPS), y, z) };
        if let Some((param, index)) = start {
            let mut at = MAX_GROUPS;
            while at < x {
                // SAFETY: as before; a dword of the program's user data.
                unsafe {
                    list.list.SetComputeRoot32BitConstant(param, at, index);
                    list.list.Dispatch((x - at).min(MAX_GROUPS), y, z);
                }
                self.host_const[1].clear();
                at += MAX_GROUPS;
            }
        }
        list.count_work();
        list.mark_uav_dirty_kinds(true, p.writes_buffer, p.writes_texture);
        if p.writes_buffer {
            list.note_buffer_write();
            self.buffers_written();
        }
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        crate::twin::commit(list);
        let lit = p
            .stages
            .first()
            .and_then(|s| s.shader.ambient)
            .is_some_and(|role| crate::ambient::on() && self.ambient(list, p, role, &made));
        if lit {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.host_const[1].clear();
            self.host_root_views[1].clear();
        }
    }

    /// Diagnostics (`BOXON_DROPPED=<n>`): the roots of the first dispatches
    /// of each pipeline not run.
    #[cfg(feature = "diagnostics")]
    fn note_dropped(&self, x: u32, y: u32, z: u32) {
        use std::fmt::Write;
        static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let most = *MOST.get_or_init(|| {
            boxon_core::env::var_result("BOXON_DROPPED").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
        });
        static SEEN: std::sync::Mutex<Option<std::collections::HashMap<usize, u32>>> =
            std::sync::Mutex::new(None);
        {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let n = seen.get_or_insert_default().entry(self.pipeline).or_default();
            if *n >= most {
                return;
            }
            *n += 1;
        }
        let mut text = String::new();
        for (i, root) in self.roots_ref(true).iter().enumerate() {
            match root {
                Root::View(a) => {
                    let host = crate::shadow::find_reaching(*a, 1)
                        .map(|s| if s.is_direct() { "in place" } else if s.is_sparse() { "sparse" } else { "copy" });
                    let _ = write!(text, " {i}:view {a:#x} {host:?}");
                }
                Root::Constants(w) => {
                    let _ = write!(text, " {i}:constants {w:x?}");
                }
                _ => {}
            }
        }
        tracing::info!("dropped {} {x}x{y}x{z}{text}", crate::pipeline::names(self.pipeline as This));
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool, full: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it reads takes far longer to write down than the draw.
        static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !full && !*FULL.get_or_init(|| boxon_core::env::var_os("BOXON_OP_TEXT").is_some()) {
            return text;
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        HEAP.store(self.heaps[0], Ordering::Relaxed);
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {} {}:", stage.shader.name(), stage.shader.hash);
            for u in &t.host.user_data {
                let v = self.user_value(compute, u.slot, u.root, u.dword);
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage
                .root_cbvs
                .iter()
                .chain(&stage.root_srvs)
                .chain(&stage.root_uavs)
            {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| {
                            let kind = if s.is_direct() {
                                "in place"
                            } else if s.is_sparse() {
                                "sparse"
                            } else {
                                "copy"
                            };
                            format!("{kind} {:#x} left {:#x}", s.gpu(*address), s.left(*address))
                        });
                    let _ = write!(text, " root{slot}={address:#x} host {host:?}");
                    let _ = write!(text, " holds {}", title_words(*address, 24));
                }
            }
        }
        if !compute && self.index.size != 0 {
            let v = self.index;
            let _ = write!(
                text,
                " index {:#x}+{:#x} f{} holds {}",
                v.address,
                v.size,
                v.format,
                title_words(v.address, 24)
            );
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute {
            let _ = write!(text, " targets {:#x?} depth {:#x}", self.targets, self.depth);
        }
        text
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// Runs a mesh dispatch with the caller's three-dimensional group grid.
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        if !dispatch_fits(x, y, z) {
            once!(x, "a mesh dispatch past the host's group limit dropped");
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let p = self.resolve_graphics_pipeline(true);
        let ran = p.is_some_and(|p| self.prepare_with_pipeline(list, p, false))
            && match (p, list.list6.as_ref()) {
                (Some(p), Some(l6)) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}x{y}x{z}"), false, false));
                    #[cfg(feature = "diagnostics")]
                    crate::capture::pass(list, self.targets.first().copied().unwrap_or(0), || self.op_text(format!("mesh {x}x{y}x{z}"), false, true));
                    list.flush_barriers();
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, y, z) };
                    list.count_work();
                    list.mark_uav_dirty_kinds(false, p.writes_buffer, p.writes_texture);
                    if p.writes_buffer {
                        list.note_buffer_write();
                        self.batch = None;
                    }
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                _ => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            list.missed_draw();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        match host.mirror(index, handle, true) {
            Some(view) => readable(list, u, &view),
            None => self.null_uav |= u.kind == ResourceType::Uav,
        }
    }

    #[inline]
    fn sync_root_views_epoch(&mut self, list: &HostList) -> (u64, u64, u64) {
        let epoch = (
            list.copy_epoch(),
            crate::shadow::buffer_generation(),
            crate::shadow::died(),
        );
        if self.root_views_epoch != epoch {
            self.root_views.clear();
            self.root_limits.clear();
            self.indirect_shadows.clear();
            self.root_views_epoch = epoch;
        }
        epoch
    }

    fn resolve_root_view_synced(
        &mut self,
        list: &HostList,
        address: u64,
        kind: u8,
        writes: bool,
        epoch: &mut (u64, u64, u64),
    ) -> Option<u64> {
        if let Some(&(gpu, gpu_written)) = self.root_views.get(&(address, kind))
            && (!writes || gpu_written)
        {
            return Some(gpu);
        }
        let gpu = root_view(list, address, kind, writes)?;
        let after = (
            list.copy_epoch(),
            crate::shadow::buffer_generation(),
            crate::shadow::died(),
        );
        if after == *epoch {
            if self.root_views.len() >= 4096 {
                self.root_views.clear();
            }
            let entry = self.root_views.entry((address, kind)).or_insert((gpu, false));
            entry.0 = gpu;
            entry.1 |= writes;
        } else {
            self.root_views.clear();
            self.root_limits.clear();
            self.indirect_shadows.clear();
            self.root_views_epoch = after;
            *epoch = after;
        }
        Some(gpu)
    }

    /// Gives tables with shader resources or constants slots owned by the
    /// command list. Later title descriptor writes cannot change what a
    /// recorded draw samples. Constants also get 256-byte-aligned storage,
    /// filled at submission (the host wants constant buffers 256-byte
    /// aligned, the console only 16). Identical descriptors share slots
    /// within a list. Returns the fresh tables' new byte offsets by root
    /// parameter, or `None` when the draw must be dropped (a constant table
    /// found no dynamic slots).
    #[allow(dead_code)]
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
        spans: &[(u8, u32, u32)],
    ) -> Option<Few<(u8, u32), 16>> {
        let capped = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .any(|&h| crate::descriptor::heap(h as This).capped());
        let mut cache = BindStageCache::new(capped, list.table_epoch());
        self.tables_cached(list, plan, compute, spans, &mut cache)
    }

    fn tables_cached<'a>(
        &mut self,
        list: &HostList,
        plan: &'a TablePlan,
        compute: bool,
        spans: &[(u8, u32, u32)],
        bind_cache: &mut BindStageCache<'a>,
    ) -> Option<Few<(u8, u32), 16>> {
        let mut fresh = [0u64; 4];
        let is_fresh = |mask: &[u64; 4], slot: u8| {
            (mask[usize::from(slot / 64)] >> (slot % 64)) & 1 != 0
        };
        let capped = bind_cache.capped;
        for group in &plan.groups {
            let slot = group.slot;
            let mut mark = group.has_cbv || group.has_srv;
            if !group.half_dwords.is_empty()
                && let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot))
            {
                for &at in &group.half_dwords {
                    let Some(view) = crate::descriptor::view(table + u64::from(at) * 4) else {
                        continue;
                    };
                    if crate::descriptor::host::half_view(&view).is_some() {
                        mark = true;
                    } else if let Some(format) = crate::descriptor::host::half_inexact(&view) {
                        once!(
                            format,
                            "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                        );
                    }
                }
            }
            if !mark
                && capped
                && let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot))
                && let Some(heap) = self.heap_of(table)
                && let Some(host) = heap.host()
                && group.needs_snapshot(heap, host.direct_count(), table)
            {
                mark = true;
            }
            if mark {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        for &(g, e) in &plan.direct {
            let group = &plan.groups[g];
            if !is_fresh(&fresh, group.slot) {
                let u = &group.entries[e];
                if u.kind == ResourceType::Sampler {
                    continue;
                }
                if let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot))
                {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let ep = list.table_epoch();
                    bind_cache.sync_epoch(ep);
                    if bind_cache.has_direct(handle, u.kind) {
                        continue;
                    }
                    self.table_entry(list, u, compute);
                    let after_ep = list.table_epoch();
                    bind_cache.sync_epoch(after_ep);
                    if after_ep == ep {
                        bind_cache.push_direct(handle, u.kind);
                    }
                } else {
                    self.table_entry(list, u, compute);
                }
            }
        }
        let mut made = Few::default();
        let plan_id = std::ptr::from_ref(plan) as usize;
        let use_ready_once = ready_once();
        let use_list_views = crate::descriptor::host::list_views();
        for group in &plan.groups {
            let slot = group.slot;
            if !is_fresh(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let has_half = !group.half_records.is_empty();
            let span = spans.iter().find(|s| s.0 == slot).copied();
            let max_needed_n =
                span.map_or(group.base_len, |(_, wf, all)| group.base_len.max(wf).max(all));
            if max_needed_n > 0
                && let Some(bt_pos) = bind_cache.tables[..bind_cache.tables_len]
                    .iter()
                    .position(|slot_bt| {
                        // SAFETY: `0..bind_cache.tables_len` initialized by `push_table`.
                        let bt = unsafe { slot_bt.assume_init() };
                        bt.table == table
                            && max_needed_n <= bt.n
                            && (bt.n >= LARGE || max_needed_n < LARGE)
                            && bt.half_hash == group.half_hash
                            && (bt.half_hash == 0
                                || bt.half_records == group.half_records.as_slice())
                    })
            {
                // SAFETY: `bt_pos < bind_cache.tables_len`.
                let bt = unsafe { bind_cache.tables[bt_pos].assume_init() };
                let table_epoch = list.table_epoch();
                if let Some(key) = bt.fresh_key {
                    let srv_ready = use_ready_once
                        && self
                            .fresh_tables
                            .get(&key)
                            .is_some_and(|known| known.epoch == table_epoch && known.ready.contains(&plan_id));
                    if !srv_ready || group.has_uav {
                        for u in entries.iter().filter(|u| {
                            u.kind != ResourceType::Cbv && !(srv_ready && u.kind == ResourceType::Srv)
                        }) {
                            let handle = table + u64::from(u.table_offset_dwords) * 4;
                            let ep = list.table_epoch();
                            bind_cache.sync_epoch(ep);
                            if bind_cache.has_direct(handle, u.kind) {
                                continue;
                            }
                            match crate::descriptor::view(handle) {
                                Some(view) => readable(list, u, &view),
                                None => self.null_uav |= u.kind == ResourceType::Uav,
                            }
                            let after_ep = list.table_epoch();
                            bind_cache.sync_epoch(after_ep);
                            if after_ep == ep {
                                bind_cache.push_direct(handle, u.kind);
                            }
                        }
                        if !srv_ready && use_ready_once && let Some(known) = self.fresh_tables.get_mut(&key) {
                            let epoch = list.table_epoch();
                            if known.epoch != epoch {
                                known.epoch = epoch;
                                known.ready.clear();
                            }
                            if known.ready.len() < 64 && !known.ready.contains(&plan_id) {
                                known.ready.push(plan_id);
                            }
                        }
                    }
                    made.push((slot, bt.first * 32));
                    continue;
                } else if !has_half
                    && let Some(idx) = bt.large_idx
                    && group.used_len <= bt.records_len
                {
                    let needed = group.used_len as usize;
                    let start_ver = (bt.verified_len as usize).min(needed);
                    let tail_ok = self
                        .large_tables
                        .get(&table)
                        .and_then(|v| v.get(idx))
                        .is_some_and(|lt| {
                            lt.records.len() >= needed
                                && lt.records[start_ver..needed]
                                    .iter()
                                    .enumerate()
                                    .all(|(off, w)| *w == record(table, (start_ver + off) as u32))
                        });
                    if tail_ok {
                        // SAFETY: `bt_pos < bind_cache.tables_len` initialized above.
                        let slot_bt = unsafe { bind_cache.tables[bt_pos].assume_init_mut() };
                        slot_bt.verified_len = slot_bt.verified_len.max(group.used_len);
                        let srv_ready = use_ready_once
                            && self
                                .large_tables
                                .get(&table)
                                .and_then(|v| v.get(idx))
                                .is_some_and(|lt| {
                                    lt.epoch == table_epoch && lt.ready.contains(&plan_id)
                                });
                        if !srv_ready || group.has_uav {
                            for u in entries.iter().filter(|u| {
                                u.kind != ResourceType::Cbv && !(srv_ready && u.kind == ResourceType::Srv)
                            }) {
                                let handle = table + u64::from(u.table_offset_dwords) * 4;
                                let ep = list.table_epoch();
                                bind_cache.sync_epoch(ep);
                                if bind_cache.has_direct(handle, u.kind) {
                                    continue;
                                }
                                match crate::descriptor::view(handle) {
                                    Some(view) => readable(list, u, &view),
                                    None => self.null_uav |= u.kind == ResourceType::Uav,
                                }
                                let after_ep = list.table_epoch();
                                bind_cache.sync_epoch(after_ep);
                                if after_ep == ep {
                                    bind_cache.push_direct(handle, u.kind);
                                }
                            }
                            if !srv_ready
                                && use_ready_once
                                && let Some(lt) =
                                    self.large_tables.get_mut(&table).and_then(|v| v.get_mut(idx))
                            {
                                let epoch = list.table_epoch();
                                if lt.epoch != epoch {
                                    lt.epoch = epoch;
                                    lt.ready.clear();
                                }
                                if lt.ready.len() < 64 && !lt.ready.contains(&plan_id) {
                                    lt.ready.push(plan_id);
                                }
                            }
                        }
                        made.push((slot, bt.first * 32));
                        continue;
                    }
                }
            }
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let Some(host) = heap.host() else {
                continue;
            };
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let mut n = group.base_len;
            if let Some((_, with_fresh, all)) = span {
                let last_all = table + u64::from(all.saturating_sub(1)) * 32;
                let past = all > 0 && heap.index(last_all).is_some_and(|at| at >= host.direct_count());
                let target = if past { all } else { with_fresh };
                if target > n && heap.index(table + u64::from(target - 1) * 32).is_some() {
                    n = target;
                }
            }
            if n == 0 {
                continue;
            }
            let n = if n >= LARGE { self.longest(heap, table, n) } else { n };
            let last = table + u64::from(n - 1) * 32;
            if heap.index(last).is_none() {
                for u in entries {
                    self.table_entry(list, u, compute);
                }
                continue;
            }
            let needed = group.used_len as usize;
            let table_epoch = list.table_epoch();
            if n <= 32
                && !has_half
                && let Some(pos) = self.recent_tables.iter().position(|r| {
                    r.heap == heap_ptr
                        && r.table == table
                        && r.n == n
                        && r.words[..n as usize]
                            .iter()
                            .enumerate()
                            .all(|(k, w)| *w == record(table, k as u32))
                })
            {
                let (first, fresh_key, srv_ready) = {
                    self.recent_tick += 1;
                    let r = &mut self.recent_tables[pos];
                    r.tick = self.recent_tick;
                    (
                        r.first,
                        r.fresh_key,
                        use_ready_once && r.epoch == table_epoch && r.ready_plans.contains(&plan_id),
                    )
                };
                if !srv_ready || group.has_uav {
                    for u in entries.iter().filter(|u| {
                        u.kind != ResourceType::Cbv && !(srv_ready && u.kind == ResourceType::Srv)
                    }) {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        let ep = list.table_epoch();
                        bind_cache.sync_epoch(ep);
                        if bind_cache.has_direct(handle, u.kind) {
                            continue;
                        }
                        match crate::descriptor::view(handle) {
                            Some(view) => readable(list, u, &view),
                            None => self.null_uav |= u.kind == ResourceType::Uav,
                        }
                        let after_ep = list.table_epoch();
                        bind_cache.sync_epoch(after_ep);
                        if after_ep == ep {
                            bind_cache.push_direct(handle, u.kind);
                        }
                    }
                    if !srv_ready && use_ready_once {
                        let epoch = list.table_epoch();
                        let r = &mut self.recent_tables[pos];
                        if r.epoch != epoch {
                            r.epoch = epoch;
                            r.ready_plans.clear();
                        }
                        if r.ready_plans.len() < 64 && !r.ready_plans.contains(&plan_id) {
                            r.ready_plans.push(plan_id);
                        }
                        if let Some(known) = self.fresh_tables.get_mut(&fresh_key) {
                            if known.epoch != epoch {
                                known.epoch = epoch;
                                known.ready.clear();
                            }
                            if known.ready.len() < 64 && !known.ready.contains(&plan_id) {
                                known.ready.push(plan_id);
                            }
                        }
                    }
                }
                bind_cache.push_table(BoundTable {
                    table,
                    n,
                    half_hash: 0,
                    half_records: &[],
                    first,
                    verified_len: n,
                    records_len: n,
                    fresh_key: Some(fresh_key),
                    large_idx: None,
                });
                made.push((slot, first * 32));
                continue;
            }
            if !has_half
                && n >= LARGE
                && let Some(idx) = self.large_tables.get(&table).and_then(|made_list| {
                    made_list.iter().position(|lt| {
                        lt.records.len() >= needed
                            && lt.records[..needed]
                                .iter()
                                .enumerate()
                                .all(|(k, w)| *w == record(table, k as u32))
                    })
                })
            {
                let (first, records_len, srv_ready) = {
                    let lt = &self.large_tables.get(&table).unwrap()[idx];
                    (
                        lt.first,
                        lt.records.len() as u32,
                        use_ready_once && lt.epoch == table_epoch && lt.ready.contains(&plan_id),
                    )
                };
                if !srv_ready || group.has_uav {
                    for u in entries.iter().filter(|u| {
                        u.kind != ResourceType::Cbv && !(srv_ready && u.kind == ResourceType::Srv)
                    }) {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        let ep = list.table_epoch();
                        bind_cache.sync_epoch(ep);
                        if bind_cache.has_direct(handle, u.kind) {
                            continue;
                        }
                        match crate::descriptor::view(handle) {
                            Some(view) => readable(list, u, &view),
                            None => self.null_uav |= u.kind == ResourceType::Uav,
                        }
                        let after_ep = list.table_epoch();
                        bind_cache.sync_epoch(after_ep);
                        if after_ep == ep {
                            bind_cache.push_direct(handle, u.kind);
                        }
                    }
                    if !srv_ready
                        && use_ready_once
                        && let Some(lt) = self.large_tables.get_mut(&table).and_then(|v| v.get_mut(idx))
                    {
                        let epoch = list.table_epoch();
                        if lt.epoch != epoch {
                            lt.epoch = epoch;
                            lt.ready.clear();
                        }
                        if lt.ready.len() < 64 && !lt.ready.contains(&plan_id) {
                            lt.ready.push(plan_id);
                        }
                    }
                }
                bind_cache.push_table(BoundTable {
                    table,
                    n,
                    half_hash: 0,
                    half_records: &[],
                    first,
                    verified_len: group.used_len,
                    records_len,
                    fresh_key: None,
                    large_idx: Some(idx),
                });
                made.push((slot, first * 32));
                continue;
            }
            self.table_words_buf.clear();
            self.table_words_buf.reserve(n as usize);
            let mut recent_words = [[0u32; 3]; 32];
            let mut all_valid = !has_half && n <= 32;
            let key = {
                let mut h = RecordHash::default();
                let mut desc_cursor = 0usize;
                for k in 0..n {
                    let w = record(table, k);
                    self.table_words_buf.push(w);
                    h.add(w);
                    while desc_cursor < group.by_descriptor.len()
                        && group.by_descriptor[desc_cursor].0 < k
                    {
                        desc_cursor += 1;
                    }
                    if !crate::descriptor::is_live_words(w) {
                        all_valid = false;
                        if let Some(u) = group
                            .by_descriptor
                            .get(desc_cursor)
                            .filter(|&&(d, _)| d == k)
                            .map(|&(_, ei)| &group.entries[ei])
                        {
                            let kind_tag = match u.kind {
                                ResourceType::Cbv => 1u32,
                                ResourceType::Srv => 2,
                                ResourceType::Uav => 3,
                                ResourceType::Sampler => 4,
                                ResourceType::Other(x) => 5 + u32::from(x),
                            };
                            h.add([0xffff_fffe, k ^ (kind_tag << 24), u32::from(u.dwords)]);
                        }
                    } else if (k as usize) < 32 {
                        recent_words[k as usize] = w;
                    }
                }
                (table, n, h.0, group.half_hash)
            };
            if let Some(known) = self.fresh_tables.get(&key) {
                let first = known.first;
                let srv_ready =
                    use_ready_once && known.epoch == table_epoch && known.ready.contains(&plan_id);
                if !srv_ready || group.has_uav {
                    for u in entries.iter().filter(|u| {
                        u.kind != ResourceType::Cbv && !(srv_ready && u.kind == ResourceType::Srv)
                    }) {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        let ep = list.table_epoch();
                        bind_cache.sync_epoch(ep);
                        if bind_cache.has_direct(handle, u.kind) {
                            continue;
                        }
                        match crate::descriptor::view(handle) {
                            Some(view) => readable(list, u, &view),
                            None => self.null_uav |= u.kind == ResourceType::Uav,
                        }
                        let after_ep = list.table_epoch();
                        bind_cache.sync_epoch(after_ep);
                        if after_ep == ep {
                            bind_cache.push_direct(handle, u.kind);
                        }
                    }
                    if !srv_ready && use_ready_once && let Some(known) = self.fresh_tables.get_mut(&key) {
                        let epoch = list.table_epoch();
                        if known.epoch != epoch {
                            known.epoch = epoch;
                            known.ready.clear();
                        }
                        if known.ready.len() < 64 && !known.ready.contains(&plan_id) {
                            known.ready.push(plan_id);
                        }
                    }
                }
                if all_valid {
                    bind_cache.push_table(BoundTable {
                        table,
                        n,
                        half_hash: group.half_hash,
                        half_records: group.half_records.as_slice(),
                        first,
                        verified_len: n,
                        records_len: n,
                        fresh_key: Some(key),
                        large_idx: None,
                    });
                    let mut ready_plans = Few::default();
                    if use_ready_once {
                        ready_plans.push(plan_id);
                    }
                    self.recent_tick += 1;
                    let entry = RecentTable {
                        heap: heap_ptr,
                        table,
                        n,
                        first,
                        fresh_key: key,
                        words: recent_words,
                        epoch: if use_ready_once { list.table_epoch() } else { 0 },
                        tick: self.recent_tick,
                        ready_plans,
                    };
                    if let Some(old) = self
                        .recent_tables
                        .iter_mut()
                        .find(|r| r.heap == heap_ptr && r.table == table && r.n == n)
                    {
                        *old = entry;
                    } else if self.recent_tables.len() < 32 {
                        self.recent_tables.push(entry);
                    } else if let Some((lru, _)) =
                        self.recent_tables.iter().enumerate().min_by_key(|(_, r)| r.tick)
                    {
                        self.recent_tables[lru] = entry;
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n) else {
                if group.has_cbv {
                    once!(n, "a constant table did not fit in command-list slots; draw dropped");
                    return None;
                }
                once!(n, "descriptor table did not fit in command-list slots");
                for u in entries {
                    self.table_entry(list, u, compute);
                }
                continue;
            };
            self.fresh_tables.insert(
                key,
                FreshTable {
                    first,
                    epoch: 0,
                    ready: Few::default(),
                },
            );
            let mut created_large = None;
            if !has_half && n >= LARGE {
                let records = self.table_words_buf[..n as usize].to_vec();
                let list_vec = self.large_tables.entry(table).or_default();
                let idx = list_vec.len();
                list_vec.push(LargeTable {
                    records,
                    first,
                    epoch: 0,
                    ready: Few::default(),
                });
                created_large = Some(idx);
            }
            if all_valid || created_large.is_some() {
                bind_cache.push_table(BoundTable {
                    table,
                    n,
                    half_hash: group.half_hash,
                    half_records: group.half_records.as_slice(),
                    first,
                    verified_len: n,
                    records_len: n,
                    fresh_key: all_valid.then_some(key),
                    large_idx: created_large,
                });
            }
            self.dynamic
                .push((heap_ptr, first, n));
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            self.refreshes_buf.clear();
            let mut desc_cursor = 0usize;
            let mut half_cursor = 0usize;
            let list_ep = if use_ready_once { list.epoch() } else { 0 };
            let mut batch_reqs: Vec<(u32, [u32; 3], bool, Option<u64>)> =
                if use_list_views && !host.samplers_heap() {
                    Vec::with_capacity(n as usize)
                } else {
                    Vec::new()
                };
            let mut batch_slots: Vec<Option<&UsedResource>> = Vec::with_capacity(n as usize);
            if use_list_views && !host.samplers_heap() {
                for k in 0..n {
                    while desc_cursor < group.by_descriptor.len()
                        && group.by_descriptor[desc_cursor].0 < k
                    {
                        desc_cursor += 1;
                    }
                    let used = group
                        .by_descriptor
                        .get(desc_cursor)
                        .filter(|&&(d, _)| d == k)
                        .map(|&(_, ei)| &group.entries[ei]);
                    while half_cursor < group.half_records.len()
                        && group.half_records[half_cursor] < k
                    {
                        half_cursor += 1;
                    }
                    let is_half = has_half && group.half_records.get(half_cursor) == Some(&k);
                    let w = self.table_words_buf[k as usize];
                    if !is_half
                        && w[0] == crate::descriptor::VIEW_TAG_VAL
                        && !crate::descriptor::is_constant_record(w)
                    {
                        let srv_ep = used.and_then(|u| {
                            (u.kind == ResourceType::Srv && use_ready_once).then_some(list_ep)
                        });
                        batch_reqs.push((first + k, w, used.is_some(), srv_ep));
                        batch_slots.push(used);
                    }
                }
            }
            let mut batch_ok = vec![false; batch_reqs.len()];
            if !batch_reqs.is_empty() {
                host.make_listed_batch(recording, &batch_reqs, &mut batch_ok, &mut |req_i, view| {
                    if let Some(u) = batch_slots[req_i] {
                        readable(list, u, view);
                    }
                });
            }
            let mut req_cursor = 0usize;
            desc_cursor = 0;
            half_cursor = 0;
            for k in 0..n {
                let index = first + k;
                while desc_cursor < group.by_descriptor.len()
                    && group.by_descriptor[desc_cursor].0 < k
                {
                    desc_cursor += 1;
                }
                let used = group
                    .by_descriptor
                    .get(desc_cursor)
                    .filter(|&&(d, _)| d == k)
                    .map(|&(_, ei)| &group.entries[ei]);
                while half_cursor < group.half_records.len()
                    && group.half_records[half_cursor] < k
                {
                    half_cursor += 1;
                }
                let is_half = has_half && group.half_records.get(half_cursor) == Some(&k);
                let raw_w = self.table_words_buf[k as usize];
                let words = (raw_w[0] == crate::descriptor::VIEW_TAG_VAL).then_some(raw_w);
                if !batch_ok.is_empty()
                    && !is_half
                    && words.is_some_and(|w| !crate::descriptor::is_constant_record(w))
                {
                    let hit = batch_ok[req_cursor];
                    req_cursor += 1;
                    if hit {
                        continue;
                    }
                }
                if use_list_views
                    && batch_ok.is_empty()
                    && !is_half
                    && let Some(words) = words
                    && !crate::descriptor::is_constant_record(words)
                {
                    let srv_ep = used.and_then(|u| {
                        (u.kind == ResourceType::Srv && use_ready_once).then(|| list.epoch())
                    });
                    if host
                        .make_listed_in_place(recording, words, index, srv_ep, srv_ep, |view| {
                            if let Some(u) = used {
                                readable(list, u, view);
                            }
                        })
                        .is_some()
                    {
                        continue;
                    }
                }
                let decoded = match words {
                    Some(w) if crate::descriptor::is_constant_record(w) => {
                        Some(crate::descriptor::constant_from_words(w))
                    }
                    Some(w) => crate::descriptor::view_at_words(w[1], w[2]),
                    None => None,
                };
                match decoded {
                    Some(View::Constant(address, size)) => {
                        if crate::port_cbv::on() {
                            if size > 0
                                && let Some(shadow) = crate::shadow::find(address, u64::from(size))
                                && host.constant_raw_at_bounds(
                                    index,
                                    &shadow.buffer,
                                    shadow.base_gpu(),
                                    shadow.buffer_width(),
                                    shadow.gpu(address),
                                    size,
                                )
                            {
                                let len = u64::from(size.min(65_536)).min(shadow.left(address));
                                if len > 0
                                    && let Some((addr, bytes)) = shadow.refresh_params(address, len)
                                {
                                    self.refreshes_buf.push((shadow, addr, bytes));
                                }
                                crate::port_cbv::in_copy(size);
                                continue;
                            }
                            crate::port_cbv::copied();
                            if let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) {
                                let raw_ptr = buffer.as_raw() as usize;
                                let (base, width) = if self.last_scratch_bounds.0 == raw_ptr {
                                    (self.last_scratch_bounds.1, self.last_scratch_bounds.2)
                                } else {
                                    // SAFETY: live upload resource returned by `scratch_held`.
                                    let bounds = unsafe {
                                        (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width)
                                    };
                                    self.last_scratch_bounds = (raw_ptr, bounds.0, bounds.1);
                                    bounds
                                };
                                if host.constant_raw_at_bounds(index, &buffer, base, width, gpu, size)
                                {
                                    list.defer_fill(to, address as *const u8, size as usize);
                                    continue;
                                }
                                host.make_null_kind(index, ResourceType::Srv, 4);
                            } else {
                                host.make_null_kind(index, ResourceType::Srv, 4);
                            }
                            continue;
                        }
                        let Some((gpu, to)) = list.scratch(u64::from(size)) else {
                            host.make_null_kind(index, ResourceType::Cbv, 4);
                            continue;
                        };
                        list.defer_fill(to, address as *const u8, size as usize);
                        host.constant_at(index, gpu, size);
                    }
                    Some(view) => {
                        if is_half && let Some(shown) = crate::descriptor::host::half_view(&view) {
                            host.make_at(index, &shown);
                        } else {
                            host.make_at(index, &view);
                        }
                        if let Some(u) = used {
                            readable(list, u, &view);
                        }
                    }
                    None => {
                        all_valid = false;
                        if let Some(u) = used {
                            host.make_null_kind(index, u.kind, u.dwords);
                            once!(slot, "a table entry without a view");
                            self.null_uav |= u.kind == ResourceType::Uav;
                        } else {
                            host.make_null(index);
                        }
                    }
                }
            }
            if !self.refreshes_buf.is_empty() {
                list.defer_refreshes(&self.refreshes_buf);
            }
            let done_epoch = if use_ready_once { list.table_epoch() } else { 0 };
            if use_ready_once {
                if let Some(known) = self.fresh_tables.get_mut(&key) {
                    known.epoch = done_epoch;
                    known.ready.push(plan_id);
                }
                if let Some(idx) = created_large
                    && let Some(lt) = self.large_tables.get_mut(&table).and_then(|v| v.get_mut(idx))
                {
                    lt.epoch = done_epoch;
                    lt.ready.push(plan_id);
                }
            }
            if all_valid {
                let mut ready_plans = Few::default();
                if use_ready_once {
                    ready_plans.push(plan_id);
                }
                self.recent_tick += 1;
                let entry = RecentTable {
                    heap: heap_ptr,
                    table,
                    n,
                    first,
                    fresh_key: key,
                    words: recent_words,
                    epoch: done_epoch,
                    tick: self.recent_tick,
                    ready_plans,
                };
                if let Some(old) = self
                    .recent_tables
                    .iter_mut()
                    .find(|r| r.heap == heap_ptr && r.table == table && r.n == n)
                {
                    *old = entry;
                } else if self.recent_tables.len() < 32 {
                    self.recent_tables.push(entry);
                } else if let Some((lru, _)) =
                    self.recent_tables.iter().enumerate().min_by_key(|(_, r)| r.tick)
                {
                    self.recent_tables[lru] = entry;
                }
            }
            made.push((slot, first * 32));
        }
        Some(made)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_resource(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let p = self.resolve_graphics_pipeline(false);
        let rects = self.topology == RECTANGLES && p.is_none_or(|p| !p.rectangles);
        let ran = p.is_some_and(|p| {
            self.prepare_with_pipeline(list, p, false)
                && (!rects || self.rectangles_with(list, p, vertices, first))
        });
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false, false));
            #[cfg(feature = "diagnostics")]
            crate::capture::pass(list, self.targets.first().copied().unwrap_or(0), || self.op_text(format!("draw {count}x{instances}"), false, true));
            list.flush_barriers();
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            list.count_work();
            self.drew(list, p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            list.missed_draw();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles_with(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        count: u32,
        first: u32,
    ) -> bool {
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            self.host_vbs.1 = 0;
            self.host_vbs_clean = 0;
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let p = self.resolve_graphics_pipeline(false);
        let rects = self.topology == RECTANGLES && p.is_none_or(|p| !p.rectangles);
        if rects {
            once!("indexed rectangles not drawn");
        }
        let ran = !rects && p.is_some_and(|p| self.prepare_with_pipeline(list, p, true));
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false, false));
            #[cfg(feature = "diagnostics")]
            crate::capture::pass(list, self.targets.first().copied().unwrap_or(0), || self.op_text(format!("indexed {indices}x{instances}"), false, true));
            list.flush_barriers();
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            list.count_work();
            self.drew(list, p);
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            list.missed_draw();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// For an indirect draw of rectangles: every per-vertex buffer the
    /// pipeline reads expanded into triangles, and the records rewritten
    /// for them, both on the GPU ([`crate::rects`]). Records before the
    /// pipeline is bound (it replaces it). `None` if this draw cannot be
    /// expanded (indexed, unaligned, too many elements, no pipeline).
    #[allow(clippy::type_complexity)]
    fn indirect_rectangles(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        kind: u32,
        bounded: &ID3D12Resource,
        stride: u32,
        max: u32,
    ) -> Option<(ID3D12Resource, Vec<(u32, D3D12_VERTEX_BUFFER_VIEW)>)> {
        if kind != 0 || p.compute || p.mesh {
            return None;
        }
        let host = crate::host::host()?;
        let mut views = Vec::new();
        let mut invalidated = false;
        for slot in 0..32u32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            if v.address == 0 || v.size == 0 || v.stride == 0 {
                return None;
            }
            let shadow = crate::shadow::find(v.address, u64::from(v.size))?;
            shadow.refresh(list, v.address, u64::from(v.size));
            if !invalidated {
                unsettle_indirect(list);
                list.flush_barriers();
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.host_const[1].clear();
                self.host_root_views[1].clear();
                invalidated = true;
            }
            let (_, gpu, size) =
                crate::rects::vertices(list, host, shadow.gpu(v.address), u64::from(v.size), v.stride, &elements)?;
            views.push((
                slot,
                D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: size,
                    StrideInBytes: v.stride,
                },
            ));
        }
        if !invalidated {
            unsettle_indirect(list);
            list.flush_barriers();
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.host_const[1].clear();
            self.host_root_views[1].clear();
        }
        // The clamped records (`crate::indirect::bound`'s scratch, from 0).
        // SAFETY: a live buffer.
        let from = unsafe { bounded.GetGPUVirtualAddress() };
        let records = crate::rects::records(list, host, bounded, from, stride, max)?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.host_const[1].clear();
        self.host_root_views[1].clear();
        Some((records, views))
    }

    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            _ => self.drop_batch(),
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        let (wb, wt) = p.map_or((true, true), |p| (p.writes_buffer, p.writes_texture));
        list.mark_uav_dirty_kinds(false, wb, wt);
        if wb {
            list.note_buffer_write();
            self.buffers_written();
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.drop_batch();
        self.root_views.clear();
        self.root_limits.clear();
        self.indirect_shadows.clear();
        self.root_views_epoch = (0, 0, 0);
        self.cached_vbs.clear();
        self.cached_ib = None;
        self.cached_buffers_epoch = (0, 0, 0, 0);
        self.host_vbs_clean = 0;
        self.host_ib_clean = false;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.drop_batch();
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]): the scratch buffer,
    /// and the offset there. `None` if it cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64, bool)> {
        const DISPATCH: u32 = 2;
        let list_ptr = std::ptr::from_ref(list) as usize;
        if self.batch_list != list_ptr {
            self.drop_batch();
            self.batch_list = list_ptr;
        }
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at, false));
        }
        self.drop_batch();
        unsettle_indirect(list);
        list.flush_barriers();
        let recycle = self.spare_batch_table.take();
        let (mut table, scratch) = crate::indirect::open_batch(
            list,
            (id, &args.buffer),
            &argument_copies(args),
            recycle,
        )?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.host_const[1].clear();
        self.host_root_views[1].clear();
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch {
            table,
            scratch: scratch.clone(),
            wrote: false,
        });
        Some((scratch, at, true))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(windows)]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let p_opt = if kind == DISPATCH {
            crate::pipeline::host_pipeline(self.pipeline as This)
        } else {
            crate::pipeline::host_pipeline_for(self.pipeline as This, &self.target_formats)
        };
        let Some(p) = p_opt else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        let matches_kind = match kind {
            DRAW | INDEXED => !p.compute && !p.mesh,
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let _ = self.sync_root_views_epoch(list);
        let (args, already_refreshed) = match self.indirect_shadows.get(&(arguments, len)) {
            Some((s, refreshed)) => (s.clone(), *refreshed),
            None => {
                let Some(s) = crate::shadow::find(arguments, len) else {
                    why("arguments outside title buffers");
                    return false;
                };
                if self.indirect_shadows.len() >= 2048 {
                    self.indirect_shadows.clear();
                }
                self.indirect_shadows
                    .insert((arguments, len), (s.clone(), false));
                (s, false)
            }
        };
        let counter = match count {
            Some(at) => match crate::shadow::find(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_sig(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if let Some((s, at)) = &counter {
            s.refresh(list, *at, 4);
        }
        let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
        let rects_indirect =
            matches!(kind, DRAW | INDEXED) && self.topology == RECTANGLES && !p.rectangles;
        #[cfg(feature = "diagnostics")]
        let may_store = p.writes_buffer;
        // Fast path (`BOXON_INDIRECT_GATHER`, on by default): gather single
        // scattered indirect records across draws, meshes, and dispatches into
        // multi-source `GatherSet` passes instead of per-call clamp dispatches.
        let can_gather = max == 1
            && count.is_none()
            && !rects_indirect
            && (if kind == DISPATCH {
                crate::indirect::dispatch_runs()
            } else {
                gathers()
            });
        let gathered = can_gather
            .then(|| {
                use windows::core::Interface;
                note_argument_copy(&args);
                let src_id = args.buffer.as_raw() as u64;
                let (scratch, at, recorded) = crate::indirect::gather(
                    list,
                    (&args.buffer, src_id, args.base_gpu()),
                    args.offset(arguments),
                    (kind, stride),
                )?;
                if !already_refreshed {
                    args.refresh(list, arguments, len);
                    if let Some(entry) = self.indirect_shadows.get_mut(&(arguments, len)) {
                        entry.1 = true;
                    }
                }
                if recorded {
                    if (crate::indirect::merge::on() || cfg!(feature = "diagnostics"))
                        && let Some((r, _)) = list.indirect_run().as_mut()
                    {
                        r.settled = false;
                    }
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                    self.host_const[1].clear();
                    self.host_root_views[1].clear();
                }
                Some((scratch, at, stride, recorded))
            })
            .flatten();
        let batch = (gathered.is_none()
            && batches() > 0
            && max == 1
            && count.is_none()
            && !rects_indirect)
            .then(|| {
                if !already_refreshed {
                    args.refresh(list, arguments, len);
                    if let Some(entry) = self.indirect_shadows.get_mut(&(arguments, len)) {
                        entry.1 = true;
                    }
                }
                self.batched(list, &args, arguments, kind)
                    .map(|(scratch, at, opened)| (scratch, at, crate::indirect::batch::SLOT, opened))
            })
            .flatten();
        // Draws of a run: clamped in the list before, which the run's first
        // draw opened (`crate::list`), so that nothing of ours comes between
        // the draws.
        let before = (gathered.is_none()
            && batch.is_none()
            && kind != DISPATCH
            && match crate::indirect::hoist_mode() {
                0 | 6 => false,
                3 => kind == MESH,
                4 => kind != MESH,
                _ => true,
            }
            && !rects_indirect
            && self.hoists_into(list))
        .then(|| self.hoist.as_ref().map(|h| h.clamps.clone()))
        .flatten()
        .and_then(|clamps| {
            args.refresh(&clamps, arguments, len);
            if let Some((s, at)) = &counter {
                s.refresh(&clamps, *at, 4);
            }
            #[cfg(feature = "diagnostics")]
            clamps.note_op(|| format!("hoisted clamp of kind {kind}"));
            crate::indirect::bound_before(
                &clamps,
                (&args.buffer, args.offset(arguments)),
                count_arg,
                (kind, stride, max),
            )
            .map(|(bounded, at)| (bounded, at, stride.next_multiple_of(16), false))
        });
        let inline = gathered.is_none() && batch.is_none() && before.is_none();
        let (bounded, bounded_at, step, clamped) = match gathered.or(batch).or(before) {
            Some(b) => b,
            None => {
                args.refresh(list, arguments, len);
                unsettle_indirect(list);
                list.flush_barriers();
                // Bounded first: the clamp binds a compute pipeline of its own and
                // copies clamped active records into a scratch buffer at offset 0.
                #[cfg(feature = "diagnostics")]
                list.note_op(|| {
                    format!(
                        "clamp of kind {kind} [clamp kind {kind} max {} count {} store {may_store} rects {rects_indirect}]",
                        if max <= 1 { "1".to_string() } else if max <= 64 { "<=64".into() } else { ">64".into() },
                        count.is_some()
                    )
                });
                let Some(bounded) = crate::indirect::bound(
                    list,
                    (&args.buffer, args.offset(arguments)),
                    count_arg,
                    (kind, stride, max),
                ) else {
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.host_const[1].clear();
                self.host_root_views[1].clear();
                (bounded, 0, stride, true)
            }
        };
        use crate::indirect::merge;
        let call = merge::Call {
            calls: list.title_calls(),
            rebinds: self.rebinds(),
            kind,
            pipeline: p.pso.as_raw() as usize,
            single: max == 1 && count.is_none(),
            alone: rects_indirect || (!inline && crate::indirect::hoist_mode() == 2),
            clamped,
            epoch: list.epoch(),
            buffer: bounded.as_raw() as usize,
            at: bounded_at,
            step,
        };
        let joining = merge::on();
        let verdict;
        let joined = if joining || cfg!(feature = "diagnostics") {
            let mut run = list.indirect_run();
            verdict = merge::verdict(run.as_ref().map(|(r, _)| r), &call);
            let joined = verdict == merge::Verdict::Joins
                && joining
                && match run.as_mut() {
                    Some((r, Some(held))) => {
                        let sig_ok = if r.step == stride {
                            true
                        } else if let Some(sig) = host_sig(kind, r.step) {
                            held.signature = sig.into_owned();
                            true
                        } else {
                            false
                        };
                        if sig_ok {
                            r.join(&call, call.epoch);
                        }
                        sig_ok
                    }
                    _ => false,
                };
            if !joined {
                list.record_held(&mut run);
                if let Some((r, _)) = run.as_mut() {
                    r.settled = false;
                }
            }
            joined
        } else {
            verdict = merge::Verdict::First;
            false
        };
        if joining || cfg!(feature = "diagnostics") {
            merge::count(verdict, joined);
        }
        let mut compute_made = Few::default();
        if !joined {
            // Rectangle lists: their vertices expanded and the records rewritten
            // on the GPU, before the draw's own pipeline is bound.
            let mut rect_args: Option<ID3D12Resource> = None;
            let mut rect_vertices: Vec<(u32, D3D12_VERTEX_BUFFER_VIEW)> = Vec::new();
            if rects_indirect {
                match self.indirect_rectangles(list, p, kind, &bounded, stride, max) {
                    Some((a, views)) => {
                        rect_args = Some(a);
                        rect_vertices = views;
                    }
                    None => {
                        why("a rectangle list (not expanded: indexed, unaligned or unknown inputs)");
                        return false;
                    }
                }
            }
            let ran = match kind {
                DRAW if rect_args.is_some() => {
                    let ok = self.prepare_with_pipeline(list, p, false);
                    if ok {
                        for (slot, view) in &rect_vertices {
                            // SAFETY: an open list; the view names a buffer the list keeps.
                            unsafe { list.list.IASetVertexBuffers(*slot, Some(&[*view])) };
                        }
                        self.host_vbs.1 = 0;
                        self.host_vbs_clean = 0;
                    }
                    ok
                }
                DRAW | INDEXED => !rects_indirect && self.prepare_with_pipeline(list, p, kind == INDEXED),
                MESH => self.prepare_with_pipeline(list, p, false),
                DISPATCH => {
                    crate::twin::begin();
                    match self.bind(list, p, true) {
                        Some(made) => {
                            compute_made = made;
                            let skip = self.null_uav && skip_null_uav_dispatches();
                            if skip {
                                null_uav_dropped(&p.name);
                            }
                            !skip
                        }
                        None => false,
                    }
                }
                _ => false,
            };
            if !ran {
                #[cfg(feature = "diagnostics")]
                why(&format!(
                    "prepare failed: {} (topology {}, vertex slots {:#x}, {})",
                    std::mem::take(&mut *WHY_NOT.lock().unwrap_or_else(|e| e.into_inner())),
                    self.topology,
                    p.slots,
                    p.name
                ));
                return false;
            }
            #[cfg(feature = "diagnostics")]
            list.flush_barriers();
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(
                    format!("indirect kind {kind} max {max} at {arguments:#x}"),
                    kind == DISPATCH,
                    false,
                )
            });
            #[cfg(feature = "diagnostics")]
            crate::capture::pass(list, self.targets.first().copied().unwrap_or(0), || {
                self.op_text(
                    format!(
                        "indirect kind {kind} max {max} stride {stride} at {arguments:#x} args {} all {}",
                        crate::shadow::args_text(arguments),
                        title_words(arguments, 8)
                    ),
                    kind == DISPATCH,
                    true,
                )
            });
            list.flush_barriers();
            let epoch = list.epoch();
            if joining && call.single && !call.alone {
                *list.indirect_run() = Some((
                    merge::Run::of(&call, epoch),
                    Some(merge::Held {
                        signature: signature.into_owned(),
                        buffer: bounded.clone(),
                    }),
                ));
                list.hold_indirect();
            } else {
                let arg_buffer = rect_args.as_ref().unwrap_or(&bounded);
                if !inline && crate::indirect::hoist_mode() == 2 {
                    let barrier = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        ..Default::default()
                    };
                    // SAFETY: an open list; the barrier names no resource.
                    unsafe { list.list.ResourceBarrier(&[barrier]) };
                }
                // SAFETY: an open list with everything set; the scratch buffers and
                // host copies are kept alive by the list, and the signature is cached.
                unsafe {
                    list.list.ExecuteIndirect(
                        &*signature,
                        max,
                        arg_buffer,
                        bounded_at,
                        counter.as_ref().map(|(s, _)| &s.buffer),
                        counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                    )
                };
                if joining || cfg!(feature = "diagnostics") {
                    let mut run = list.indirect_run();
                    match run.as_mut() {
                        Some((r, _)) if verdict == merge::Verdict::Joins => r.join(&call, epoch),
                        _ => *run = Some((merge::Run::of(&call, epoch), None)),
                    }
                }
            }
        }
        if kind == DISPATCH {
            list.count_work();
            list.mark_uav_dirty_kinds(true, p.writes_buffer, p.writes_texture);
            if p.writes_buffer {
                list.note_buffer_write();
                self.buffers_written();
            }
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            if !joined {
                let has_twin = crate::twin::any_written();
                crate::twin::commit(list);
                let miss_role = p
                    .stages
                    .first()
                    .and_then(|s| s.shader.ambient)
                    .filter(|&role| role == crate::ambient::Role::Miss && crate::ambient::on());
                if has_twin || miss_role.is_some() {
                    unsettle_indirect(list);
                    if miss_role.is_some_and(|role| self.ambient(list, p, role, &compute_made)) {
                        self.host_pipeline = 0;
                        self.host_roots[1] = 0;
                        self.host_const[1].clear();
                        self.host_root_views[1].clear();
                    }
                }
            }
        } else {
            list.count_work();
            self.drew(list, Some(p));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

fn unsettle_indirect(list: &HostList) {
    list.flush_indirect();
    if let Some((run, _)) = list.indirect_run().as_mut() {
        run.settled = false;
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// `n` dwords of title memory at `address` (diagnostics).
#[cfg(feature = "diagnostics")]
fn title_words(address: u64, n: usize) -> String {
    let mut words = vec![0u32; n];
    // SAFETY: plain words.
    let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), 4 * n) };
    if !crate::host::read_into(address as *const u8, bytes) {
        return "unreadable".into();
    }
    format!("{words:x?}")
}

fn make_host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    signature
}

enum HostSig {
    Static(&'static ID3D12CommandSignature),
    Owned(ID3D12CommandSignature),
}

impl HostSig {
    fn into_owned(self) -> ID3D12CommandSignature {
        match self {
            Self::Static(s) => s.clone(),
            Self::Owned(s) => s,
        }
    }
}

impl std::ops::Deref for HostSig {
    type Target = ID3D12CommandSignature;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Static(s) => s,
            Self::Owned(s) => s,
        }
    }
}

/// once.
fn host_sig(kind: u32, stride: u32) -> Option<HostSig> {
    struct CachedSig(Option<ID3D12CommandSignature>);
    // SAFETY: D3D12 command signatures are free-threaded.
    unsafe impl Send for CachedSig {}
    // SAFETY: D3D12 command signatures are free-threaded.
    unsafe impl Sync for CachedSig {}
    static FAST: [std::sync::OnceLock<CachedSig>; 4] = [const { std::sync::OnceLock::new() }; 4];
    let fast_slot = match (kind, stride) {
        (0, 16) => Some(0),
        (1, 20) => Some(1),
        (2, 12) => Some(2),
        (10, 12) => Some(3),
        _ => None,
    };
    if let Some(slot) = fast_slot {
        return FAST[slot]
            .get_or_init(|| CachedSig(make_host_signature(kind, stride)))
            .0
            .as_ref()
            .map(HostSig::Static);
    }
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(HostSig::Owned(s.clone()));
    }
    let signature = make_host_signature(kind, stride)?;
    made.push(((kind, stride), signature.clone()));
    Some(HostSig::Owned(signature))
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn readable(list: &HostList, u: &UsedResource, view: &View) {
    if u.kind == ResourceType::Sampler || matches!(view, View::Sampler(_)) {
        return;
    }
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((address, len)) = crate::descriptor::host::buffer_range(view)
        && len > 0
        && let Some(shadow) = crate::shadow::find(address, len)
    {
        shadow.refresh(list, address, len);
        if u.kind == ResourceType::Uav {
            shadow.gpu_writes(list, address, len);
        }
    }
    match (view, u.kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            if let Some(h) = crate::resource::host_tex(*resource as This)
                && crate::texture::title_written_flags(h.flags)
            {
                crate::texture::upload(list, *resource as This, &h.texture);
            }
            crate::list::ensure_state(list, *resource as This, SHADER_RESOURCE);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, desc), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Written through its twins, copied in after the dispatch.
            if crate::resource::depth_twin(*resource as This).is_some() {
                crate::twin::note(*resource as This, desc.as_ref());
                return;
            }
            crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
        }
        _ => {}
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_resource(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!(
                "{}x{} f{} flags {:#x} data {:#x}",
                d.Width, d.Height, d.Format.0, d.Flags.0, crate::resource::data_of(r)
            )
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => format!(
            "uav {}",
            texture(*r as This).unwrap_or_else(|| format!(
                "buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ))
        ),
        Some(v @ View::Placed(u, r, d)) => {
            let is = (!*u && r[0] != 1)
                .then(|| crate::descriptor::host::placed_texture(v))
                .flatten();
            let is = match is {
                Some(View::Shader(t, _)) => format!(
                    " is {t:#x} {}",
                    texture(t as This).unwrap_or_else(|| "no host texture".into())
                ),
                _ => String::new(),
            };
            format!(
                "placed uav={u} dim {} {}x{} f{} layout {:#x}{is} at {:#x}",
                r[0],
                u64::from(r[4]) | u64::from(r[5]) << 32,
                r[6],
                r[8],
                r[11],
                u64::from(d[10]) | u64::from(d[11]) << 32
            )
        }
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            let words = crate::shadow::words_text(*address, *size as usize);
            format!("Constant({address:#x}, {size}) {v:?} words {words}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The view heap the last noted command used.
#[cfg(feature = "diagnostics")]
static HEAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// What the slots `indices` of that heap view.
#[cfg(feature = "diagnostics")]
pub(crate) fn report_slots(indices: &[u32]) -> String {
    let heap = HEAP.load(Ordering::Relaxed);
    if heap == 0 {
        return String::new();
    }
    let Some(h) = crate::descriptor::heap(heap as This).host() else {
        return String::new();
    };
    indices.iter().map(|&i| format!(" SLOT {i:#x} {}", h.report_slot(i))).collect()
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

fn stencil_ref(list: &HostList, reference: u32) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

/// Bytes of the zero-filled buffer bound where a root constant buffer or
/// shader resource view has nothing to point at ([`null_root_view`]): the
/// largest constant buffer.
const NULL_ROOT_BYTES: u64 = 64 << 10;

struct NullRoot {
    #[cfg_attr(not(test), allow(dead_code))]
    buffer: ID3D12Resource,
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for NullRoot {}
// SAFETY: as above.
unsafe impl Sync for NullRoot {}

fn make_null_root(device: &ID3D12Device) -> Option<NullRoot> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: NULL_ROOT_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation and initialization of a private upload buffer.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        let mut data = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut data)).ok()?;
        std::ptr::write_bytes(data.cast::<u8>(), 0, NULL_ROOT_BYTES as usize);
        buffer.Unmap(0, None);
        let gpu = buffer.GetGPUVirtualAddress();
        Some(NullRoot { buffer, gpu })
    }
}

fn null_root_view() -> Option<u64> {
    static NULL: std::sync::OnceLock<Option<NullRoot>> = std::sync::OnceLock::new();
    NULL.get_or_init(|| make_null_root(&crate::host::host()?.device))
        .as_ref()
        .map(|n| n.gpu)
}

static NULL_ROOTS: AtomicU64 = AtomicU64::new(0);

fn note_null_root(reason: &'static str, slot: u8, address: Option<u64>) {
    let n = NULL_ROOTS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            reason,
            slot,
            address = ?address.map(|a| format!("{a:#x}")),
            count = n,
            "a root view with nothing to point at: a zero-filled buffer is bound instead"
        );
    }
}

/// # Safety
/// `l` is open and `gpu` lies in a live buffer matching the root parameter type.
unsafe fn set_root_view(
    l: &ID3D12GraphicsCommandList,
    compute: bool,
    srv: bool,
    param: u32,
    gpu: u64,
    uav: bool,
) {
    // SAFETY: guaranteed by caller.
    unsafe {
        match (compute, uav, srv) {
            (false, true, _) => l.SetGraphicsRootUnorderedAccessView(param, gpu),
            (false, false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
            (false, false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
            (true, true, _) => l.SetComputeRootUnorderedAccessView(param, gpu),
            (true, false, false) => l.SetComputeRootConstantBufferView(param, gpu),
            (true, false, true) => l.SetComputeRootShaderResourceView(param, gpu),
        }
    }
}

/// The format of a host view of `texture` whose description names
/// `described` (none without a description): that one, or the texture's
/// own, which is what the host gives a view without a format.
fn bound_format(
    texture: &ID3D12Resource,
    described: Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT>,
) -> u32 {
    match described {
        Some(format) if format.0 != 0 => format.0 as u32,
        // SAFETY: a live texture.
        _ => unsafe { texture.GetDesc() }.Format.0 as u32,
    }
}

#[cfg(test)]
mod group_limit_tests {
    #[test]
    fn dispatches_past_the_host_limit_do_not_fit() {
        assert!(super::dispatch_fits(65_535, 65_535, 65_535));
        assert!(super::dispatch_fits(0, 0, 0));
        assert!(!super::dispatch_fits(65_536, 1, 1));
        assert!(!super::dispatch_fits(1, u32::MAX, 1));
        assert!(!super::dispatch_fits(1, 1, 65_536));
    }
}

#[cfg(test)]
mod null_root_tests {
    use super::*;

    fn device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()? };
        device
    }

    #[test]
    fn the_null_root_view_is_a_zeroed_constant_buffer_sized_buffer() {
        let Some(device) = device() else {
            return;
        };
        let null = make_null_root(&device).expect("a null root buffer");
        assert_ne!(null.gpu, 0);
        assert_eq!(null.gpu % 256, 0);
        // SAFETY: live upload buffer.
        let desc = unsafe { null.buffer.GetDesc() };
        assert!(desc.Width >= NULL_ROOT_BYTES);
        let mut data = std::ptr::null_mut();
        // SAFETY: mapped upload buffer.
        unsafe { null.buffer.Map(0, None, Some(&mut data)).unwrap() };
        // SAFETY: `Width` bytes mapped.
        let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), desc.Width as usize) };
        assert!(bytes.iter().all(|&b| b == 0));
    }

    #[test]
    fn null_roots_are_counted() {
        let before = NULL_ROOTS.load(Ordering::Relaxed);
        note_null_root("test", 3, Some(0x1234));
        note_null_root("test", 3, None);
        assert_eq!(NULL_ROOTS.load(Ordering::Relaxed), before + 2);
    }
}

/// Whether the stages of one draw share a dynamic table they both read
/// (`BOXON_TABLE_STAGES=0` disables; enabled by default).
pub(crate) fn table_stages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_TABLE_STAGES").is_none_or(|v| v != "0"))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StageSpans {
    inline: [(u8, u32, u32); 64],
    len: usize,
    overflow: Vec<(u8, u32, u32)>,
}

impl Default for StageSpans {
    fn default() -> Self {
        Self {
            inline: [(0, 0, 0); 64],
            len: 0,
            overflow: Vec::new(),
        }
    }
}

impl StageSpans {
    fn push(&mut self, item: (u8, u32, u32)) {
        if self.overflow.is_empty() && self.len < self.inline.len() {
            self.inline[self.len] = item;
            self.len += 1;
            return;
        }
        if self.overflow.is_empty() {
            self.overflow.reserve(self.len + 1);
            self.overflow.extend_from_slice(&self.inline[..self.len]);
        }
        self.overflow.push(item);
    }

    fn as_slice(&self) -> &[(u8, u32, u32)] {
        if self.overflow.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.overflow
        }
    }

    fn as_mut_slice(&mut self) -> &mut [(u8, u32, u32)] {
        if self.overflow.is_empty() {
            &mut self.inline[..self.len]
        } else {
            &mut self.overflow
        }
    }
}

impl std::ops::Deref for StageSpans {
    type Target = [(u8, u32, u32)];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Per root table parameter read by `stages`, the slot count up to the last
/// entry read by any stage that forces fresh dynamic slots (`Cbv | Srv`), and
/// up to the last entry read by any stage: `(root_slot, with_fresh, all)`.
pub(crate) fn stage_spans_from<'a>(stages: impl IntoIterator<Item = &'a [UsedResource]>) -> StageSpans {
    let mut spans = StageSpans::default();
    for used in stages {
        let mut fresh_slot = [false; 256];
        for u in used.iter().filter(|u| {
            u.root == RootType::Table && matches!(u.kind, ResourceType::Cbv | ResourceType::Srv)
        }) {
            fresh_slot[usize::from(u.slot)] = true;
        }
        for u in used.iter().filter(|u| u.root == RootType::Table) {
            let n = u.table_offset_dwords / 8 + 1;
            let with = if fresh_slot[usize::from(u.slot)] { n } else { 0 };
            match spans.as_mut_slice().iter_mut().find(|s| s.0 == u.slot) {
                Some(s) => {
                    s.1 = s.1.max(with);
                    s.2 = s.2.max(n);
                }
                None => spans.push((u.slot, with, n)),
            }
        }
    }
    spans
}

#[cfg(test)]
mod table_stage_tests {
    use super::*;

    fn used_table(slot: u8, record: u32, kind: ResourceType) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            slot,
            table_offset_dwords: record * 8,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
        }
    }

    #[test]
    fn stage_spans_combines_fresh_and_all_extents() {
        let stage0 = vec![
            used_table(1, 2, ResourceType::Cbv),
            used_table(2, 1, ResourceType::Uav),
        ];
        let stage1 = vec![
            used_table(1, 5, ResourceType::Srv),
            used_table(2, 4, ResourceType::Uav),
        ];
        assert_eq!(
            stage_spans_from([stage0.as_slice(), stage1.as_slice()]).as_slice(),
            &[(1, 6, 6), (2, 0, 5)]
        );
    }

    #[test]
    fn stage_spans_handles_inline_and_overflow() {
        let inline_used: Vec<_> = (0u8..64)
            .map(|slot| used_table(slot, u32::from(slot), ResourceType::Srv))
            .collect();
        let inline = stage_spans_from([inline_used.as_slice()]);
        assert!(inline.overflow.is_empty());
        assert_eq!(inline.len(), 64);
        assert_eq!(inline[63], (63, 64, 64));

        let overflow_used: Vec<_> = (0u8..65)
            .map(|slot| used_table(slot, u32::from(slot), ResourceType::Uav))
            .collect();
        let overflow = stage_spans_from([overflow_used.as_slice()]);
        assert_eq!(overflow.len(), 65);
        assert_eq!(overflow.overflow.len(), 65);
        assert_eq!(overflow[0], (0, 0, 1));
        assert_eq!(overflow[64], (64, 0, 65));
    }

    #[test]
    fn two_stages_reading_different_depths_share_one_fresh_table() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().unwrap();
        let stage0 = vec![used_table(0, 1, ResourceType::Cbv)];
        let stage1 = vec![used_table(0, 4, ResourceType::Srv)];
        let plan0 = TablePlan::new(&stage0, &[]);
        let plan1 = TablePlan::new(&stage1, &[]);
        let spans = stage_spans_from([stage0.as_slice(), stage1.as_slice()]);

        #[repr(C)]
        struct Args([u32; 4], [u64; 2]);
        let args = Args([0, 64, 1, 0], [0, 0]);
        let mut title_heap = std::ptr::null();
        let heap_iid = windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap::IID;
        assert_eq!(
            crate::descriptor::create_heap(
                std::ptr::null(),
                args.0.as_ptr().cast(),
                (&raw const heap_iid).cast::<crate::object::Iid>(),
                &mut title_heap,
            ),
            windows_sys::Win32::Foundation::S_OK
        );
        let base = crate::object::slot::<extern "system" fn(This) -> u64>(title_heap, 0x48)(
            title_heap,
        );

        let mut state = State::default();
        state.heaps = [title_heap as usize, 0];
        state.graphics = vec![Root::Table(base)];
        let first_made = state.tables(&list, &plan0, false, &spans).expect("stage0 tables");
        let second_made = state.tables(&list, &plan1, false, &spans).expect("stage1 tables");
        assert_eq!(&*second_made, &*first_made);
        assert_eq!(state.dynamic.len(), 1);
        assert_eq!(state.dynamic[0].2, 5);
        drop(state);
        crate::object::slot::<extern "system" fn(This) -> u32>(title_heap, 0x10)(title_heap);
        list.close();
    }

    #[test]
    fn host_state_lost_preserves_table_caches_while_continue_in_clears_them() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("a host list");
        let mut state = State::default();
        state.host_pipeline = 0x1111;
        state.host_roots = [0x2222, 0x3333];
        state.host_heaps = [0x4444, 0x5555];
        state.fresh_tables.insert(
            (99, 2, 7, 0),
            FreshTable {
                first: 3,
                epoch: 0,
                ready: Few::default(),
            },
        );
        state.large_tables.insert(
            7,
            vec![LargeTable {
                records: vec![[1, 2, 3]],
                first: 3,
                epoch: 0,
                ready: Few::default(),
            }],
        );
        state.longest_tables.insert(7, 64);

        state.host_state_lost(&list);
        assert_eq!(state.host_pipeline, 0);
        assert_eq!(state.host_roots, [0, 0]);
        assert_eq!(state.host_heaps, [0, 0]);
        assert_eq!(state.fresh_tables.len(), 1);
        assert_eq!(state.large_tables.len(), 1);
        assert_eq!(state.longest_tables.len(), 1);

        state.continue_in(&list);
        assert!(state.fresh_tables.is_empty());
        assert!(state.large_tables.is_empty());
        assert!(state.longest_tables.is_empty());
        list.close();
    }
}

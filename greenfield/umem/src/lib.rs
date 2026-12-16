//! umem: title memory that IS GPU memory.
//!
//! Every piece of title memory is an amdgpu buffer object allocated through
//! Vulkan as exportable memory (dma-buf), mapped at the title's fixed CPU
//! address with `mmap(MAP_FIXED | MAP_SHARED)` of the dma-buf fd, and visible
//! to the GPU as a `VkBuffer` with a device address. See README.md.

mod freelist;
pub mod gpusel;
mod hostcache;
use hostcache::HostCache;
pub mod lookup;
mod bindlog;
/// The bind log (`UMEM_BINDLOG`) for the renderer's own lines on the same clock (`bindlog_line`).
pub use bindlog::{line as bindlog_line, on as bindlog_on};
pub mod memreport;
pub mod lockwait;
use std::sync::atomic::Ordering::Relaxed;
mod binds;
pub mod derivatives;
mod device;
mod intervals;
pub mod switches;
mod mapping;
mod migrate;
mod pool;
mod query;
pub use migrate::{BatchStats, MigrateRequest, MigrateStats, MigrationTicket, VramChunkInfo};
pub mod loud;
#[cfg_attr(unix, path = "os_unix.rs")]
#[cfg_attr(windows, path = "os_win.rs")]
mod os;
pub mod timeline;
pub use device::{DGC_EXT_NAME, RawDgcFeatures, probe_dgc_feature, query_dgc_caps};

/// Environment variable that disables the broken OEM `VK_LAYER_AMD_switchable_graphics`
/// implicit Vulkan 1.2 layer on Windows hybrid-GPU laptops (`#508`).
pub const DISABLE_AMD_SWITCHABLE_LAYER_ENV: &str = "DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1";

/// Applies the default value `"1"` for [`DISABLE_AMD_SWITCHABLE_LAYER_ENV`] when not already
/// present in the process environment, preserving explicit user overrides (e.g. `=0`).
#[cfg(any(windows, test))]
fn apply_disable_broken_windows_vk_layers_in<F, G>(get: F, set: G)
where
    F: FnOnce(&str) -> Option<std::ffi::OsString>,
    G: FnOnce(&str, &str),
{
    // INVARIANT (#508): Never overwrite an explicit user setting (such as `=0`); only set `=1`
    // when the variable is absent from the environment.
    if get(DISABLE_AMD_SWITCHABLE_LAYER_ENV).is_none() {
        set(DISABLE_AMD_SWITCHABLE_LAYER_ENV, "1");
    }
}

/// Disables known-broken Windows OEM implicit Vulkan layers before `vulkan-1.dll` /
/// `vkCreateInstance` initializes (`#508`).
///
/// On Windows hybrid laptops (AMD Ryzen iGPU + NVIDIA dGPU), the OEM
/// `VK_LAYER_AMD_switchable_graphics` implicit Vulkan 1.2 layer causes
/// `vkEnumeratePhysicalDevices` to fail immediately with `VK_INCOMPLETE`. Setting
/// `DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1=1` before loading the Vulkan loader or calling
/// `vkCreateInstance` bypasses that layer while preserving any explicit user override (e.g. `=0`).
///
/// No-op on non-Windows targets.
pub fn disable_broken_windows_vk_layers() {
    #[cfg(windows)]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            apply_disable_broken_windows_vk_layers_in(
                |k| std::env::var_os(k),
                |k, v| {
                    // SAFETY: Guarded by `Once` and executed prior to Vulkan loader / instance
                    // initialization (`load_entry`) so no concurrent Vulkan loader readers race on
                    // `DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1`.
                    unsafe { std::env::set_var(k, v) };
                },
            );
        });
    }
}

/// Load the Vulkan entry point (`vulkan-1.dll` via `raw-dylib` on Windows, `ash::Entry::load` on Unix).
///
/// INVARIANT (#508): Calls [`disable_broken_windows_vk_layers`] before loading the Vulkan loader
/// so `VK_LAYER_AMD_switchable_graphics` cannot break `vkEnumeratePhysicalDevices` on Windows
/// hybrid laptops.
pub fn load_entry() -> Result<ash::Entry> {
    disable_broken_windows_vk_layers();
    unsafe { os::load_entry() }
}
pub use os::reserve;

use ash::vk;
use freelist::FreeList;
use lookup::{Lookup, RecordData, ADDR_LIMIT, PAGE};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};

pub const KIB: u64 = 1 << 10;
pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// Where memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// VRAM through resizable BAR: CPU writes fast (write-combined), reads very slow.
    Vram,
    /// GTT (system RAM), host-cached and coherent: CPU and GPU both read well.
    GttCached,
    /// GTT, write-combined: CPU writes fast, reads slow. Spill target of `Vram`.
    GttWriteCombined,
}

impl Kind {
    pub const ALL: [Kind; 3] = [Kind::Vram, Kind::GttCached, Kind::GttWriteCombined];

    /// Map Xbox memory attributes to a placement. `None` = CPU-only, not ours.
    /// Inferred from measured values: GPU bits are 0x2000 (cached GPU memory)
    /// and 0x800 (GPU memory without CPU access, e.g. 0x801: biggest GPU reads);
    /// 0x400 = write-combined.
    /// 0x2404 / 0x801 -> VRAM; 0x2004 / 0x22004 -> GTT cached; 0x4 -> None.
    /// Decide by the allocation attributes, never by the current protection.
    pub fn from_xbox_attributes(attr: u32) -> Option<Kind> {
        const GPU_CACHED: u32 = 0x2000;
        const GPU_NO_CPU: u32 = 0x800;
        const WRITE_COMBINE: u32 = 0x400;
        if attr & (GPU_CACHED | GPU_NO_CPU) == 0 { None }
        else if attr & (WRITE_COMBINE | GPU_NO_CPU) != 0 { Some(Kind::Vram) }
        else { Some(Kind::GttCached) }
    }
    fn index(self) -> usize { self as usize }
}

#[derive(Debug)]
pub enum Error {
    Invalid(&'static str),
    /// The range overlaps memory this library already maps.
    Overlap,
    UnknownBlock,
    NoMemoryType(Kind),
    OutOfMemory(Kind),
    Vulkan(vk::Result),
    Os(std::io::Error),
    Setup(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for Error {}
impl From<vk::Result> for Error {
    fn from(r: vk::Result) -> Self { Error::Vulkan(r) }
}
pub type Result<T> = std::result::Result<T, Error>;

/// CPU protection of a mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prot { None, Read, ReadWrite }

/// Title addresses the GPU reaches lie below `1 << TITLE_ADDRESS_BITS`: one sparse window (the title
/// window, window 0) holds them all at device address `bias + title address`, which shaders reach
/// through views of it (`boxon_vkshader::emit::TITLE_ADDRESS_BITS`; vkback's tests check that the two
/// agree). A window is that big: `WIN_SHIFT`.
pub const TITLE_ADDRESS_BITS: u32 = 37;
/// The device address umem asks for title address 0 (capture replay): every title mapping is bound into
/// sparse windows at `title address + bias` (see [`Memory::device_bias`]; RADV ORs its PRT bit in, so the
/// bias it gives is 0xffff_e000_0000_0000, flatva.md). Needs sparse binding and
/// bufferDeviceAddressCaptureReplay on Unix; on Windows WDDM or narrow `sparseAddressSpaceSize`
/// devices (`#490`), `umem` omits `VkBufferOpaqueCaptureAddressCreateInfo` and lets the driver
/// assign each sparse window's VA (window 0 still satisfies `device_address == title_address + bias`).
pub const BIAS_REQUEST: u64 = 0xffff_a000_0000_0000;

pub type LogFn = Arc<dyn Fn(&str) + Send + Sync>;

#[derive(Clone)]
pub struct Config {
    /// Size of the shared chunks small commits are suballocated from.
    pub chunk_size: u64,
    /// Largest single buffer object; bigger commits become several extents.
    pub max_bo: u64,
    /// Keep this much of the VRAM heap budget free (spill before the driver says no).
    pub vram_headroom: u64,
    /// Artificial cap on VRAM bytes this library holds (tests, or a hard budget).
    pub vram_limit: Option<u64>,
    /// The GPU to use: a `gpusel` selector as the user wrote it (PCI address, device UUID or a piece
    /// of the name; boxon.toml `[gpu] device`), never a list position. None: `BOXON_GPU`, else (unset
    /// or `auto`) the first discrete GPU able to run the engine, else the first able integrated one.
    pub gpu: Option<String>,
    /// Enable every Vulkan 1.0-1.3 feature the device offers (a renderer shares this device).
    pub full_features: bool,
    /// Place EVERY commit in this kind whatever was asked (`UMEM_PLACE=gtt|gttwc|vram` set it until the
    /// merge of test-1129b; placement by attribute is the default since, boxon-hle umem.rs
    /// `TITLE_VRAM_MAX`). For callers that still read the memory with the CPU (VRAM reads: 0.01 GB/s).
    /// Pools keep the kind they are created with (their creator chooses).
    pub force_kind: Option<Kind>,
    pub log: LogFn,
}
impl Default for Config {
    fn default() -> Self {
        Config {
            chunk_size: 64 * MIB,
            max_bo: GIB,
            vram_headroom: GIB,
            // The title's cap comes from the PE at init (boxon-hle umem.rs `TITLE_VRAM_MAX`; was `UMEM_VRAM_MAX_MB`).
            vram_limit: None,
            gpu: None,
            full_features: false,
            force_kind: None,
            log: Arc::new(|s| eprintln!("umem: {s}")),
        }
    }
}

/// One buffer object piece of a block, as the GPU sees it.
#[derive(Clone, Copy, Debug)]
pub struct Extent {
    /// Offset of this piece inside the block.
    pub block_offset: u64,
    pub len: u64,
    pub memory: vk::DeviceMemory,
    pub memory_offset: u64,
    pub buffer: vk::Buffer,
    /// Same as `memory_offset` (the buffer is bound at 0 of its memory).
    pub buffer_offset: u64,
    pub device_address: u64,
}

#[derive(Clone, Debug)]
pub struct Block {
    pub id: u64,
    /// Where it was actually placed.
    pub kind: Kind,
    /// What the caller asked for (differs after a spill).
    pub requested: Kind,
    pub addr: usize,
    pub len: u64,
    pub extents: Vec<Extent>,
}
impl Block {
    pub fn device_address(&self) -> u64 { self.extents[0].device_address }
    pub fn memory(&self) -> vk::DeviceMemory { self.extents[0].memory }
    pub fn buffer(&self) -> vk::Buffer { self.extents[0].buffer }
}

/// A lazily backed physical page pool (see `Memory::create_pool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pool(pub u64);

/// Where the GPU sees a CPU address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuLocation {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub device_address: u64,
    /// Bytes from the address to the end of the mapping it hit.
    pub remaining: u64,
}

/// Queried `VK_EXT_device_generated_commands` device capabilities (`#468`).
///
/// Populated only for `full_features` devices where both `VK_EXT_device_generated_commands`
/// and `VK_KHR_maintenance5` are enabled and `deviceGeneratedCommands == VK_TRUE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DgcCaps {
    /// True when `VK_EXT_device_generated_commands` is enabled with `deviceGeneratedCommands`.
    pub supported: bool,
    /// `VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT::dynamicGeneratedPipelineLayout`.
    pub dynamic_pipeline_layout: bool,
    /// `VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT::deviceGeneratedCommandsMultiDrawIndirectCount`.
    pub multi_draw_indirect_count: bool,
    /// `maxIndirectSequenceCount`.
    pub max_indirect_sequence_count: u32,
    /// `maxIndirectCommandsTokenCount`.
    pub max_indirect_commands_token_count: u32,
    /// `maxIndirectCommandsTokenOffset`.
    pub max_indirect_commands_token_offset: u32,
    /// `maxIndirectCommandsIndirectStride`.
    pub max_indirect_commands_indirect_stride: u32,
    /// `supportedIndirectCommandsShaderStages` bitmask.
    pub supported_indirect_commands_shader_stages: u32,
    /// `supportedIndirectCommandsInputModes` bitmask.
    pub supported_indirect_commands_input_modes: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Budget {
    pub heap_size: u64,
    /// VK_EXT_memory_budget: what the process may use, and uses now (all of it, not only ours).
    pub heap_budget: u64,
    pub heap_usage: u64,
    /// Bytes of buffer objects this library holds for the kind.
    pub held: u64,
    /// Bytes handed out to commits.
    pub used: u64,
    /// `true` when `heap_budget`/`heap_usage` came from `VK_EXT_memory_budget`; `false` when the
    /// extension is absent and `heap_budget == heap_size`, `heap_usage == 0` are placeholders (so
    /// `heap_usage` cannot be used to see pressure). Feeds the `auto` streaming budget (#272).
    pub budget_ext: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub spills: u64,
    /// `UMEM_LAZY_UNBIND`: unview ranges left bound on the GPU, and stale ranges unbound later
    /// (their chunk range freed). Replaced by a later bind: the difference, roughly.
    pub unbinds_left: u64,
    pub unbinds_late: u64,
    /// Left-bound ranges a bind replaced (an unbind saved); stray-write detector checks made, failed
    /// to map, changed while shown elsewhere (fine), changed while shown nowhere (suspected strays).
    pub unbinds_saved: u64,
    pub stale_checks: u64,
    pub stale_checks_failed: u64,
    pub stale_changed_viewed: u64,
    pub stale_strays: u64,
    pub chunks_created: u64,
    pub chunks_freed: u64,
    /// Mappings entered into the lookup, and the `run`s of earlier mappings rewritten for them
    /// (`set_runs_before`): what the lock-free `span_of` costs the writers.
    pub maps_entered: u64,
    pub run_updates: u64,
    /// vkQueueBindSparse calls (one per flush of queued binds, `binds`).
    pub bind_flushes: u64,
    /// Binds and unbinds queued, and the SparseMemoryBinds the flushes sent for them after merging
    /// adjacent ones (`binds::merge`).
    pub binds_queued: u64,
    pub binds_sent: u64,
    /// Views entered without a window bind: the title's CPU-only view spaces (`pool_view_cpu_only`, #236).
    pub cpu_only_maps: u64,
    /// Views entered without a window bind because they are in the caller's own host range (#260).
    pub host_maps: u64,
    /// Lock-free lookups that answered "not mapped" for a mapping caught in a change
    /// (`Lookup::busy_answers`, audit U3).
    pub lookup_busy: u64,
}

/// A chunk's Vulkan objects before they are booked (`Memory::make_chunk`, `Memory::enter_chunk`).
pub(crate) struct RawChunk {
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    handle: os::OsHandle,
    device_address: u64,
    mem_type: u32,
}

#[cfg(test)]
impl RawChunk {
    pub(crate) fn fake(id: i32) -> Self {
        Self { memory: vk::DeviceMemory::null(), buffer: vk::Buffer::null(), handle: os::OsHandle::fake(id), device_address: 0, mem_type: 0 }
    }
}

/// A chunk allocated outside `Memory::state` waiting to be entered or freed if unused.
pub(crate) struct MadeChunk {
    pub(crate) kind: Kind,
    pub(crate) size: u64,
    pub(crate) dedicated: bool,
    pub(crate) raw: RawChunk,
}

/// Result of attempting to satisfy `commit_prot` extents under `Memory::state`.
pub(crate) enum CommitAlloc {
    Ready(Vec<ExtentState>),
    Need(Vec<(u64, bool)>),
}

struct Chunk {
    kind: Kind,
    memory: vk::DeviceMemory,
    buffer: vk::Buffer,
    handle: os::OsHandle,
    mem_type: u32,
    size: u64,
    device_address: u64,
    free: FreeList,
    dedicated: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct ExtentState {
    pub(crate) block_off: u64,
    pub(crate) len: u64,
    pub(crate) chunk: u32,
    pub(crate) chunk_off: u64,
}

struct BlockState {
    kind: Kind,
    extents: Vec<ExtentState>,
    /// Starts of all live mappings of this block (primary and views).
    mappings: BTreeSet<usize>,
}

struct PoolState { block: u64, kind: Kind, size: u64, chunk_size: u64, backing: Vec<Option<(u32, Kind)>> }

/// `run`: bytes from the mapping's start that stay one GPU range (it and the mappings that follow at
/// the following CPU addresses and chunk offsets); the lookup record holds a copy (`RecordData::run`).
/// `cpu`: the range is mapped for the CPU too (`map_fd` at its title address); false: a GPU-only view
/// ([`Memory::pool_view_gpu_only`]), bound on the GPU with nothing mapped for the CPU (the caller's
/// reservation stays as it was).
struct Mapping {
    len: u64, block: u64, recs: Vec<(u32, u64, u64)>, chunk: u32, chunk_off: u64, run: u64, cpu: bool, prot: Prot,
    /// Bound in a sparse window. False for a view in one of the title's CPU-only view spaces
    /// (`pool_view_cpu_only`, #236) or in the caller's host range (`pool_view_cpu_batch`, #260): its lookup records
    /// name the chunk's own buffer, and its unview queues no unbind.
    gpu: bool,
}

/// `UMEM_LAZY_UNBIND`: a title range unviewed but still bound on the GPU (`State::stale`, by start).
#[derive(Clone)]
pub(crate) struct Stale {
    end: usize,
    chunk: u32,
    chunk_off: u64,
    made: std::time::Instant,
    /// The stray-write detector (sampled): a hash of the range's bytes when it was unviewed.
    sample: Option<u64>,
}

/// One left-bound range in this many gets a content sample (`Stale::sample`).
const STALE_SAMPLE: u64 = 64;

/// A cheap hash of `len` bytes at `p` (the detector compares two of them).
pub(crate) unsafe fn content_hash(p: *const u8, len: usize) -> u64 {
    let words = std::slice::from_raw_parts(p as *const u64, len / 8);
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w).wrapping_mul(0x0100_0000_01b3).rotate_left(5))
}

#[derive(Clone, Copy)]
pub(crate) struct Window { pub(crate) buffer: vk::Buffer, da: u64 }

/// One window is the title window ([`TITLE_ADDRESS_BITS`]); the HLE's pool window (`host_range`) is another.
const WIN_SHIFT: u32 = TITLE_ADDRESS_BITS;
const WIN_SIZE: u64 = 1 << WIN_SHIFT;

/// The `run` of a mapping's record at `rec_start`: `run` counts from the mapping's start, a record's from its own.
///
/// INVARIANT (#260): every writer of a record's run goes through this. A mapping across a window boundary has two
/// records, and an unbound one's name its chunk's own buffer: the mapping's run on the second would reach past it.
fn record_run(run: u64, map_start: u64, rec_start: u64) -> u64 {
    run - (rec_start - map_start)
}

/// A mapping's lookup records, one per window it is in: (start, length, run). `run` is the mapping's.
fn window_pieces(start: u64, len: u64, run: u64) -> impl Iterator<Item = (u64, u64, u64)> {
    let end = start + len;
    let cut = move |s: u64| end.min(((s >> WIN_SHIFT) + 1) << WIN_SHIFT);
    std::iter::successors(Some(start), move |&s| Some(cut(s)).filter(|&n| n < end))
        .map(move |s| (s, cut(s) - s, record_run(run, start, s)))
}

struct State {
    next_block: u64,
    next_chunk: u32,
    blocks: HashMap<u64, BlockState>,
    maps: BTreeMap<usize, Mapping>,
    chunks: HashMap<u32, Chunk>,
    pools: HashMap<u64, PoolState>,
    windows: HashMap<u64, Window>,
    by_kind: [Vec<u32>; 3],
    stats: Stats,
    /// Title ranges (start -> end) and chunks (-> claims) of operations whose system calls run
    /// outside the lock now (`mapping`); `Memory::idle` is signalled when one is dropped.
    busy: BTreeMap<usize, usize>,
    busy_chunks: HashMap<u32, u32>,
    waiters: usize,
    /// `UMEM_LAZY_UNBIND`: title ranges unviewed but left bound on the GPU (start -> end, chunk,
    /// chunk offset of start). A bind of the range replaces its entry; the ones naming a chunk range
    /// are unbound before that range is freed (`unbind_stale`).
    stale: BTreeMap<usize, Stale>,
    /// `stale` entries by age (oldest first; one replaced or unbound since, or made again, is skipped):
    /// entries older than `UMEM_LAZY_UNBIND_MS` are unbound by the sender (`expire_stale`).
    stale_age: std::collections::VecDeque<(std::time::Instant, usize)>,
    /// Unviews left bound so far: every `STALE_SAMPLE`th gets a content sample.
    stale_count: u64,
    /// Set by `unview` around its carve: removed mappings go to `stale` instead of being unbound.
    lazy_now: bool,
    /// The caller's own address space (start -> end, merged; [`Memory::host_range`]): never a title
    /// address, so no shader reaches it and the title window need not hold it.
    host: BTreeMap<usize, usize>,
}

impl State {
    /// Whether `[start, start + len)` lies wholly in one of the caller's own ranges (`host`).
    fn in_host(&self, start: usize, len: u64) -> bool {
        self.host.range(..=start).next_back().is_some_and(|(_, &e)| start as u64 + len <= e as u64)
    }

    /// Adds `[start, start + len)` to `host`, merged with the ranges it touches.
    /// Returns the merged `(start, end)` interval (saturated on overflow).
    fn add_host(&mut self, start: usize, len: u64) -> (usize, usize) {
        let len_usize = usize::try_from(len).unwrap_or(usize::MAX);
        let (mut s, mut e) = (start, start.saturating_add(len_usize));
        if let Some((&ps, &pe)) = self.host.range(..=s).next_back() {
            if pe >= s {
                s = ps;
                e = e.max(pe);
            }
        }
        let touched: Vec<(usize, usize)> = self.host.range(s..=e).map(|(&a, &b)| (a, b)).collect();
        for (a, b) in touched {
            self.host.remove(&a);
            e = e.max(b);
        }
        self.host.insert(s, e);
        (s, e)
    }

    pub(crate) fn new() -> State {
        State { next_block: 0, next_chunk: 0, blocks: HashMap::new(), maps: BTreeMap::new(), chunks: HashMap::new(),
            pools: HashMap::new(), windows: HashMap::new(),
            by_kind: Default::default(), stats: Stats::default(),
            busy: BTreeMap::new(), busy_chunks: HashMap::new(), waiters: 0, stale: BTreeMap::new(), stale_age: std::collections::VecDeque::new(), stale_count: 0, lazy_now: false, host: BTreeMap::new() }
    }

    /// Books a chunk made by `Memory::make_chunk` (under the state lock).
    pub(crate) fn enter_chunk(&mut self, held: &[std::sync::atomic::AtomicU64; 3], kind: Kind, size: u64, dedicated: bool, raw: RawChunk) -> u32 {
        let RawChunk { memory, buffer, handle, device_address: da, mem_type } = raw;
        let id = self.next_chunk;
        self.next_chunk += 1;
        bindlog::line(format_args!("chunk new {id} mem={:#x} buf={:#x} da={da:#x} size={size:#x} {kind:?}",
            vk::Handle::as_raw(memory), vk::Handle::as_raw(buffer)));
        self.chunks.insert(id, Chunk { kind, memory, buffer, handle, mem_type, size, device_address: da,
            free: FreeList::new(size), dedicated });
        self.by_kind[kind.index()].push(id);
        held[kind.index()].fetch_add(size, Relaxed);
        self.stats.chunks_created += 1;
        id
    }
}

/// Tries to satisfy `len` bytes of `kind` from existing chunks in `st` and any `made` chunks
/// allocated outside `Memory::state`. Rolls back any tentative free-list carvings in `st` and
/// returns `CommitAlloc::Need(missing)` when chunks must be created outside the lock; otherwise
/// enters only the needed `made` chunks into `st` and returns `CommitAlloc::Ready(extents)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_alloc_extents(
    st: &mut State,
    held: &[std::sync::atomic::AtomicU64; 3],
    used: &[std::sync::atomic::AtomicU64; 3],
    cfg_chunk_size: u64,
    max_bo: u64,
    kind: Kind,
    len: u64,
    made: &mut Vec<MadeChunk>,
) -> CommitAlloc {
    let chunk_size = cfg_chunk_size.min(max_bo);
    // INVARIANT (#194): Cap Kind::Vram commit extents to `chunk_size` (64 MiB) so large
    // monolithic title heaps split into independent `chunk_size` BOs whose clean-texture
    // slices can be demoted to GTTWC without being pinned by unrelated buffers/targets.
    let max_extent = if kind == Kind::Vram { chunk_size } else { max_bo };
    enum Source {
        Existing { chunk: u32, chunk_off: u64 },
        Made { idx: usize, chunk_off: u64 },
    }
    let mut planned: Vec<(u64, u64, Source)> = Vec::new();
    let mut carved_existing: Vec<(u32, u64, u64)> = Vec::new();
    let mut made_free: Vec<Option<FreeList>> = made
        .iter()
        .map(|m| (m.kind == kind).then(|| FreeList::new(m.size)))
        .collect();
    let mut made_used: Vec<bool> = vec![false; made.len()];
    let mut missing: Vec<(u64, bool)> = Vec::new();
    let mut missing_free: Vec<Option<FreeList>> = Vec::new();

    let mut off = 0u64;
    while off < len {
        let n = (len - off).min(max_extent);
        let align = if os::needs_64k_suballoc() || n >= 64 * KIB { 64 * KIB } else { PAGE };
        if n <= chunk_size / 2 {
            let mut found = None;
            for &id in &st.by_kind[kind.index()] {
                let c = st.chunks.get_mut(&id).unwrap();
                if c.dedicated { continue; }
                if let Some(chunk_off) = c.free.alloc(n, align) {
                    found = Some((id, chunk_off));
                    break;
                }
            }
            if let Some((chunk, chunk_off)) = found {
                carved_existing.push((chunk, chunk_off, n));
                planned.push((off, n, Source::Existing { chunk, chunk_off }));
            } else {
                let mut found_made = None;
                for (mi, m) in made.iter().enumerate() {
                    if m.kind != kind || m.dedicated || m.size != chunk_size { continue; }
                    if let Some(chunk_off) = made_free[mi].as_mut().unwrap().alloc(n, align) {
                        made_used[mi] = true;
                        found_made = Some((mi, chunk_off));
                        break;
                    }
                }
                if let Some((idx, chunk_off)) = found_made {
                    planned.push((off, n, Source::Made { idx, chunk_off }));
                } else {
                    let mut fit_missing = false;
                    for f in missing_free.iter_mut().flatten() {
                        if f.alloc(n, align).is_some() {
                            fit_missing = true;
                            break;
                        }
                    }
                    if !fit_missing {
                        let mut f = FreeList::new(chunk_size);
                        f.alloc(n, align).unwrap();
                        missing.push((chunk_size, false));
                        missing_free.push(Some(f));
                    }
                }
            }
        } else {
            let mut found_made = None;
            for (mi, m) in made.iter().enumerate() {
                if m.kind == kind && m.dedicated && m.size == n && !made_used[mi] {
                    made_used[mi] = true;
                    made_free[mi].as_mut().unwrap().alloc(n, PAGE).unwrap();
                    found_made = Some(mi);
                    break;
                }
            }
            if let Some(idx) = found_made {
                planned.push((off, n, Source::Made { idx, chunk_off: 0 }));
            } else {
                missing.push((n, true));
                missing_free.push(None);
            }
        }
        off += n;
    }

    if !missing.is_empty() {
        for (id, chunk_off, piece_len) in carved_existing {
            st.chunks.get_mut(&id).unwrap().free.free(chunk_off, piece_len);
        }
        return CommitAlloc::Need(missing);
    }

    let mut made_ids = vec![0u32; made.len()];
    let mut remaining = Vec::new();
    for (mi, m) in std::mem::take(made).into_iter().enumerate() {
        if made_used[mi] {
            let id = st.enter_chunk(held, m.kind, m.size, m.dedicated, m.raw);
            st.chunks.get_mut(&id).unwrap().free = made_free[mi].take().unwrap();
            made_ids[mi] = id;
        } else {
            remaining.push(m);
        }
    }
    *made = remaining;

    let extents = planned
        .into_iter()
        .map(|(block_off, piece_len, src)| {
            let (chunk, chunk_off) = match src {
                Source::Existing { chunk, chunk_off } => (chunk, chunk_off),
                Source::Made { idx, chunk_off } => (made_ids[idx], chunk_off),
            };
            ExtentState { block_off, len: piece_len, chunk, chunk_off }
        })
        .collect();
    used[kind.index()].fetch_add(len, Relaxed);
    CommitAlloc::Ready(extents)
}

pub struct Memory {
    cfg: Config,
    _entry: ash::Entry,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    gpu_type: gpusel::GpuType,
    vendor_id: u32,
    subgroup_limits: gpusel::SubgroupLimits,
    device: ash::Device,
    ext: os::ExtDev,
    queue_family: u32,
    has_budget: bool,
    capture_replay: bool,
    sparse_address_space_size: u64,
    /// True while sparse windows are created with pinned `BIAS_REQUEST` opaque capture addresses
    /// (Unix/RADV). False on Windows WDDM, narrow `sparseAddressSpaceSize` devices, or after a
    /// runtime `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS` fallback (`#490`).
    pinned_va: std::sync::atomic::AtomicBool,
    gpl_fast: bool,
    present_wait: bool,
    ray_query: bool,
    /// `VK_EXT_swapchain_colorspace` on the instance (#217).
    swapchain_colorspace: bool,
    /// `VK_EXT_hdr_metadata` on the device (#217).
    hdr_metadata: bool,
    debug_utils: bool,
    host_image_copy: bool,
    fragment_shading_rate: bool,
    pipeline_robustness: bool,
    /// `VK_EXT_memory_priority` enabled with `memoryPriority` feature active (#453).
    memory_priority: bool,
    /// `VK_EXT_device_generated_commands` enabled with `deviceGeneratedCommands` feature active (#468).
    dgc_caps: DgcCaps,
    compute_derivatives: derivatives::ComputeDerivatives,
    sparse_queue: vk::Queue,
    present_queue: Option<(vk::Queue, u32)>,
    compute_queue: Option<(vk::Queue, u32)>,
    title_compute_queue: Option<(vk::Queue, u32)>,
    title_compute_queue_dedicated: bool,
    transfer_queue: Option<(vk::Queue, u32)>,
    /// Binds ordered against the reader's GPU work (`binds`).
    order: binds::Order,
    device_bias: std::sync::atomic::AtomicU64,
    types: [Option<u32>; 3],
    heaps: [u32; 3],
    max_bo: u64,
    lookup: Lookup,
    state: Mutex<State>,
    /// A claim was dropped (`mapping`).
    idle: Condvar,
    /// Per kind: bytes of device memory held, and of it given out. Changed only under `state`;
    /// read without it (`budget`: the renderer asked through the state lock and waited there
    /// for the title's mapping thread, which holds it through mmap/munmap; streaming.md).
    held: [std::sync::atomic::AtomicU64; 3],
    used: [std::sync::atomic::AtomicU64; 3],
    /// Monotonic lock-free cache of registered `host_range` `(start, end)` intervals.
    host_cache: HostCache,
    /// Monotonic generation incremented whenever title-to-GPU mappings are inserted or carved.
    map_gen: std::sync::atomic::AtomicU64,
    /// The Vulkan command pool + fence of the last finished migration batch, reused by the next one
    /// (`#194`, `#235`); a batch in flight owns its own (`MigrationTicket`).
    migrate_dma: Mutex<Option<migrate::DmaState>>,
    /// DMA command buffers submitted for migration batches since creation (one per batch, `#235`).
    migrate_submits: std::sync::atomic::AtomicU64,
}

/// CPU reads of VRAM or write-combined GTT by our own code, per caller: bytes since the last
/// warning, when that was.
static SLOW_READS: Mutex<Vec<(&'static str, u64, Option<std::time::Instant>)>> = Mutex::new(Vec::new());
/// A warning sink callback.
type WarnFn = Box<dyn Fn(&str) + Send + Sync>;

/// Bind-run updates `(start, len, bound)` produced by carving mappings.
pub(crate) type BindRuns = Vec<(usize, u64, bool)>;

/// Where the warnings go (stderr until set).
static WARN_SINK: std::sync::OnceLock<WarnFn> = std::sync::OnceLock::new();

/// Sends the slow-read warnings to `f` (vkback: its log).
pub fn set_warn_sink(f: Box<dyn Fn(&str) + Send + Sync>) {
    let _ = WARN_SINK.set(f);
}

/// Counts `len` bytes of a CPU read of VRAM/GTT-WC by `caller`; warns once per caller per 5 s:
/// `"CPU read of VRAM: X MB by <caller>"`. Returns the warning when one is due (tests).
pub fn slow_read(caller: &'static str, len: u64) -> Option<String> {
    let mut v = crate::lockwait::lock(&SLOW_READS).unwrap_or_else(|e| e.into_inner());
    let i = match v.iter().position(|e| e.0 == caller) {
        Some(i) => i,
        None => {
            v.push((caller, 0, None));
            v.len() - 1
        }
    };
    let e = &mut v[i];
    e.1 += len;
    let now = std::time::Instant::now();
    if e.2.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
        return None;
    }
    let line = format!("WARN CPU read of VRAM: {:.1} MB by {caller} (VRAM/write-combined GTT reads at 0.02-0.16 GB/s)", e.1 as f64 / 1048576.0);
    e.1 = 0;
    e.2 = Some(now);
    drop(v);
    warn(&line);
    Some(line)
}

/// One line to the warn sink (vkback: its log), or stderr before one is set.
pub fn warn(line: &str) {
    match WARN_SINK.get() {
        Some(f) => f(line),
        None => eprintln!("{line}"),
    }
}

fn os_err() -> Error { Error::Os(std::io::Error::last_os_error()) }

impl Memory {
    /// A chunk's Vulkan objects (memory, buffer, device address, OS handle), made without the state lock.
    /// [`Self::enter_chunk`] books it.
    pub(crate) unsafe fn make_chunk(&self, kind: Kind, size: u64) -> Result<RawChunk> {
        os::make_chunk(self, kind, size)
    }

    /// Frees a chunk made by [`Self::make_chunk`] that was never booked (no mapping, bind or GPU use named it).
    pub(crate) unsafe fn free_raw_chunk(&self, raw: RawChunk) {
        self.device.destroy_buffer(raw.buffer, None);
        self.device.free_memory(raw.memory, None);
        os::release_handle(raw.handle);
    }

    /// Books a chunk made by [`Self::make_chunk`] (under the state lock).
    pub(crate) fn enter_chunk(&self, st: &mut State, kind: Kind, size: u64, dedicated: bool, raw: RawChunk) -> u32 {
        st.enter_chunk(&self.held, kind, size, dedicated, raw)
    }

    unsafe fn destroy_chunk(&self, st: &mut State, id: u32) {
        self.unbind_stale(st, id, 0, u64::MAX);
        if let Some(c) = st.chunks.remove(&id) {
            bindlog::line(format_args!("chunk dead {id} da={:#x} size={:#x}", c.device_address, c.size));
            self.bury(c.handle, c.buffer, c.memory);
            st.by_kind[c.kind.index()].retain(|&x| x != id);
            self.held[c.kind.index()].fetch_sub(c.size, Relaxed);
            st.stats.chunks_freed += 1;
        }
    }

    /// `UMEM_LAZY_UNBIND`: unbinds the stale ranges (`State::stale`) that name chunk `id` between
    /// `from` and `to`, before that memory is freed or handed to another allocation. Queued like any
    /// unbind, so they go in a flush numbered before the chunk's burial (`bury` forces one after them).
    pub(crate) fn unbind_stale(&self, st: &mut State, id: u32, from: u64, to: u64) {
        if st.stale.is_empty() { return; }
        let hit: Vec<usize> = st.stale.iter()
            .filter(|(&s, v)| v.chunk == id && v.chunk_off < to && v.chunk_off + (v.end - s) as u64 > from)
            .map(|(&s, _)| s).collect();
        for s in hit {
            // A whole entry is unbound: a part of it outside [from, to) names memory that stays, but
            // nothing reads an unviewed range, so unbinding more than needed is safe.
            self.retire_stale(st, s);
        }
    }

    /// Unbinds the stale entry at `s` (queued), checking its content sample first if it has one.
    fn retire_stale(&self, st: &mut State, s: usize) {
        let Some(v) = st.stale.remove(&s) else { return };
        st.stats.unbinds_late += 1;
        if let Some(before) = v.sample {
            self.check_sample(st, s, &v, before);
        }
        let _ = self.queue_bind(st, s, (v.end - s) as u64, vk::DeviceMemory::null(), 0, false);
    }

    /// The stray-write detector: the range's bytes, read through a temporary CPU view of its chunk,
    /// against the hash taken at the unview. A change while no view shows those bytes is a write
    /// through the stale GPU binding (or another GPU write to that memory): counted and logged. It sees
    /// writes only (and only in sampled ranges), never reads through a stale binding.
    fn check_sample(&self, st: &mut State, s: usize, v: &Stale, before: u64) {
        let Some(c) = st.chunks.get(&v.chunk) else { return };
        let len = v.end - s;
        let Some(now) = (unsafe { os::hash_sample(&c.handle, v.chunk_off, len) }) else {
            st.stats.stale_checks_failed += 1;
            return;
        };
        st.stats.stale_checks += 1;
        if now == before { return; }
        // Shown at another address meanwhile (the title may write it there): not a stray write.
        let (lo, hi) = (v.chunk_off, v.chunk_off + len as u64);
        let elsewhere = st.maps.values().any(|m| m.chunk == v.chunk && m.chunk_off < hi && m.chunk_off + m.len > lo);
        if elsewhere {
            st.stats.stale_changed_viewed += 1;
        } else {
            st.stats.stale_strays += 1;
            if st.stats.stale_strays <= 16 {
                self.log(&format!("umem: UMEM_LAZY_UNBIND stray-write detector: {s:#x}+{len:#x} changed while unviewed and shown nowhere ({:.0} ms after its unview): a GPU write through a stale binding?", v.made.elapsed().as_secs_f64() * 1e3));
            }
        }
    }

    /// `UMEM_LAZY_UNBIND`: unbinds the stale ranges older than the window (`UMEM_LAZY_UNBIND_MS`):
    /// an unview is undone on the GPU within that bound, unless a bind of the range replaced it first.
    pub(crate) fn expire_stale(&self, st: &mut State) {
        let window = crate::binds::lazy_unbind_window();
        let now = std::time::Instant::now();
        while let Some(&(t, s)) = st.stale_age.front() {
            if now.duration_since(t) < window { break; }
            st.stale_age.pop_front();
            // Gone (replaced, unbound) or made again since (then a younger queue entry stands for it).
            if st.stale.get(&s).is_some_and(|v| v.made == t) {
                self.retire_stale(st, s);
            }
        }
    }

    /// Returns retired [`DeadPiece`](binds::DeadPiece) slices to their chunks once all three
    /// timelines have completed (`#194`, `O5`), freeing emptied chunks under `O7`.
    #[allow(dead_code)]
    pub(crate) fn reap_pieces(&self, st: &mut State) {
        let ready = self.take_reaped_pieces();
        self.free_ready_pieces(st, ready);
    }

    // INVARIANT (#194): `ready` must come from `take_reaped_pieces()` (called outside
    // `Memory::state`) so expired slice retirement returns bytes to `Chunk::free` and frees
    // emptied BOs under `O7`.
    pub(crate) fn free_ready_pieces(&self, st: &mut State, ready: Vec<(u32, u64, u64)>) {
        for (id, off, len) in ready {
            if st.chunks.contains_key(&id) {
                unsafe { self.free_piece(st, id, off, len) };
            }
        }
    }

    unsafe fn free_piece(&self, st: &mut State, id: u32, off: u64, len: u64) {
        self.unbind_stale(st, id, off, off + len);
        let c = st.chunks.get_mut(&id).unwrap();
        c.free.free(off, len);
        let empty = c.free.free_bytes() == c.size;
        let dedicated = c.dedicated;
        let kind = c.kind;
        if empty {
            let others = st.by_kind[kind.index()].iter().filter(|&&x| x != id).count();
            if dedicated || others > 0 { self.destroy_chunk(st, id); }
        }
    }

    /// Window (sparse buffer) covering a title address, created on first use.
    pub(crate) fn window(&self, st: &mut State, idx: u64) -> Result<Window> {
        if let Some(w) = st.windows.get(&idx) { return Ok(*w); }
        use vk::BufferUsageFlags as U;
        let mut usage = U::TRANSFER_SRC | U::TRANSFER_DST | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER
            | U::UNIFORM_BUFFER | U::VERTEX_BUFFER | U::INDEX_BUFFER | U::INDIRECT_BUFFER;
        if self.ray_query {
            usage |= U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        // INVARIANT (#264): Sparse window buffers carry no DCC and are shared `CONCURRENT` across
        // the graphics and async compute families so title compute lists can access mapped BDA
        // ranges without queue-family ownership transfers.
        let (fams, fam_len) = self.buffer_sharing_families();
        let base_flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
        let mut bci = vk::BufferCreateInfo::default()
            .size(WIN_SIZE)
            .flags(base_flags)
            .usage(usage);
        if fam_len > 1 {
            bci = bci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&fams[..fam_len]);
        }
        // INVARIANT (#490): Only request high-canonical `BIAS_REQUEST` opaque capture addresses when
        // the OS and device VA space support them (Linux/RADV). On Windows WDDM, narrow
        // `sparseAddressSpaceSize` devices, or if `create_buffer` returns
        // `ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, fall back to a driver-assigned sparse VA without
        // `DEVICE_ADDRESS_CAPTURE_REPLAY` so commits and sparse windows succeed cleanly.
        let want = if self.pinned_va.load(Relaxed) {
            window_opaque_capture_address(idx, self.sparse_address_space_size, self.capture_replay, cfg!(windows))
        } else {
            None
        };
        let (buffer, pinned) = if let Some(want) = want {
            let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(want);
            let bci_pinned = bci
                .flags(base_flags | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY)
                .push_next(&mut cap);
            match unsafe { self.device.create_buffer(&bci_pinned, None) } {
                Ok(b) => (b, true),
                Err(vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS) => {
                    self.pinned_va.store(false, Relaxed);
                    self.log(&format!(
                        "umem: sparse window {idx} rejected opaque capture address {want:#x}; falling back to driver-assigned VA"
                    ));
                    (unsafe { self.device.create_buffer(&bci, None)? }, false)
                }
                Err(e) => return Err(e.into()),
            }
        } else {
            (unsafe { self.device.create_buffer(&bci, None)? }, false)
        };
        let da = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        let bias = da.wrapping_sub(idx << WIN_SHIFT);
        if pinned {
            // RADV adds a constant (its PRT bit) to sparse addresses; it must be the same for all windows.
            let old = self.device_bias.swap(bias, Relaxed);
            if old != 0 && old != bias {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(Error::Setup("sparse windows got inconsistent device biases".into()));
            }
        } else if idx == 0 {
            // Title window (window 0): every title address `< 1 << TITLE_ADDRESS_BITS` sits at `da + addr`.
            self.device_bias.store(da, Relaxed);
        } else {
            // Driver-assigned non-title window: preserve window 0's bias if already set, and never
            // reject independent driver-chosen VAs across separate windows.
            let _ = self.device_bias.compare_exchange(0, bias, Relaxed, Relaxed);
        }
        let w = Window { buffer, da };
        st.windows.insert(idx, w);
        Ok(w)
    }

    /// Enter a mapping into the lookup (and queue its bind).
    // reason: internal bookkeeping call mirroring the mapping record fields one-to-one.
    #[allow(clippy::too_many_arguments)]
    fn insert_mapping(&self, st: &mut State, start: usize, len: u64, block: u64, chunk: u32, chunk_off: u64, bind: bool, cpu: bool, overwrite: bool) -> Result<()> {
        self.insert_mapping_with(st, start, len, block, chunk, chunk_off, bind, cpu, true, overwrite, true)
    }

    // reason: internal bookkeeping call mirroring the mapping record fields one-to-one.
    #[allow(clippy::too_many_arguments)]
    ///
    /// `gpu == false` (#236, #260): the range is not bound in a sparse window (CPU-only view space or host range);
    /// its records name the chunk's own buffer, so a GPU address handed out for it still reaches these bytes.
    fn insert_mapping_with(&self, st: &mut State, start: usize, len: u64, block: u64, chunk: u32, chunk_off: u64, bind: bool, cpu: bool, gpu: bool, overwrite: bool, update_runs: bool) -> Result<()> {
        let _t = crate::span!("book insert_mapping");
        let mut recs = Vec::new();
        // The run goes on into the mapping that follows if it is the chunk's next bytes (a run is always committed
        // memory in one chunk: `memory_of`; `locate_span` looks further only for a view longer than it).
        // INVARIANT (#236): a run never joins a window-bound mapping and an unbound one: their records name
        // different buffers (window vs the chunk's own).
        let run = len + st.maps.get(&(start + len as usize)).filter(|n| n.chunk == chunk && n.chunk_off == chunk_off + len && n.gpu == gpu).map_or(0, |n| n.run);
        for (s, piece, run) in window_pieces(start as u64, len, run) {
            let idx = s >> WIN_SHIFT;
            let off = chunk_off + (s - start as u64);
            let (buffer, buffer_offset, device_base) = if gpu {
                let w = self.window(st, idx)?;
                (w.buffer, s - (idx << WIN_SHIFT), w.da)
            } else {
                let c = &st.chunks[&chunk];
                (c.buffer, off, c.device_address)
            };
            let c = &st.chunks[&chunk];
            let _l = crate::span!("book lookup insert");
            let rec = self.lookup.insert(RecordData { start: s, len: piece, buffer: vk::Handle::as_raw(buffer),
                buffer_offset, device_base, run, backing: c.device_address + off,
                memory: vk::Handle::as_raw(c.memory), memory_off: off, memory_size: c.size, kind: c.kind.index() as u64, mem_type: c.mem_type }).map_err(Error::Invalid)?;
            recs.push((rec, s, piece));
        }
        crate::timeline::mapped(start as u64, len);
        if bind && gpu {
            let c = &st.chunks[&chunk];
            let mem = c.memory;
            let _q = crate::span!("book queue_bind");
            self.queue_bind(st, start, len, mem, chunk_off, overwrite)?;
        } else if bind && st.in_host(start, len) {
            st.stats.host_maps += 1;
        } else if bind {
            st.stats.cpu_only_maps += 1;
        }
        st.maps.insert(start, Mapping { len, block, recs, chunk, chunk_off, run, cpu, prot: Prot::ReadWrite, gpu });
        st.stats.maps_entered += 1;
        self.map_gen.fetch_add(1, std::sync::atomic::Ordering::Release);
        if update_runs {
            self.set_runs_before(st, start);
        }
        st.blocks.get_mut(&block).unwrap().mappings.insert(start);
        // #236: a CPU-only view is no window bind, so the shader reach does not apply to it.
        if gpu {
            self.check_reach(st, start, len);
        }
        Ok(())
    }

    /// Remove every mapping part inside [s, e) from the bookkeeping. Returns
    /// the removed pieces, each with whether it is mapped for the CPU (those are replaced by
    /// reservations in the kernel; a GPU-only piece has nothing mapped to replace).
    fn carve(&self, st: &mut State, s: usize, e: usize, unbind: bool) -> Result<Vec<(usize, u64, bool)>> {
        self.carve_with(st, s, e, unbind, true).map(|(removed, _)| removed)
    }

    /// Like [`Self::carve`], optionally deferring `set_runs_before` updates (`update_runs = false`)
    /// and returning any left-leftover start `ms < s` whose predecessor runs also need updating.
    fn carve_with(&self, st: &mut State, s: usize, e: usize, unbind: bool, update_runs: bool) -> Result<(BindRuns, Option<usize>)> {
        let _t = crate::span!("book carve");
        let hits: Vec<usize> = st.maps.range(..e).rev()
            .take_while(|(&ms, m)| ms + m.len as usize > s).map(|(&ms, _)| ms).collect();
        let mut removed = Vec::new();
        let mut left_ms = None;
        for ms in hits {
            let m = st.maps.remove(&ms).unwrap();
            { let _l = crate::span!("book lookup remove"); for &(r, rs, rl) in &m.recs { self.lookup.remove(r, rs, rl); } }
            st.blocks.get_mut(&m.block).unwrap().mappings.remove(&ms);
            let me = ms + m.len as usize;
            removed.push((ms.max(s), (me.min(e) - ms.max(s)) as u64, m.cpu));
            crate::timeline::unmapped(ms.max(s) as u64, (me.min(e) - ms.max(s)) as u64);
            // A mapping never bound in the window (`gpu == false`, #236) has nothing to unbind.
            if unbind && m.gpu {
                let (from, to) = (ms.max(s), me.min(e));
                if st.lazy_now {
                    // Left bound on the GPU (`UMEM_LAZY_UNBIND`): unbound when its window ends, before its
                    // chunk range is freed, or replaced by a bind. The CPU view is still mapped here (the
                    // caller unmaps it after the carve): a sampled range's bytes are hashed now.
                    st.stale_count += 1;
                    // (A GPU-only piece has no CPU view to hash: never sampled.)
                    let sample = (m.cpu && st.stale_count.is_multiple_of(STALE_SAMPLE)).then(|| unsafe { content_hash(from as *const u8, to - from) });
                    let made = std::time::Instant::now();
                    st.stale.insert(from, Stale { end: to, chunk: m.chunk, chunk_off: m.chunk_off + (from - ms) as u64, made, sample });
                    st.stale_age.push_back((made, from));
                    st.stats.unbinds_left += 1;
                } else {
                    let _q = crate::span!("book queue_bind");
                    self.queue_bind(st, from, (to - from) as u64, vk::DeviceMemory::null(), 0, false)?;
                }
            }
            if ms < s {
                left_ms = Some(ms);
                self.insert_mapping_with(st, ms, (s - ms) as u64, m.block, m.chunk, m.chunk_off, false, m.cpu, m.gpu, false, update_runs)?;
                if m.prot != Prot::ReadWrite {
                    st.maps.get_mut(&ms).unwrap().prot = m.prot;
                }
            }
            if me > e {
                self.insert_mapping_with(st, e, (me - e) as u64, m.block, m.chunk, m.chunk_off + (e - ms) as u64, false, m.cpu, m.gpu, false, update_runs)?;
                if m.prot != Prot::ReadWrite {
                    st.maps.get_mut(&e).unwrap().prot = m.prot;
                }
            }
        }
        if !removed.is_empty() {
            self.map_gen.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        if update_runs {
            // The mappings before `s` ran into what is gone.
            self.set_runs_before(st, s);
        }
        Ok((removed, left_ms))
    }

    const MAX_RUN_BACKWALK: usize = 16;

    /// Brings the `run` of the mappings that end at `at` (and of those that run into them) up to
    /// date after the mappings from `at` on changed. Walks back while the runs change. Passing
    /// `max_steps = Some(k)` bounds extending walks to `k` mappings (`O(1)` per unbatched rising
    /// view; `locate_span` hops seamlessly via `committed_from` beyond `run`), while shrinks
    /// (`run < m.run`) are never truncated.
    fn set_runs_before(&self, st: &mut State, at: usize) {
        self.set_runs_before_capped(st, at, Some(Self::MAX_RUN_BACKWALK));
    }

    fn set_runs_before_capped(&self, st: &mut State, at: usize, max_steps: Option<usize>) {
        let _t = crate::span!("book set_runs_before");
        let mut next = st.maps.get(&at).map(|m| (m.chunk, m.chunk_off, m.run, m.gpu));
        let mut at = at;
        let mut steps = 0usize;
        loop {
            let Some((&ms, m)) = st.maps.range_mut(..at).next_back() else { return };
            if ms + m.len as usize != at {
                return;
            }
            let run = m.len + match next { Some((c, off, r, g)) if c == m.chunk && off == m.chunk_off + m.len && g == m.gpu => r, _ => 0 };
            if run == m.run {
                return;
            }
            if run > m.run && max_steps.is_some_and(|cap| steps >= cap) {
                return;
            }
            m.run = run;
            for &(r, rs, _) in &m.recs {
                self.lookup.set_run(r, record_run(run, ms as u64, rs));
            }
            next = Some((m.chunk, m.chunk_off, run, m.gpu));
            st.stats.run_updates += 1;
            steps += 1;
            at = ms;
        }
    }

    fn check_range(addr: usize, len: u64) -> Result<()> {
        if !(addr as u64).is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) || len == 0 { return Err(Error::Invalid("address and length must be 4 KiB aligned, length > 0")); }
        if addr as u64 + len > ADDR_LIMIT { return Err(Error::Invalid("address above 2^48")); }
        Ok(())
    }

    /// A mapping at or past the title window's end (`TITLE_ADDRESS_BITS`) that is not the caller's own
    /// range (`host_range`): shaders reach nothing there (an address past the window gets their null
    /// view). Rule 32: loud. (The bind itself goes to another window, so buffer views and copies of it
    /// still work.)
    fn check_reach(&self, st: &State, start: usize, len: u64) {
        if start as u64 + len > 1 << TITLE_ADDRESS_BITS && !st.in_host(start, len) {
            crate::loud::fail("mapping past the end of the title window (shaders read 0 there)", || format!("umem: {start:#x}+{len:#x}, the window ends at {:#x}", 1u64 << TITLE_ADDRESS_BITS));
        }
    }

    /// The title window: the sparse buffer that holds every title address below `1 <<
    /// TITLE_ADDRESS_BITS` from byte 0 on, and its device address (`bias + 0`). Made at the first call
    /// (None when it cannot be made). The window never moves, so views
    /// of it are written once (vkback's views over title memory).
    pub fn title_window(&self) -> Option<(vk::Buffer, u64)> {
        let mut st = self.lock_state();
        match self.window(&mut st, 0) {
            Ok(w) => Some((w.buffer, w.da)),
            Err(e) => {
                self.log(&format!("umem: ERROR the title window was not made: {e}"));
                None
            }
        }
    }
}

#[cfg(test)]
mod slow_read_tests {
    #[test]
    fn warns_once_per_caller_per_five_seconds() {
        assert!(super::slow_read("test caller a", 3 << 20).is_some_and(|l| l.contains("3.0 MB by test caller a")));
        assert!(super::slow_read("test caller a", 1 << 20).is_none());
        assert!(super::slow_read("test caller b", 1 << 20).is_some());
    }
}

/// Returns the `VkBufferOpaqueCaptureAddressCreateInfo::opaqueCaptureAddress` to request for
/// sparse window `idx`, or `None` when the window must use a driver-assigned GPU VA (`#490`).
///
/// INVARIANT (#490): `BIAS_REQUEST` (`0xffff_a000_0000_0000`) is a 48-bit high-canonical address
/// intended for Linux/RADV. Windows WDDM drivers and GPUs with a narrow `sparseAddressSpaceSize`
/// (e.g., 40-bit `0x100_0000_0000` / 1 TiB on NVIDIA L4) reject unreserved high-canonical capture
/// addresses with `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`, so this helper returns `None` on
/// Windows, without `capture_replay`, on narrow VA ranges (`WIN_SIZE <= sparse < 2^47`), or on
/// address overflow, while leaving Linux/RADV (48-bit VA or legacy 32-bit `0xffff_ffff` limit)
/// untouched.
pub(crate) fn window_opaque_capture_address(
    idx: u64,
    sparse_address_space_size: u64,
    capture_replay: bool,
    is_windows: bool,
) -> Option<u64> {
    if is_windows || !capture_replay {
        return None;
    }
    // A reported sparse VA space between `WIN_SIZE` (128 GiB) and `2^47` (128 TiB) cannot hold
    // 48-bit high-canonical `BIAS_REQUEST` addresses (e.g., 40-bit 1 TiB on NVIDIA). Legacy
    // drivers reporting a 32-bit placeholder (`< WIN_SIZE`) still attempt pinned replay on Unix
    // and rely on the runtime `ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS` fallback if rejected.
    if (WIN_SIZE..(1u64 << 47)).contains(&sparse_address_space_size) {
        return None;
    }
    let off = idx.checked_shl(WIN_SHIFT)?;
    BIAS_REQUEST.checked_add(off)
}

#[cfg(test)]
mod window_va_tests {
    use super::{window_opaque_capture_address, BIAS_REQUEST, WIN_SHIFT, WIN_SIZE};

    #[test]
    fn unix_radv_uses_pinned_bias_request_490() {
        // 48-bit and 47-bit canonical VA spaces (RADV) keep exact BIAS_REQUEST placement.
        for limit in [1u64 << 48, (1u64 << 48) - 1, 1u64 << 47, u32::MAX as u64] {
            assert_eq!(window_opaque_capture_address(0, limit, true, false), Some(BIAS_REQUEST));
            assert_eq!(
                window_opaque_capture_address(0x100, limit, true, false),
                Some(BIAS_REQUEST + (0x100u64 << WIN_SHIFT))
            );
        }
    }

    #[test]
    fn windows_and_narrow_sparse_va_use_driver_assigned_va_490() {
        // Windows WDDM always omits high-canonical opaqueCaptureAddress even with 48-bit limits.
        assert_eq!(window_opaque_capture_address(0, 1u64 << 48, true, true), None);
        assert_eq!(window_opaque_capture_address(0x100, 1u64 << 48, true, true), None);
        // 40-bit 1 TiB sparseAddressSpaceSize (NVIDIA L4) omits high-canonical capture address on any OS.
        let l4_limit = 0x100_0000_0000u64;
        assert!(l4_limit >= WIN_SIZE);
        assert_eq!(window_opaque_capture_address(0, l4_limit, true, false), None);
        assert_eq!(window_opaque_capture_address(0, l4_limit, true, true), None);
        // Without capture_replay feature, pinned address is never requested.
        assert_eq!(window_opaque_capture_address(0, 1u64 << 48, false, false), None);
        // Overflow past u64::MAX is rejected instead of wrapping to low VA.
        assert_eq!(window_opaque_capture_address(0x300, 1u64 << 48, true, false), None);
    }
}

#[cfg(test)]
mod host_range_tests {
    #[test]
    fn host_ranges_merge_and_cover_only_what_was_declared() {
        let mut st = super::State::new();
        let w = 1usize << 41;
        st.add_host(w + 0x20000, 0x10000);
        st.add_host(w, 0x10000);
        assert!(st.in_host(w, 0x10000) && st.in_host(w + 0x20000, 0x10000));
        assert!(!st.in_host(w, 0x30000), "the gap at +0x10000 was never declared");
        st.add_host(w + 0x10000, 0x10000);
        assert_eq!(st.host.len(), 1, "touching ranges merge");
        assert!(st.in_host(w, 0x30000));
        assert!(!st.in_host(w, 0x30001) && !st.in_host(w - 0x1000, 0x2000));
    }
}

#[cfg(test)]
mod win_vk_layer_tests {
    use super::{apply_disable_broken_windows_vk_layers_in, DISABLE_AMD_SWITCHABLE_LAYER_ENV};
    use std::ffi::OsString;

    #[test]
    fn sets_disable_amd_switchable_layer_when_unset_508() {
        let mut applied: Option<(String, String)> = None;
        apply_disable_broken_windows_vk_layers_in(
            |_| None,
            |k, v| applied = Some((k.to_owned(), v.to_owned())),
        );
        assert_eq!(
            applied,
            Some((DISABLE_AMD_SWITCHABLE_LAYER_ENV.to_owned(), "1".to_owned()))
        );
    }

    #[test]
    fn preserves_explicit_user_override_for_amd_switchable_layer_508() {
        for user_val in ["0", "1", "custom"] {
            let mut applied: Option<(String, String)> = None;
            apply_disable_broken_windows_vk_layers_in(
                |k| {
                    assert_eq!(k, DISABLE_AMD_SWITCHABLE_LAYER_ENV);
                    Some(OsString::from(user_val))
                },
                |k, v| applied = Some((k.to_owned(), v.to_owned())),
            );
            assert!(
                applied.is_none(),
                "explicit user value `{user_val}` must not be overwritten"
            );
        }
    }
}

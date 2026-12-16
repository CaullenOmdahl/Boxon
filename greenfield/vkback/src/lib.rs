//! `VulkanBackend`: drives the frame replayer's `Backend` on Vulkan (RADV),
//! with shaders from boxon-vkshader -> dxil-spirv (greenfield/shaders).
//!
//! Descriptors: three persistent update-after-bind sets (0: one bindless
//! array per descriptor type, indexed by the title's descriptor slot number;
//! 1: samplers; 2: static samplers). Images stay in GENERAL layout; every
//! dispatch/draw is followed by a global barrier (correct, not fast).
/// `std::env::var(name)`, read once per call site: the per-op paths test debug variables, and a
/// read of the environment takes its lock and scans it (Wine's is long).
#[macro_export]
macro_rules! envc {
    ($name:literal) => {{
        static V: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
        V.get_or_init(|| std::env::var($name).ok().map(|v| &*Box::leak(v.into_boxed_str()))).ok_or(std::env::VarError::NotPresent)
    }};
}

pub mod collect;
pub mod demote;
pub mod tape;
mod cbpool;
mod desccheck;
pub mod dev;
pub mod hdr;
pub mod rtas;
pub mod tmem;
pub mod fmt;
pub mod shader;
pub mod viewdesc;
pub mod live;
pub mod switches;
mod remade;
mod selfread;
pub mod present;
pub mod hotkey;
pub mod config_overlay;
pub mod governor;
pub mod texwatch;
pub mod srvshadow;
pub mod backoff;
pub mod pipejob;
pub mod gpl;
pub mod layout;
pub mod pipestate;
mod readback;
mod census;
mod uav;
mod texback;
pub mod arena;
pub mod fx;
pub mod warm;
pub mod lat;
pub mod frec;
pub mod slotcache;
pub mod tick;
mod exact;
mod texcheck;
mod flatviews;
mod clear;
mod uavclear;
mod draw;
mod msdebug;
mod opwatch;
mod placed;
mod bufview;
mod descjob;
mod slotwrite;
mod skiplist;
mod pixprobe;
mod imgview;
mod slotplan;
mod viewcache;
mod residency;
pub mod streambudget;
mod srclife;
mod tiering;
mod fill;
mod refresh;
mod fillgpu;
mod submit;
mod submitgap;
mod twin;
mod copysub;
pub(crate) mod viewport;
mod dump;
mod rtcheck;
mod watch;
pub(crate) mod spv_pass;
mod clampbatch;
mod clampreport;
pub(crate) mod dgc;
use twin::{DepthTwin, PLANE_DEPTH, PLANE_STENCIL, PLANES};
pub(crate) mod listrec;
mod sync;
pub mod maporder;
pub(crate) mod gpuprof;
mod queuecensus;
pub mod notes;
pub mod landing;
mod pipewait;
mod imgmake;
pub(crate) mod optlayout;
mod optdemote;
mod vrsatt;
mod pins;
mod imgpool;
mod xlate;
pub mod shaderstore;
pub mod footprint;
pub mod shaderdb;
pub mod state;
mod backend_diag;
mod backend_init;
mod backend_ops;

pub(crate) use ash::vk;
pub(crate) use dev::{Buf, Dev};
pub(crate) use submit::Submitter;
pub(crate) use frame::backend::*;
pub(crate) use frame::d3d::{ResourceDesc, TexLoc};
pub(crate) use frame::hostbin::{self, HostIndex};
pub(crate) use frame::indirect::IndirectKind;
pub(crate) use frame::objects::{Kind, Object, PipelineInfo};
pub(crate) use frame::views::Resolved;
pub(crate) use shader::{Tools, Translated};
pub(crate) use fx::{FxNew, HashMap, HashSet};
pub(crate) use std::collections::BTreeMap;
pub(crate) use std::path::PathBuf;

/// Gives the texture description and contents of a key (the dry-run replayer behind it).
pub type TexProvider = Box<dyn FnMut(&frame::texture::TexKey) -> Option<(frame::texture::TextureInfo, Option<Vec<u8>>)>>;

pub struct Config {
    pub tools: Tools,
    pub capture: PathBuf,
    /// (stage, hash hex) per `ShaderIdx` of the object table.
    pub shaders: Vec<(String, String)>,
    /// Resources whose host.bin content must NOT be uploaded (reference outputs).
    pub skip_upload: HashSet<u64>,
    /// Entries per bindless array in set 0.
    pub heap_slots: u32,
    /// Title address of each memory heap object (for placed resources).
    pub heap_addrs: HashMap<u64, u64>,
}

/// One texture's GPU fill: detile dispatches (their pass, push constants, run count), then the image copy.
struct FillWork {
    dispatches: Vec<(vk::Pipeline, [u8; 32], u32)>,
    /// The byte runs (not on 4 bytes): buffer copies from the umem buffer behind them into `lin`.
    byte_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    lin: vk::Buffer,
    image: vk::Image,
    regions: Vec<vk::BufferImageCopy>,
    /// The title memory read, as backing ranges (address, length), for the write matching (`texwatch`).
    pieces: std::sync::Arc<[(u64, u64)]>,
    /// Where the texture's linear contents begin in `lin` (`texcheck`).
    lin_off: u64,
    /// Bytes the fill writes (the setup job's size).
    bytes: u64,
    /// Read from the mapped part of the texture's memory, zeros for the rest.
    partial: bool,
    /// True for sampled textures (`desc.flags & 7 == 0`) created with async queue sharing.
    sampled: bool,
    /// True when the destination image uses canonical optimal layouts (`#313`).
    opt_layout: bool,
}

/// `tex_keys` hash of a texture the GPU fills from title memory (refreshed without a CPU read).
const GPU_FILLED: u64 = u64::MAX;
/// `tex_keys` hash of a texture the GPU is to fill from title memory whose first fill was refused
/// for now (`fill::Prepared::NotNow`: part of its memory is not umem's yet). It is watched and
/// its fill tried again (`refresh_dirty`); until one works it counts as not filled
/// (`tex_filled`): cleared, not evictable. Before 2026-11-28 such a texture had no key and no
/// watch, and stayed without contents for good (audit A1; 93 in run n3).
pub(crate) const GPU_UNFILLED: u64 = u64::MAX - 1;

/// Raw twins sit this many slots above the title's slot (`emit::set_vkback_host`; checked
/// against `emit::VKBACK_RAW_VIEWS` by `t255_tests`).
pub const RAW_TWIN: u32 = 1 << 21;

/// Slots per resource-descriptor binding (set 0, bindings 0-6) for `heap_slots`: the layout, the null
/// fill and the slot-range check (desccheck.rs) all read it.
///
/// INVARIANT (#143, #162): Bindings 2..=5 reserve `[RAW_TWIN, 2 * RAW_TWIN)` for immutable
/// companion descriptors (R16*_UINT texel views on 2..=3, raw storage views on 4..=5). Never shrink
/// bindings 2..=3 below `1 << 22` or re-introduce draw-time dbuf0 mutation.
pub(crate) fn desc_counts(heap_slots: u32) -> [u32; 7] {
    let m = heap_slots.max(RAW_TWIN);
    [m, m, 1 << 22, 1 << 22, 1 << 22, 1 << 22, 1 << 22]
}
pub(crate) const SCRATCH_SLOTS: u64 = 1 << 16;
/// Rect-list scratch: slots of four vertices of up to 64 words each.
pub(crate) const RECT_SLOTS: u64 = 4096;
pub(crate) const RECT_SLOT: u64 = 1024;
pub(crate) const TS_CAP: u32 = 16384;
pub(crate) const MK_CAP: u32 = 1 << 16;
/// Timestamp queries of the latency trace (a ring; two per merged submission).
const LAT_QUERIES: u32 = 4096;
const STAGE_SIZE: u64 = 192 << 20;
/// The op class of ExecuteIndirect (its clamp; the draw or dispatch registers as its own class).
pub(crate) const INDIRECT_CLASS: &str = "op: indirect (clamp + draw/dispatch)";

#[derive(Clone, Copy)]
pub(crate) struct Img {
    pub(crate) image: vk::Image,
    pub(crate) mem: vk::DeviceMemory,
    pub(crate) desc: ResourceDesc,
    pub(crate) fmt: vk::Format,
    pub(crate) bpp: u32,
    pub(crate) layers: u32,
    pub(crate) mips: u32,
    pub(crate) depth: bool,
    /// The title's level that is the image's level 0: placed textures read from a level other than 0
    /// get images of those levels only (`TextureInfo::base_level`, `held_from`), as boxon-gpu-vk's host
    /// copies (resource.rs `base_level`, `Made::base`). 0 for every other image.
    pub(crate) base: u32,
    /// True when created with `VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT` for direct host copies
    /// (`#224`); always false for GPU-written targets, depth images, and `umem`-filled textures.
    pub(crate) host_transfer: bool,
    /// True under `VKB_OPT_LAYOUT=1|2|3` for eligible color render targets whose canonical resting
    /// layout is `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` (`#313`, obligation O79). Mode 2 images
    /// may carry `ALLOW_UNORDERED_ACCESS`; their first real UAV bind/clear flips this to `false`
    /// one-way and transitions them to `VK_IMAGE_LAYOUT_GENERAL` (`optdemote.rs`). Mode 3 keeps it
    /// `true` for life and moves the image per D3D12 barrier instead (`optlayout::uav_transition`).
    pub(crate) opt_layout: bool,
}

impl Img {
    /// The image's level that holds the title's level `mip`, if it has one.
    fn level(&self, mip: u32) -> Option<u32> {
        mip.checked_sub(self.base).filter(|&l| l < self.mips)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ViewKey {
    pub(crate) image: vk::Image,
    pub(crate) ty: vk::ImageViewType,
    pub(crate) fmt: vk::Format,
    pub(crate) mip: u32,
    pub(crate) mips: u32,
    pub(crate) layer: u32,
    pub(crate) layers: u32,
    /// The SRV's ResourceMinLODClamp as f32 bits (0: none), when it lies inside the view's levels.
    pub(crate) min_lod: u32,
    /// Components and aspect (`viewdesc::components`; 0: identity, default aspect).
    pub(crate) comps: u32,
}

pub(crate) struct Pipe {
    pub(crate) pipeline: vk::Pipeline,
    /// Vertex buffer slots its input layout reads (strides are dynamic).
    pub(crate) vb_slots: std::sync::Arc<[u32]>,
    /// 32-bit float words of a slot-0 vertex (rect lists' fourth corner).
    pub(crate) vb_floats: u32,
    /// Made for rectangle lists with the geometry stage that completes them (`rect_stage`).
    pub(crate) rect_gs: bool,
    /// Whether any stage declares a root UAV (`'u'`), for `pro_root_uavs` tracking.
    pub(crate) has_root_uav: bool,
    /// Shared (cloned per draw), without SPIR-V (only the interface is read after building).
    pub(crate) trs: std::sync::Arc<Vec<Translated>>,
    /// Borrowed from `pipes.layouts` (destroyed in `Drop` after all pipelines).
    pub(crate) layout: vk::PipelineLayout,
}

/// A pipeline the workers are making: what goes with it once it is there.
struct PartPipe {
    vb_slots: Vec<u32>,
    vb_floats: u32,
    rect_gs: bool,
    trs: Vec<Translated>,
    layout: vk::PipelineLayout,
}

/// A write the GPU must see in command order (descriptor memory, stride table).
struct PendingWrite {
    buf: vk::Buffer,
    off: u64,
    data: [u8; DESC_MAX],
    len: u8,
}

pub(crate) struct Heap {
    pub(crate) kind: u32,
    pub(crate) start: u64,
    pub(crate) count: u32,
    pub(crate) base: u32,
}

pub(crate) enum DrawCall {
    Draw { vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32 },
    Indexed { index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32 },
    Mesh { x: u32, y: u32, z: u32 },
    Indirect { kind: IndirectKind, buffer: vk::Buffer, offset: u64 },
}

/// An indirect mesh draw from a title-memory record (`#170`): `vkCmdDrawMeshTasksIndirectEXT`
/// reads the group count from the resolved GPU range, so the record is never copied to the CPU.
pub(crate) fn mesh_x_indirect(loc: umem::GpuLocation) -> DrawCall {
    DrawCall::Indirect {
        kind: IndirectKind::DispatchMesh,
        buffer: loc.buffer,
        offset: loc.offset,
    }
}

/// What one list did (per-pass status for the driver's log).
#[derive(Clone, Debug, Default)]
pub struct ListStatus {
    pub list: u64,
    pub dispatches: u64,
    pub draws: u64,
    pub indirects: u64,
    /// New issue counts during the list, by category.
    pub issues: BTreeMap<String, u64>,
}

pub struct VulkanBackend {
    /// Per-list recording state (`listrec.rs`), reset at every `begin_list`.
    rec: listrec::ListRec,
    pub status: Vec<ListStatus>,
    list_start: (u64, u64, u64, BTreeMap<String, u64>),
    pub d: Dev,
    pub cfg: Config,
    host: HostIndex,
    host_path: PathBuf,
    timeline: vk::Semaphore,
    /// Dedicated timeline semaphore for title `kind == 2` async-compute submissions (`#264`).
    compute_timeline: vk::Semaphore,
    pub tm: Option<tmem::TitleMemory>,
    /// Bindless descriptor buffers, heaps, slot bitsets, `ViewBlobCache`, twins, and `exact` copies (`#188`).
    pub desc: state::DescriptorState,
    /// Image/buffer maps, `Arena`, `ImgPool`, placed/target aliasing, LRU eviction, and detile rings (`#188`).
    pub res: state::ResidencyState,
    /// Default-on stable-SRV ReBAR VRAM shadow cache (#312); `None` when `VKB_SRV_SHADOW=0` or without live `TitleMemory`.
    pub(crate) srvshadow: Option<std::sync::Arc<srvshadow::SrvShadowCache>>,
    /// Timeline serials, command/setup queues, `Submitter`, and precise-epoch barrier tracking (`#188`).
    pub sync: state::SyncState,
    /// Pipeline tables, `pipejob::Workers`, `GplCache`, warm-up, indirect scratch/clamp, and helper passes (`#188`).
    pub pipes: state::PipelineState,
    /// Every `vkCmd*` of the backend's own command buffers: straight to Vulkan or taped (`tape.rs`).
    pub(crate) vk: tape::Tape,
    pub(crate) present_no: u64,
    pub touched: Vec<u64>,
    pub issues: notes::Issues,
    pub dispatches: u64,
    pub indirects: u64,
    pub lost: bool,
    pub submits: u64,
    pub(crate) watch: Option<u64>,
    pub(crate) snap: Option<(u64, Vec<u8>)>,
    written: fx::FxSet<u32>,
    texback: texback::TexBack,
    pub slot_writes: (u64, u64),
    pub(crate) msdebug: Option<Buf>,
    mem_watch: HashMap<u64, Vec<u32>>,
    qpool: vk::QueryPool,
    pub(crate) qstats: bool,
    watch_saved: u32,
    pub(crate) probe: Option<pixprobe::Probe>,
    cur_seq: u64,
    pub draws: u64,
    pub gpu_clock: u64,
    pub stamps: Vec<(u64, u8, u32, u64)>,
    pub live: bool,
    pub sstore: shaderstore::Store,
    pub prof: std::cell::RefCell<crate::lat::Snap>,
    pub(crate) hot_counts: crate::lat::HotCounts,
    prof_open: std::cell::RefCell<Vec<(u64, u64)>>,
    ts_pool: vk::QueryPool,
    pub(crate) ts_n: u32,
    mk_pool: vk::QueryPool,
    pub(crate) marks: Vec<(u32, &'static str, u64)>,
    lat_pool: vk::QueryPool,
    lat_next: std::cell::Cell<u32>,
    lat_pending: std::cell::RefCell<Vec<(u64, u32, [vk::CommandBuffer; 2])>>,
    pub(crate) queue_idle: submitgap::QueueIdle,
    pub(crate) marks_on: bool,
    mark_tags: Vec<(u64, u32, u32)>,
    prof_tags: gpuprof::ProfTags,
    prof_indirect: Vec<(u64, u64, u32)>,
    /// Optional guest debug names from `ID3D12Object::SetName` (`#484`); empty when unnamed.
    /// Debug-only: feeds `VK_EXT_debug_utils` object labels and `gpuprof` descriptions only.
    pub(crate) object_names: HashMap<u64, Box<str>>,
    pub(crate) rtas: rtas::RtasPool,
    accel_fn: Option<ash::khr::acceleration_structure::Device>,
    /// Opt-in `VK_EXT_device_generated_commands` state (`VKB_DGC=1`, `#468`).
    pub(crate) dgc: Option<dgc::DgcState>,
}

/// Counters of the precise sync mode.
#[derive(Default, Debug, Clone)]
pub struct SyncStats {
    pub epochs: u64,
    pub conflict_epochs: u64,
    pub barriers: u64,
    pub title_barriers: u64,
    pub title_barriers_skipped: u64,
    pub war_barriers: u64,
    pub title_syncs: u64,
    pub attachment_barriers: u64,
    pub copy_barriers: u64,
    pub merged_draws: u64,
    pub skipped_prologues: u64,
    pub narrow_barriers: u64,
    pub ops: u64,
    /// ExecuteIndirect argument clamps, and the prologue command buffers that hold them (direct mode).
    pub clamps: u64,
    pub clamp_prologues: u64,
    /// Clamp dispatches recorded (`clampbatch.rs`: one a window with a table, O42).
    pub clamp_dispatches: u64,
    /// `VKB_CLAMP_VERIFY=1`: in-line checks of indirect dispatches' records (sync.rs `verify_clamp`).
    pub clamp_verifies: u64,
    pub(crate) pending: sync::SyncScopes,
}


pub(crate) use viewcache::{Blob, DESC_MAX};

pub(crate) fn hash_bytes(b: &[u8]) -> u64 {
    // FNV-1a over 8-byte words: cheap, enough to see a texture change.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let (words, rest) = b.as_chunks::<8>();
    for w in words {
        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(0x100_0000_01b3);
    }
    for &x in rest {
        h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
    }
    h ^ b.len() as u64
}

fn aspect_of(f: vk::Format, all: bool) -> vk::ImageAspectFlags {
    if fmt::is_depth(f) {
        if all && fmt::has_stencil(f) { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH }
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// The t255 buffer's layout, as boxon-vkshader's `emit::shader` has it (checked against it in
/// `tests::slot_tables_match_the_translator`): one stride dword per view heap slot, then from
/// `VIEW_ADDRESSES` two dwords per slot, the title address of the buffer view there (0 for any
/// other view). Shaders that pick a buffer view at a computed index and walk the memory behind it
/// read its address from the second table. vkback had only the first (8 MiB): those reads went past
/// the buffer's end.
const SLOT_STRIDES_COUNT: u64 = 1 << 21;
const VIEW_ADDRESSES: u64 = SLOT_STRIDES_COUNT * 4;
const SLOT_STRIDES_BYTES: u64 = VIEW_ADDRESSES + SLOT_STRIDES_COUNT * 8;

/// Why `view_range` has no range: the two causes end differently (`slotwrite::Exit`), and were one
/// `None` counted as "view dimension not supported" until 2026-11-28 (audit A2).
enum NoRange {
    /// `viewdesc::range` does not know the view's dimension: for good.
    Dimension,
    /// The view starts below the image's first level (`Img::base`): until the image has it.
    BelowBase,
}

/// Mip/layer range and view type of a D3D12 SRV/UAV description (`viewdesc::range`), in the
/// image's levels (`Img::base`).
pub(crate) fn view_range(srv: bool, d: &[u32; 10], img: &Img) -> Result<(vk::ImageViewType, u32, u32, u32, u32), NoRange> {
    let (ty, mip, mips, layer, layers) = viewdesc::range(srv, d, img.mips + img.base, img.layers).ok_or(NoRange::Dimension)?;
    Ok((ty, mip.checked_sub(img.base).ok_or(NoRange::BelowBase)?, mips, layer, layers))
}

#[allow(dead_code)]
fn _unused(_: Buf) {}

pub(crate) use fmt::{half_to_f32, pc_format};

/// About the bytes an image takes (no padding or alignment).
/// Block-compressed formats: `bpp` is bytes per 4x4 block (as the copies use it), so the sides count
/// in blocks; texels counted as blocks made BC images 16 times too large (mem_report showed 104 GB in
/// a 6.4 GB arena, and the idle sweep freed a sixteenth of what it meant to).
fn img_bytes(i: &Img) -> u64 {
    let d = &i.desc;
    let side = |v: u64| if fmt::is_bc(i.fmt) { v.max(1).div_ceil(4) } else { v.max(1) };
    let b = side(d.width >> i.base) * side(u64::from(d.height >> i.base)) * u64::from(d.depth_or_array.max(1)) * u64::from(i.bpp.max(1)) * u64::from(d.samples.max(1));
    if i.mips > 1 { b * 4 / 3 } else { b }
}

#[cfg(test)]
mod t255_tests {
    /// The t255 layout is the translator's (single source: boxon-vkshader `emit::shader`).
    #[test]
    fn slot_tables_match_the_translator() {
        use boxon_vkshader::emit::{SLOT_STRIDES_BYTES, SLOT_STRIDES_COUNT, VIEW_ADDRESSES};
        assert_eq!(super::SLOT_STRIDES_COUNT, u64::from(SLOT_STRIDES_COUNT));
        assert_eq!(super::VIEW_ADDRESSES, u64::from(VIEW_ADDRESSES));
        assert_eq!(super::SLOT_STRIDES_BYTES, u64::from(SLOT_STRIDES_BYTES));
        assert_eq!(super::RAW_TWIN, boxon_vkshader::emit::VKBACK_RAW_VIEWS);
    }
}

/// The descriptor kind a buffer view range is bound as (`descjob::Ctx::view_range`): each has its own device limit.
#[derive(Clone, Copy, Debug)]
enum RangeKind {
    Storage,
    Uniform,
    /// A texel buffer view with elements of this many bytes.
    Texel(u32),
}

#[cfg(test)]
mod mesh_x_tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn indirect_mesh_maps_the_resolved_record_to_an_indirect_draw() {
        let loc = umem::GpuLocation {
            buffer: vk::Buffer::null(),
            offset: 0x40,
            device_address: 0x1000,
            remaining: 12,
        };
        match mesh_x_indirect(loc) {
            DrawCall::Indirect { kind: IndirectKind::DispatchMesh, buffer, offset } => {
                assert_eq!(buffer.as_raw(), 0);
                assert_eq!(offset, 0x40);
            }
            _ => panic!("indirect mesh did not map to DrawCall::Indirect(DispatchMesh)"),
        }
    }
}

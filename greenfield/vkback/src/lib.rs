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
pub mod texwatch;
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
mod srclife;
mod fill;
mod refresh;
mod fillgpu;
mod submit;
mod twin;
mod copysub;
pub(crate) mod viewport;
mod dump;
mod rtcheck;
mod watch;
pub(crate) mod spv_pass;
mod clampreport;
use twin::{DepthTwin, PLANE_DEPTH, PLANE_STENCIL, PLANES};
pub(crate) mod listrec;
mod sync;
pub mod maporder;
pub(crate) mod gpuprof;
pub mod notes;
pub mod landing;
mod pipewait;
mod imgmake;
mod pins;
mod imgpool;
mod xlate;
pub mod shaderstore;
pub mod shaderdb;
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
pub(crate) use frame::views::{Resolved, View};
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
    pub(crate) layout: vk::PipelineLayout,
    set2_layout: vk::DescriptorSetLayout,
    samplers: Vec<vk::Sampler>,
}

/// A pipeline the workers are making: what goes with it once it is there.
struct PartPipe {
    vb_slots: Vec<u32>,
    vb_floats: u32,
    rect_gs: bool,
    trs: Vec<Translated>,
    layout: vk::PipelineLayout,
    set2_layout: vk::DescriptorSetLayout,
    samplers: Vec<vk::Sampler>,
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
    /// What the list being recorded owns (listrec.rs), reset at every `begin_list`.
    rec: listrec::ListRec,
    pub status: Vec<ListStatus>,
    list_start: (u64, u64, u64, BTreeMap<String, u64>),
    pub d: Dev,
    pub cfg: Config,
    host: HostIndex,
    host_path: PathBuf,
    // layouts
    set_layouts: [vk::DescriptorSetLayout; 2],
    pipe_layout: vk::PipelineLayout,
    dbx: ash::ext::descriptor_buffer::Device,
    /// Descriptor sizes per set-0 binding, and the sampler descriptor size.
    dsz: [u64; 7],
    /// The null descriptor of each set-0 binding (made once in `null_fill`: a slot is nulled tens of
    /// thousands of times a frame, and each `vkGetDescriptorEXT` of the same constant cost a call).
    null_blobs: [Blob; 7],
    sampler_size: u64,
    boff: Vec<u64>,
    pub(crate) dbuf0: Buf,
    pub(crate) dbuf1: Buf,
    /// Host-visible staging for GPU-ordered descriptor and stride-table writes.
    stage: Buf,
    stage_head: u64,
    pub(crate) pending: Vec<PendingWrite>,
    /// A previous op wrote memory a later op may read.
    pub(crate) dirty: bool,
    timeline: vk::Semaphore,
    pub(crate) serial: u64,
    /// Last submitted batch serial that recorded command lists / read `dbuf0` (excludes setup-only flushes).
    pub(crate) last_draw_serial: u64,
    last_shader_ops: (u64, u64, u64),
    /// Highest observed completed value of `timeline` (`refresh_done_serial`).
    pub(crate) done_serial: u64,
    pub(crate) async_serial: u64,
    pub(crate) async_wait_pending: std::cell::Cell<u64>,
    pub(crate) async_inflight: Vec<(u64, vk::CommandBuffer)>,
    inflight: Vec<(u64, Vec<vk::CommandBuffer>)>,
    samplers: Vec<vk::Sampler>,
    // objects
    pub(crate) images: HashMap<u64, Img>,
    /// Objects destroyed once the timeline passes the serial (the last batch that may use them):
    /// images of destroyed resources and their views.
    retired: Vec<(u64, Vec<vk::ImageView>, Option<Img>)>,
    /// Live: image memory suballocated from large blocks (`arena`), by image.
    arena: arena::Arena,
    arena_of: HashMap<vk::Image, arena::Piece>,
    /// Live: pre-bound `(VkImage, arena::Piece, mem_ty)` reuse pool (`#195`).
    img_pool: imgpool::ImgPool,
    /// Live: the fills' linear staging, one persistent buffer handed out as a ring.
    fill_ring: Option<(Buf, arena::Ring)>,
    /// Zeros a partial fill reads where a texture's memory is not mapped (`fill::zero_pieces`), and the
    /// lifetime of copies by their source memory, the spill to GTT (`srclife`).
    /// (Not `zero_buf`: that one is the null views' stand-in, which a shader may write; this one only fills read.)
    fill_zeros: Option<Buf>,
    life: srclife::Life,
    /// Live: detile runs of textures split over several umem pieces (host visible, a ring).
    run_ring: Option<(Buf, arena::Ring)>,
    /// Live: staging of CPU-detiled uploads (host visible, a ring), and their count and bytes.
    upload_ring: Option<(Buf, arena::Ring)>,
    pub cpu_uploads: (u64, u64),
    /// Render-target views by subresource (one per target, not one per bind).
    pub(crate) attach_cache: HashMap<(ViewKey, u32), vk::ImageView>,
    /// Heap samplers by description (one per description, not one per slot write).
    sampler_cache: HashMap<[u32; 13], (vk::Sampler, Blob)>,
    sampler_epoch: u64,
    /// View-identity descriptor blob cache (`#197`), owned single-threaded by live descriptor prep.
    pub(crate) view_cache: viewcache::ViewBlobCache,
    /// Monotonic invalidation epoch bumped on image/view/target/`held_from`/`partial_min_lod` changes (`#197`).
    pub(crate) tex_epoch: u64,
    img_blobs: HashMap<(u32, u64), Blob>,
    views: HashMap<ViewKey, vk::ImageView>,
    /// The keys of `views` by image: an image's views go with it without a scan of every view
    /// (the scan per destroyed or let-go image was 2.5 % of the renderer in the world, p28).
    views_of: HashMap<vk::Image, Vec<ViewKey>>,
    /// `over_line`'s sum of target bytes and when it was taken.
    target_bytes: std::cell::Cell<(Option<std::time::Instant>, u64, u64)>,
    pub(crate) nulls: HashMap<(u32, bool), (Img, vk::ImageView)>,
    pub(crate) pipelines: HashMap<u64, PipelineInfo>,
    pub(crate) built: HashMap<u64, Pipe>,
    pub(crate) heaps: HashMap<u64, Heap>,
    /// The view heaps' `(start, end, slot_base)` ranges for `slot_index` (a lookup per slot read).
    pub(crate) view_heaps: Vec<(u64, u64, u32)>,
    pub(crate) unmapped_view_heaps: Vec<(u64, u64)>,
    // state
    pub tm: Option<tmem::TitleMemory>,
    tex: Option<TexProvider>,
    placed_ids: HashMap<(u64, [u32; 14]), u64>,
    placed_next: u64,
    /// Live: textures the GPU writes, by the address of their memory (`alias_at`).
    targets_at: BTreeMap<u64, u64>,
    /// How many addresses of `targets_at` name each id (`target_at`): `destroy_object` scans
    /// `targets_at` only for an id it holds.
    target_ids: HashMap<u64, u32>,
    /// The keys of `attach_cache` by image, for `destroy_object`. `destroy_object` scanned every attachment
    /// view and every GPU-written texture's address for each object gone; superseded placed textures go by the
    /// thousand in the stream-in. These two indexes name what to remove; the same entries go. It was the A/B
    /// switch `VKB_DESTROY_INDEX`, removed in the merge (rule 28; image-create ABBA: supersede_placed 193-206
    /// against 317-329 ms per 45 s of stream-in).
    attach_of: HashMap<vk::Image, Vec<(ViewKey, u32)>>,
    /// Live: placed textures by (address, id): the end of their memory at full size; their keys,
    /// and which slot shows which.
    placed_at: BTreeMap<(u64, u64), u64>,
    /// Live: placed textures read from a level other than 0: the first level filled and watched
    /// (`TextureInfo::hold_from`), the lowest any of their views has started at.
    held_from: HashMap<u64, u32>,
    /// The image each slot's descriptor shows (raw handle, 0: none) and how many slots show each
    /// image (`show_image`): an image retired while slots show it is kept for them (`retire_image`).
    shown: (Vec<u64>, HashMap<u64, u32>),
    /// Images retired while slots still show them, kept until the last of those is written (`retire_image`).
    kept_shown: HashMap<u64, (Vec<vk::ImageView>, Img)>,
    placed_keys: HashMap<u64, (u64, [u32; 14])>,
    /// By slot index (0: none). Dense: every descriptor write clears its slot's entry.
    slot_img: Vec<u64>,
    /// Live, the D3D12 path's budget and idle sweep (resource.rs `room`, `let_go_idle`): textures
    /// filled from title memory that are known but have no image now (let go or refused), how many
    /// slots name each image, the images no slot names (since when, which frame), the frame count.
    lazy: HashMap<u64, (ResourceDesc, frame::texture::TexKey)>,
    naming: HashMap<u64, u32>,
    unnamed: HashMap<u64, (std::time::Instant, u64)>,
    frame_no: u64,
    room_at: (std::time::Instant, bool),
    /// When the command pool was last trimmed (`trim_pool`).
    pool_trimmed: std::time::Instant,
    /// Textures let go idle, textures refused for want of room.
    pub let_go: (u64, u64),
    /// Colour twins of depth textures with unordered access (`depth_twin`), by the depth texture
    /// and plane (`PLANE_DEPTH`, `PLANE_STENCIL`); the slots whose unordered view shows a twin.
    twins: HashMap<(u64, u8), DepthTwin>,
    twin_slots: HashMap<u32, (u64, u8)>,
    pub(crate) twin_buf: Option<Buf>,
    /// Buffer views that do not start on 4 bytes (`exact`): their copies and the slots showing
    /// them; the buffer the copies live in.
    pub(crate) exact: exact::Homes,
    exact_buf: Option<Buf>,
    /// Slots whose t255 entries (stride, view address) are not 0 (`write_buffer`).
    pub(crate) buffer_slots: crate::slotcache::SlotBits,
    /// Slots whose reads may act on a depth twin or a copy of an unaligned view (`slot_read_at`):
    /// set where a slot gets a twin (`twin_slots`), a copy (`exact_view`) or an image with a twin
    /// (`slot_set`, `depth_twin`); cleared by `slot_reset`. A set bit only means "look".
    pub(crate) read_hooks: crate::slotcache::SlotBits,
    pub(crate) image_slots: crate::slotcache::SlotBits,
    pub(crate) uav_image_slots: crate::slotcache::SlotBits,
    pub(crate) non_null_slots: crate::slotcache::SlotBits,
    /// A slot whose zero stride entries `slot_reset` owes until its write ends (`write_slot`).
    stride_owed: Option<u32>,
    /// Copies of unordered views to write back after the op (device addresses of the copy, of its
    /// snapshot and of the title bytes; bytes).
    exact_back: Vec<(u64, u64, u64, u64)>,
    /// Copies written back into title memory (`exact_write_back`).
    pub exact_backs: u64,
    /// Copies between depth textures and twins recorded at a use (`twin_bring`).
    pub twin_copies: u64,
    /// Copies of unaligned buffer views (`exact_copy_due`).
    pub exact_copies: u64,
    /// Live: the slots being written are ones picked by index (the Execute's resync, no table
    /// read names them). Only those textures are refused for want of room; a table read is
    /// always served (the D3D12 path bounds `heap_textures` only).
    pub index_slots: bool,
    /// Slots written null for want of room: Live forgets their words, so the next write of the
    /// same words is not skipped and makes the texture once there is room.
    pub uncache: Vec<u64>,
    /// Slots refused for want of texture room, to be written again from title memory now that
    /// there is room (`Live`, at the next Execute): boxon-gpu-vk sends a slot only when the title
    /// writes it (`descriptor::sent`), so nothing else would send these again.
    pub retry_slots: Vec<u64>,
    /// Slots left null for a cause that can pass (`slotwrite::Exit::Retry`), and when each is
    /// written again (`take_retry_slots`).
    pub(crate) slot_retry: backoff::Backoff,
    /// Slots nulled because the placed texture they showed was superseded (`supersede_placed`):
    /// Live takes their words out of its cache and remembers them (`Live::stale_words`).
    pub superseded: Vec<u64>,
    /// Slot rewrites vkback started itself, and those with a submission in flight (remade.rs).
    pub remade: remade::Remade,
    refused_slots: HashSet<u64>,
    img_slots: HashMap<u64, Vec<u32>>,
    pub placed_gone: u64,
    /// Placed textures filled again from a lower level for a view that starts lower (`hold_from`).
    pub held_refills: u64,
    /// Images made from a level other than 0 (`Img::base`), and replaced for a view that starts lower.
    pub base_images: u64,
    pub base_replaced: u64,
    /// Diagnostic: placed views at address 0, of them answered by a target registered at 0, and
    /// targets registered at 0.
    pub at_zero: (u64, u64, u64),
    /// Texture SRVs made with a ResourceMinLODClamp above their first level (`write_view`).
    pub min_lod_views: u64,
    /// Our root buffers: the stride table (t255) and a zeroed buffer.
    pub(crate) zero_buf: Option<Buf>,
    pub(crate) strides: Option<Buf>,
    pub(crate) buffers: HashMap<u64, (u64, u64)>,
    pub(crate) pins: pins::DirectBufferPins,
    pub(crate) gone_ids: HashSet<u64>,
    /// slot address -> title address of the buffer view there.
    pub(crate) view_addr: slotcache::Paged<u64>,
    /// View heap slot of the first view over title memory (`flatviews.rs`; user word 0x100).
    pub(crate) mem_base: u32,
    pub pstate: pipestate::Counts,
    last_vb_slots: Vec<u32>,
    last_vb_floats: u32,
    pub(crate) cb: Option<vk::CommandBuffer>,
    pub(crate) ended: Vec<vk::CommandBuffer>,
    buffer_views: Vec<vk::BufferView>,
    /// Every vkCmd* of the backend's own command buffers: straight to Vulkan, or taped for the recording threads (tape.rs).
    pub(crate) vk: tape::Tape,
    pub(crate) signatures: HashMap<u64, IndirectKind>,
    pub(crate) scratch: Option<Buf>,
    pub(crate) scratch_next: u64,
    pub(crate) clamp: (vk::Pipeline, vk::PipelineLayout),
    /// The clamp's report of records it changed (clampreport.rs) and the ops' tags.
    clamp_rep: Option<dev::Buf>,
    /// The past-the-window count shaders write and its value at the last report (`flatviews.rs`).
    flat_past: Option<dev::Buf>,
    flat_past_seen: u32,
    /// Per entry of the count's per-shader table: its count at the last report.
    flat_past_counts: Vec<u32>,
    pub(crate) clamp_tags: clampreport::Tags,
    /// The live present count (set by live.rs at each present): the frame in reports.
    pub(crate) present_no: u64,
    /// Live: the GPU detile pass (title memory runs to a linear buffer).
    detile: (vk::Pipeline, vk::PipelineLayout),
    /// Live: translation jobs not done, by key (xlate.rs).
    translating: xlate::Jobs,
    /// Detile runs by texture shape, flat and row-factored, and the row-factored pass (fill.rs).
    runs: fill::RunCaches,
    /// Live: textures filled by the GPU from title memory (and refreshed that way).
    pub gpu_filled: u64,
    /// Live: GPU fills with byte runs (buffer copies for runs off 4 bytes, `fill::byte_runs`) and those runs.
    pub byte_run_fills: (u64, u64),
    /// Rect lists (topology 17): the fourth corner of each rectangle, computed into `rect_buf`.
    rect: (vk::Pipeline, vk::PipelineLayout),
    /// Writes changed bytes of unordered-view copies back (`exact_write_back`, shaders/writeback.comp).
    writeback: (vk::Pipeline, vk::PipelineLayout),
    rect_buf: Option<Buf>,
    rect_next: u64,
    heap_samplers: Vec<vk::Sampler>,
    /// Render targets cleared or drawn to, in order of first touch.
    pub touched: Vec<u64>,
    pub issues: notes::Issues,
    pub dispatches: u64,
    pub indirects: u64,
    pub lost: bool,
    pub submits: u64,
    /// User word 0x106 (`USER_DISPATCH_THREADS_X`) of the dispatch being recorded: the threads
    /// along X that run, 0 for all of every group (boxon-gpu-vk `host_word`, `dispatch`).
    threads_x: u32,
    pub(crate) watch: Option<u64>,
    pub(crate) snap: Option<(u64, Vec<u8>)>,
    written: fx::FxSet<u32>,
    texback: texback::TexBack,
    pub slot_writes: (u64, u64),
    pub(crate) msdebug: Option<Buf>,
    mem_watch: HashMap<u64, Vec<u32>>,
    qpool: vk::QueryPool,
    pub(crate) qstats: bool,
    pub(crate) slot_dbg: HashMap<u32, String>,
    /// Watched ops saved so far (`watch_save`, VKB_WATCH_SAVE).
    watch_saved: u32,
    /// Batch many ops into one submit (VKB_BATCH): descriptor writes then also change what earlier recorded ops see.
    pub(crate) batch: bool,
    pub(crate) prev_pipe: u64,
    skip_pipes: HashSet<String>,
    /// `<shot>.probe`: the pixel history of the frame being probed (pixprobe.rs).
    pub(crate) probe: Option<pixprobe::Probe>,
    /// Pipelines of the ray-tracing structure builder (boxon-gpu-vk's decision, `Call::PipelineBuilder`).
    pub(crate) builders: HashSet<u64>,
    cur_seq: u64,
    pub draws: u64,
    /// Live: the GPU clock (100 MHz) for timestamp query results, set before each resolve.
    pub gpu_clock: u64,
    /// Live: timestamps written at record time that are written again once the GPU has run them
    /// (address, kind 1 GPU clock / 2 system clock, count, stride), as the D3D12 path writes
    /// them when the list has run. Taken by the live driver after each submission.
    pub stamps: Vec<(u64, u8, u32, u64)>,
    /// The pipeline `build_pipeline` is building.
    building: u64,
    pub live: bool,
    /// Live: textures filled from title memory, refreshed in turns at presents (the title streams
    /// and decodes into them after creation): id, key, hash of the last contents.
    tex_keys: BTreeMap<u64, (frame::texture::TexKey, u64)>,
    /// Live: the description of each GPU-filled texture, kept for its refills.
    fill_info: HashMap<u64, std::sync::Arc<frame::texture::TextureInfo>>,
    pub refreshed: (u64, u64),
    /// Live: the textures filled from title memory that the PE side's write reports mark dirty
    /// (`texwatch`); only those are filled again.
    pub texw: texwatch::TexWatch,
    /// Live: image clears, uploads and GPU fills, recorded here instead of a submit and an idle
    /// wait each; submitted ahead of the next batch (`flush_setup`, `submit`).
    setup: Option<vk::CommandBuffer>,
    setup_ops: u32,
    setup_temps: Vec<Buf>,
    /// Fills of the setup job, recorded at its end in two phases (`take_setup`), and their bytes.
    setup_fills: Vec<FillWork>,
    setup_bytes: u64,
    /// Temporary buffers of submitted setup work, freed once the timeline passes the serial.
    inflight_temps: Vec<(u64, Vec<Buf>)>,
    /// Live: textures by console tiling (linear, swizzled, XOR host-rendered, other, XOR from title memory) at creation.
    pub tex_tiling: [u64; 5],
    pub tex_in_place: u64,
    /// The pipeline cache (saved under ~/.cache/boxon/vkback, `pipejob`), and when it was last
    /// saved with how many pipelines built then.
    pcache: vk::PipelineCache,
    pcache_path: Option<PathBuf>,
    /// Why the shared pipeline cache is neither loaded nor saved in this run (capture tools), if it isn't.
    pcache_off: Option<&'static str>,
    pcache_saved: (std::time::Instant, usize),
    /// Live: pipelines made by workers (`pipejob`): queued ones by object, failures, the per-frame
    /// wait budget and what this frame waited.
    workers: Option<pipejob::Workers>,
    gpl: Option<std::sync::Arc<gpl::GplCache>>,
    making: HashMap<u64, (u64, PartPipe)>,
    making_n: u64,
    pipe_failed: HashMap<u64, String>,
    /// Pipelines the driver refused with the rectangle geometry stage: made again without it, as
    /// boxon-gpu-vk pipeline/host.rs:838-845 does (`if made.is_err() && rect_gs.is_some()`).
    rect_refused: HashSet<u64>,
    /// Live: the compile hold and the game window's presenter (`pipewait`).
    hold: pipewait::Hold,
    /// The shader store (`shaderstore`): recording what draws use, and its warm-up.
    pub sstore: shaderstore::Store,
    /// Live: pipelines queued for the workers, draws/dispatches dropped while theirs was being made.
    pub pipe_stats: (u64, u64),
    /// CPU time per category (seconds, calls): VKB timing breakdown.
    /// CPU time per label: keyed by the label's address (a string compare per sample was a
    /// measurable cost at a million samples a second); labels are merged by text in the report.
    pub prof: std::cell::RefCell<crate::lat::Snap>,
    /// High-frequency count-only labels flushed into `prof` when inspected.
    pub(crate) hot_counts: crate::lat::HotCounts,
    /// Labels timed lately that no enclosing label has claimed yet, as (start, length) in ns on the
    /// profile clock (`pf_span`): what gives each label its own time.
    prof_open: std::cell::RefCell<Vec<(u64, u64)>>,
    /// The descriptor bytes of an Execute's index slots, made on a helper thread (`descjob`).
    aside: std::cell::RefCell<descjob::Aside>,
    ts_pool: vk::QueryPool,
    pub(crate) ts_n: u32,
    /// GPU op-class timeline: (query, label, command buffer generation).
    mk_pool: vk::QueryPool,
    pub(crate) marks: Vec<(u32, &'static str, u64)>,
    pub(crate) cb_gen: u64,
    /// Precise sync (default when batched; VKB_SYNC=global restores a barrier after every writing op).
    pub(crate) precise: bool,
    /// Live (`use_direct_descriptors`): descriptors and strides are written by the CPU straight
    /// into host-visible (BAR) buffers when the op that needs them is recorded, as the D3D12 path
    /// writes its shader-visible heap at record time; no staging copies, no epoch prologues, and
    /// the title's barriers are recorded in line.
    pub(crate) direct: bool,
    /// Live: command buffers of an Execute on their way to the submission thread, and the serial
    /// the submission signals (`flush_held`).
    held: std::cell::RefCell<(Vec<vk::CommandBuffer>, u64)>,
    held_failed: std::cell::Cell<bool>,
    /// The submission thread (`start_submitter`).
    pub(crate) submitter: Option<Submitter>,
    /// Live: the pipeline warm-up list (`warm`), and pipelines it started not yet drawn with.
    warm: Option<warm::Warm>,
    warm_started: HashSet<u64>,
    /// Pipelines the title created that the warm-up starts, with their key, before the backend
    /// object exists (Live makes objects at their first use).
    warm_infos: HashMap<u64, ([u8; 16], PipelineInfo)>,
    /// Pipeline objects put into `pipelines` by the warm-up (kept at the first use if the key
    /// matches).
    warm_inserted: HashSet<u64>,
    /// Latency trace (`lat`): timestamp queries around each merged submission, (serial, first
    /// query) not read yet, and the two command buffers of each, freed once done.
    lat_pool: vk::QueryPool,
    lat_next: std::cell::Cell<u32>,
    lat_pending: std::cell::RefCell<Vec<(u64, u32, [vk::CommandBuffer; 2])>>,
    fill_clock: fillgpu::FillClock,
    /// Precise: a global barrier is due before the next op (title barrier, copy, internal write).
    pub(crate) need_barrier: bool,
    /// Precise: the previous op was a copy or an internal write; barrier before the next op.
    pub(crate) after_barrier: bool,
    /// Precise: images drawn to or cleared since the last barrier (D3D12 orders those without barriers).
    pub(crate) att_written: HashSet<u64>,
    clear_att: Option<u64>,
    /// Precise: descriptor slots read by ops of the current epoch / by the op being set up.
    epoch_reads: fx::FxSet<u64>,
    cur_reads: fx::FxSet<u64>,
    /// A descriptor write hits a slot an op of this epoch already read: start a new epoch.
    pub(crate) conflict: bool,
    /// Descriptor copies (staging ring -> descriptor buffers) applied at the start of the epoch.
    pub(crate) epoch_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    /// Indirect-argument clamps (push constants) run in the epoch prologue.
    pub(crate) epoch_clamps: Vec<[u8; 32]>,
    /// Direct mode: the open command buffer with this epoch's clamps (sync.rs `clamp_prologue`).
    pub(crate) clamp_pro: Option<vk::CommandBuffer>,
    /// Direct mode: root UAV VAs bound after `clamp_pro` opened, for selective indirect overlap splitting.
    pub(crate) pro_root_uavs: Vec<u64>,
    /// Stages and write accesses of work recorded since the last barrier.
    pub(crate) since: (vk::PipelineStageFlags2, vk::AccessFlags2),
    /// Ops recorded in the current epoch body.
    pub(crate) body_ops: u32,
    pub(crate) pass_open: Option<(Vec<TargetRef>, Option<TargetRef>, vk::Extent2D)>,
    pub(crate) bound: (vk::CommandBuffer, [vk::Pipeline; 2], [vk::PipelineLayout; 2]),
    pub(crate) marks_on: bool,
    /// Per mark: (pipeline, list number, pass number) of the profiled frame (gpuprof.rs).
    mark_tags: Vec<(u64, u32, u32)>,
    /// gpuprof.rs: list and pass numbering of the profiled frame.
    prof_tags: gpuprof::ProfTags,
    /// gpuprof.rs: the profiled frame's indirect ops (pipeline, scratch slot offset, kind code), so
    /// the report can give the clamped argument sizes per pipeline.
    prof_indirect: Vec<(u64, u64, u32)>,
    pub sync_stats: SyncStats,
    pub(crate) rtas: rtas::RtasPool,
    accel_fn: Option<ash::khr::acceleration_structure::Device>,
}

/// Counters of the precise sync mode.
#[derive(Default, Debug, Clone)]
pub struct SyncStats {
    pub epochs: u64,
    pub conflict_epochs: u64,
    pub barriers: u64,
    pub title_barriers: u64,
    pub title_barriers_skipped: u64,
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
    /// `VKB_CLAMP_VERIFY=1`: in-line checks of indirect dispatches' records (sync.rs `verify_clamp`).
    pub clamp_verifies: u64,
    pub(crate) pending: sync::SyncScopes,
}


pub(crate) use viewcache::{Blob, DESC_MAX};

pub(crate) fn hash_bytes(b: &[u8]) -> u64 {
    // FNV-1a over 8-byte words: cheap, enough to see a texture change.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut words = b.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x100_0000_01b3);
    }
    for &x in words.remainder() {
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

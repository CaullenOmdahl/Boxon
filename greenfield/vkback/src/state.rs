//! Cohesive domain sub-states of [`crate::VulkanBackend`] (`#188`):
//! - [`DescriptorState`] (`be.desc`): bindless descriptor buffers (`dbuf0`/`dbuf1`), staging writes,
//!   heaps, slot occupancy bitsets, `ViewBlobCache`, unaligned buffer `exact` homes, depth twins,
//!   and slot retry/supersede queues.
//! - [`ResidencyState`] (`be.res`): `VkImage`/`VkImageView` maps, `Arena` block sub-allocator,
//!   pre-bound `ImgPool`, placed-texture/render-target VA aliasing, LRU residency tracking, and
//!   GPU/CPU detile streaming rings (`fill_ring`, `run_ring`, `upload_ring`, `TexWatch`).
//! - [`SyncState`] (`be.sync`): timeline/submission serials, command-buffer/setup recording queues,
//!   background `Submitter`, and precise-epoch barrier/indirect-clamp tracking (`SyncStats`).
//! - [`PipelineState`] (`be.pipes`): compiled `Pipe` map, background `pipejob::Workers`, `GplCache`,
//!   `VkPipelineCache`, pipeline warm-up state, indirect-dispatch scratch/clamp pipelines, and
//!   internal compute/graphics helper pipelines (`detile`, `rect`, `writeback`).
//!
//! Ownership & Threading: Owned exclusively by [`crate::VulkanBackend`] on the single-threaded
//! `vkback-live` renderer thread. Parallel list recording (`live/execpar.rs`) and parallel slot
//! preparation (`live/slotprep.rs`) borrow immutable snapshots (`BackendSnap`, `CachedPlanInput`)
//! across scoped worker rounds without sharing `&mut` references across threads.

use crate::*;

/// Dual-timeline completion coordinate `(gfx, comp)` for resources that may be referenced by
/// both the primary graphics queue (`VulkanBackend::timeline`) and the title async-compute queue
/// (`VulkanBackend::compute_timeline`, `#264`).
///
/// When `VKB_COMPUTE_QUEUE=0` or no compute work has been submitted, `comp == 0`, so
/// [`Self::is_reached`] reduces to `self.gfx <= done.gfx` with zero overhead.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TimelineEpoch {
    pub(crate) gfx: u64,
    pub(crate) comp: u64,
}

impl TimelineEpoch {
    pub(crate) const MAX: Self = Self { gfx: u64::MAX, comp: u64::MAX };

    #[inline(always)]
    pub(crate) const fn new(gfx: u64, comp: u64) -> Self {
        Self { gfx, comp }
    }

    #[inline(always)]
    pub(crate) const fn gfx_only(gfx: u64) -> Self {
        Self { gfx, comp: 0 }
    }

    /// Returns `true` once both the graphics and compute timelines have reached this epoch.
    #[inline(always)]
    pub(crate) const fn is_reached(self, done: Self) -> bool {
        self.gfx <= done.gfx && self.comp <= done.comp
    }
}

/// Per-Execute placed-texture pacing resolution outcome cached by
/// `(address, normalize_placed_key(resource))` during an `index_slots` window (#233).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PacedOutcome {
    /// Texture had no resident image and was refused by the pacing budget.
    PacedMissing,
    /// Texture has a resident image (already resident or created/tail-fallback'd during this Execute).
    ResolvedImage,
    /// Texture fell through to full `slot_read_one` without becoming paced-missing or resident.
    FullFallback,
}

/// Cached per-Execute placed-texture resolution entry (#233).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PacedPlacedAnswer {
    pub(crate) id: Option<u64>,
    pub(crate) outcome: PacedOutcome,
}

/// Bindless descriptor-buffer, heap, slot-tracking, sampler, exact-view, and depth-twin state
/// owned by [`crate::VulkanBackend`] (`be.desc`).
pub struct DescriptorState {
    pub(crate) set_layouts: [vk::DescriptorSetLayout; 2],
    pub(crate) pipe_layout: vk::PipelineLayout,
    pub(crate) dbx: ash::ext::descriptor_buffer::Device,
    /// Descriptor sizes per set-0 binding, and the sampler descriptor size.
    pub(crate) dsz: [u64; 7],
    /// Pre-built null descriptors for each set-0 binding (`null_fill`).
    pub(crate) null_blobs: [Blob; 7],
    pub(crate) sampler_size: u64,
    pub(crate) boff: Vec<u64>,
    pub(crate) dbuf0: Buf,
    pub(crate) dbuf1: Buf,
    /// Host-visible staging ring for GPU-ordered descriptor and stride-table writes.
    pub(crate) stage: Buf,
    pub(crate) stage_head: u64,
    pub(crate) pending: Vec<PendingWrite>,
    pub(crate) samplers: Vec<vk::Sampler>,
    pub(crate) heap_samplers: Vec<vk::Sampler>,
    /// Heap samplers cached by 13-word decoded description.
    pub(crate) sampler_cache: HashMap<[u32; 13], (vk::Sampler, Blob)>,
    pub(crate) sampler_epoch: u64,
    /// View-identity descriptor blob cache (`#197`).
    pub(crate) view_cache: viewcache::ViewBlobCache,
    /// Monotonic invalidation epoch bumped on image/view/target/`held_from`/`partial_min_lod` changes (`#197`).
    pub(crate) tex_epoch: u64,
    pub(crate) img_blobs: HashMap<(u32, u64), Blob>,
    /// Slot index -> raw `VkImageView` last written as that slot's sampled (binding 0) image
    /// descriptor. Kept only for `opt_layout` images so `optdemote.rs` can rewrite a shown SRV in
    /// `GENERAL` immediately when its image demotes (`#313`).
    pub(crate) slot_view: HashMap<u32, u64>,
    /// Helper-thread descriptor staging queue (`descjob`).
    pub(crate) aside: std::cell::RefCell<descjob::Aside>,
    pub(crate) heaps: HashMap<u64, Heap>,
    /// View heaps' `(start, end, slot_base)` ranges for `slot_index`.
    pub(crate) view_heaps: Vec<(u64, u64, u32)>,
    pub(crate) unmapped_view_heaps: Vec<(u64, u64)>,
    /// Slot address -> guest VA of the buffer view bound there.
    pub(crate) view_addr: slotcache::Paged<u64>,
    /// View-heap slot of the first flat view over title memory (`flatviews.rs`; user word `0x100`).
    pub(crate) mem_base: u32,
    pub(crate) buffer_views: Vec<vk::BufferView>,
    /// Root stand-in zeroed buffer and `t255` stride/address table.
    pub(crate) zero_buf: Option<Buf>,
    pub(crate) strides: Option<Buf>,
    pub(crate) stride_owed: Option<u32>,
    pub(crate) buffer_slots: crate::slotcache::SlotBits,
    pub(crate) read_hooks: crate::slotcache::SlotBits,
    pub(crate) image_slots: crate::slotcache::SlotBits,
    pub(crate) uav_image_slots: crate::slotcache::SlotBits,
    pub(crate) non_null_slots: crate::slotcache::SlotBits,
    /// Colour twins of depth textures with unordered access (`depth_twin`).
    pub(crate) twins: HashMap<(u64, u8), DepthTwin>,
    pub(crate) twin_slots: HashMap<u32, (u64, u8)>,
    pub(crate) twin_buf: Option<Buf>,
    pub twin_copies: u64,
    /// Copies of buffer views not aligned to 4 bytes (`exact`).
    pub(crate) exact: exact::Homes,
    pub(crate) exact_buf: Option<Buf>,
    pub(crate) exact_back: Vec<(u64, u64, u64, u64)>,
    pub exact_backs: u64,
    pub exact_copies: u64,
    /// True while writing index-picked resync slots rather than draw-table slots.
    pub index_slots: bool,
    /// Per-Execute placed-texture SRV pacing dedup map keyed by
    /// `(address, normalize_placed_key(resource))` during an `index_slots` window (#233).
    // INVARIANT (#233): the paced-placed dedup map is keyed by
    // `(address, normalize_placed_key(resource))` and lives only for one Execute `index_slots`
    // window; clearing at `index_slots_begin`/`end` is required; `paced_set` remains per
    // descriptor slot address.
    pub(crate) paced_placed: HashMap<(u64, [u32; 14]), PacedPlacedAnswer>,
    pub uncache: Vec<u64>,
    pub retry_slots: Vec<u64>,
    pub(crate) slot_retry: backoff::Backoff,
    pub superseded: Vec<u64>,
    pub remade: remade::Remade,
    pub(crate) refused_slots: HashSet<u64>,
    pub(crate) slot_dbg: HashMap<u32, String>,
}

/// Image/buffer residency, `Arena` sub-allocation, `ImgPool`, placed/target VA aliasing, LRU
/// eviction, and GPU/CPU detile streaming state owned by [`crate::VulkanBackend`] (`be.res`).
pub struct ResidencyState {
    pub(crate) images: HashMap<u64, Img>,
    /// Objects destroyed once both timelines pass their retirement epoch (`#264`).
    pub(crate) retired: Vec<(TimelineEpoch, Vec<vk::ImageView>, Option<Img>)>,
    pub(crate) arena: arena::Arena,
    pub(crate) arena_of: HashMap<vk::Image, arena::Piece>,
    /// Pre-bound `(VkImage, arena::Piece, mem_ty)` reuse pool (`#195`).
    pub(crate) img_pool: imgpool::ImgPool,
    pub(crate) views: HashMap<ViewKey, vk::ImageView>,
    pub(crate) views_of: HashMap<vk::Image, Vec<ViewKey>>,
    pub(crate) attach_cache: HashMap<(ViewKey, u32), vk::ImageView>,
    pub(crate) attach_of: HashMap<vk::Image, Vec<(ViewKey, u32)>>,
    /// Active `VkImage` handles created with `opt_layout = true` (`#313`, `VKB_OPT_LAYOUT=1|2|3`).
    /// Images leave this set only when `demote_opt_layout_on_uav` demotes them one-way (`mode 2`).
    pub(crate) opt_layout_images: HashSet<vk::Image>,
    /// Raw `VkImageView` handles belonging to `opt_layout_images` (`#313`; cleaned in `take_views`
    /// and on demotion).
    pub(crate) opt_layout_views: HashSet<u64>,
    /// `mode == 3` (`#313` Phase 3) transition snapshot: every active `opt_layout` resource keyed by
    /// its D3D12 resource id, with the `VkImage` geometry a barrier's `D3D12_BARRIER_SUBRESOURCE_RANGE`
    /// needs. Empty unless `optlayout::mode() == 3`; an entry is dropped in
    /// `placed::retire_image` / `destroy_object`. Snapshotted into `BackendSnap::opt_images`.
    pub(crate) opt_images: HashMap<u64, crate::optlayout::OptImg>,
    /// Cumulative images ever created with `opt_layout = true` (`#313` telemetry `eligible`).
    pub opt_layout_eligible: u64,
    /// Cumulative one-way demotions to `GENERAL` on a real UAV bind/clear (`#313` telemetry
    /// `demoted_on_uav`).
    pub opt_layout_demoted_uav: u64,
    pub(crate) nulls: HashMap<(u32, bool), (Img, vk::ImageView)>,
    pub(crate) target_bytes: std::cell::Cell<(Option<std::time::Instant>, u64, u64)>,
    pub(crate) buffers: HashMap<u64, (u64, u64)>,
    pub(crate) pins: pins::DirectBufferPins,
    pub(crate) gone_ids: HashSet<u64>,
    pub(crate) placed_ids: HashMap<(u64, [u32; 14]), u64>,
    pub(crate) placed_next: u64,
    pub(crate) placed_at: BTreeMap<(u64, u64), u64>,
    pub(crate) placed_keys: HashMap<u64, (u64, [u32; 14])>,
    pub(crate) held_from: HashMap<u64, u32>,
    pub(crate) targets_at: BTreeMap<u64, u64>,
    pub(crate) target_ids: HashMap<u64, u32>,
    /// Guest VA `[start, end)` of live `flags & 7 != 0` targets for Phase 0 aliasing census (`#503`).
    pub(crate) target_va: HashMap<u64, (u64, u64)>,
    /// Last `present_no` at which each live `flags & 7 != 0` target was created or bound/copied (`#503`).
    pub(crate) target_last_used: HashMap<u64, u64>,
    /// Per-60f `vram_high_pressure` toggle and `arena_streamed_cap` transition telemetry (`#503`).
    pub(crate) pressure_win: std::cell::Cell<crate::residency::PressureWindowStats>,
    pub(crate) shown: (Vec<u64>, HashMap<u64, u32>),
    pub(crate) kept_shown: HashMap<u64, (Vec<vk::ImageView>, Img)>,
    pub(crate) slot_img: Vec<u64>,
    pub(crate) img_slots: HashMap<u64, Vec<u32>>,
    pub(crate) lazy: HashMap<u64, (ResourceDesc, frame::texture::TexKey)>,
    pub(crate) naming: HashMap<u64, u32>,
    pub(crate) unnamed: HashMap<u64, (std::time::Instant, u64)>,
    pub(crate) frame_no: u64,
    pub(crate) room_at: (std::time::Instant, bool),
    pub let_go: (u64, u64),
    pub placed_gone: u64,
    pub held_refills: u64,
    pub base_images: u64,
    pub base_replaced: u64,
    pub at_zero: (u64, u64, u64),
    pub min_lod_views: u64,
    pub(crate) tex: Option<TexProvider>,
    pub(crate) fill_ring: Option<(Buf, arena::Ring)>,
    pub(crate) fill_zeros: Option<Buf>,
    pub(crate) life: srclife::Life,
    pub(crate) run_ring: Option<(Buf, arena::Ring)>,
    pub(crate) upload_ring: Option<(Buf, arena::Ring)>,
    pub cpu_uploads: (u64, u64),
    pub host_image_copies: (u64, u64),
    pub(crate) runs: fill::RunCaches,
    pub gpu_filled: u64,
    pub byte_run_fills: (u64, u64),
    pub(crate) tex_keys: BTreeMap<u64, (frame::texture::TexKey, u64)>,
    pub(crate) fill_info: HashMap<u64, std::sync::Arc<frame::texture::TextureInfo>>,
    pub refreshed: (u64, u64),
    pub texw: texwatch::TexWatch,
    pub tex_tiling: [u64; 5],
    pub tex_in_place: u64,
    pub(crate) fill_clock: fillgpu::FillClock,
}

/// Open dynamic-rendering pass state on the serial path (`SyncState::pass_open`).
pub(crate) type OpenPass = (
    Vec<TargetRef>,
    Option<TargetRef>,
    vk::Extent2D,
    crate::dev::vrs::PassVrs,
    crate::optlayout::PassOptImgs,
);

/// Saved barrier tracking carry swapped into [`SyncState`] while recording a title `kind == 2`
/// compute batch so compute-queue barriers never clobber graphics-queue carry (`#264`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SavedSyncCarry {
    pub(crate) since: (vk::PipelineStageFlags2, vk::AccessFlags2),
    pub(crate) pending: crate::sync::SyncScopes,
    pub(crate) need_barrier: bool,
    pub(crate) war_barrier: Option<(vk::PipelineStageFlags2, vk::PipelineStageFlags2)>,
    pub(crate) after_barrier: bool,
}

impl Default for SavedSyncCarry {
    fn default() -> Self {
        Self {
            since: (vk::PipelineStageFlags2::empty(), vk::AccessFlags2::empty()),
            pending: crate::sync::SyncScopes::default(),
            need_barrier: true,
            war_barrier: None,
            after_barrier: false,
        }
    }
}

/// Timeline serials, command-buffer/setup queues, background `Submitter`, and precise-epoch
/// barrier/clamp synchronization state owned by [`crate::VulkanBackend`] (`be.sync`).
pub struct SyncState {
    pub(crate) dirty: bool,
    pub(crate) serial: u64,
    pub(crate) last_draw_serial: u64,
    pub(crate) last_shader_ops: (u64, u64, u64),
    pub(crate) done_serial: u64,
    /// Monotonic serial for title `kind == 2` compute-queue submissions (`#264`).
    pub(crate) compute_serial: u64,
    /// Highest completed counter observed on `VulkanBackend::compute_timeline` (`#264`).
    pub(crate) compute_done_serial: u64,
    /// True while recording a title compute batch before `bump_compute_serial` (`#264`).
    pub(crate) compute_recording: bool,
    /// In-flight command buffers submitted to `Dev::title_compute_queue` (`#264`).
    pub(crate) compute_inflight: Vec<(u64, Vec<vk::CommandBuffer>)>,
    /// Highest graphics serial carrying setup work (`take_setup` / `flush_setup`) that subsequent
    /// title compute submissions must wait on before reading newly initialized resources (`#264`).
    pub(crate) last_setup_gfx_serial: u64,
    /// Highest `last_setup_gfx_serial` already synchronized by a title compute submission (`#264`).
    pub(crate) compute_synced_setup_gfx: u64,
    /// Pending cross-queue wait on `VulkanBackend::compute_timeline` for the next graphics
    /// submission (`#264`, analogous to `async_wait_pending`).
    pub(crate) comp_wait_pending: std::cell::Cell<u64>,
    /// Separate barrier carry for title `kind == 2` compute recording (`#264`).
    pub(crate) compute_sync_carry: SavedSyncCarry,
    pub(crate) async_serial: u64,
    pub(crate) async_wait_pending: std::cell::Cell<u64>,
    pub(crate) async_inflight: Vec<(u64, vk::CommandBuffer)>,
    pub(crate) inflight: Vec<(u64, Vec<vk::CommandBuffer>)>,
    pub(crate) pool_trimmed: std::time::Instant,
    pub(crate) cb: Option<vk::CommandBuffer>,
    pub(crate) ended: Vec<vk::CommandBuffer>,
    pub(crate) cb_gen: u64,
    pub(crate) held: std::cell::RefCell<(Vec<vk::CommandBuffer>, u64)>,
    pub(crate) held_failed: std::cell::Cell<bool>,
    pub(crate) submitter: Option<Submitter>,
    pub(crate) setup: Option<vk::CommandBuffer>,
    pub(crate) setup_ops: u32,
    /// `gpuprof` span generation of the latest setup command buffer (`gpuprof::next_setup_gen`).
    pub(crate) setup_gen: u64,
    /// Kind of the latest run in that buffer (`gpuprof/setupsplit.rs`).
    pub(crate) setup_kind: &'static str,
    pub(crate) setup_temps: Vec<Buf>,
    pub(crate) setup_fills: Vec<FillWork>,
    pub(crate) setup_bytes: u64,
    pub(crate) inflight_temps: Vec<(TimelineEpoch, Vec<Buf>)>,
    pub(crate) batch: bool,
    pub(crate) precise: bool,
    pub(crate) direct: bool,
    pub(crate) need_barrier: bool,
    pub(crate) war_barrier: Option<(vk::PipelineStageFlags2, vk::PipelineStageFlags2)>,
    pub(crate) after_barrier: bool,
    pub(crate) att_written: HashSet<u64>,
    pub(crate) clear_att: Option<u64>,
    pub(crate) epoch_reads: fx::FxSet<u64>,
    pub(crate) cur_reads: fx::FxSet<u64>,
    pub(crate) conflict: bool,
    pub(crate) epoch_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    pub(crate) epoch_clamps: Vec<[u8; 32]>,
    pub(crate) clamp_pro: Option<vk::CommandBuffer>,
    pub(crate) clamp_pro_gen: u64,
    pub(crate) pro_root_uavs: Vec<u64>,
    pub(crate) since: (vk::PipelineStageFlags2, vk::AccessFlags2),
    pub(crate) body_ops: u32,
    pub(crate) pass_open: Option<OpenPass>,
    /// True while `execpar` Stage 1 plans lists (`prepare_list_spec`) before any tape is recorded.
    /// `optdemote.rs` defers a Phase 2 demotion requested here to a serial list replay so the
    /// one-way `SHADER_READ_ONLY_OPTIMAL -> GENERAL` barrier lands in Execute order (`#313`).
    pub(crate) stage1_preparing: bool,
    /// Set when Stage 1 planned a UAV clear that needs a one-way demotion; cleared by the Stage 1
    /// caller, which then replays that list serially (`#313`).
    pub(crate) opt_demote_deferred: bool,
    pub(crate) bound: (vk::CommandBuffer, [vk::Pipeline; 2], [vk::PipelineLayout; 2]),
    /// Whether `Op::BindDescriptors` (descriptor buffer addresses + sets 0 & 1 offsets) has been
    /// emitted for each bind point (0 graphics, 1 compute) in `bound.0`.
    pub(crate) desc_bound: [bool; 2],
    /// Last 2x2 quad sample mask word pushed at `quadmask::PUSH_OFFSET` in `bound.0` (`None` until
    /// pushed or after a foreign-layout / >248 B push invalidates it).
    pub(crate) last_quad: Option<u64>,
    pub sync_stats: SyncStats,
}

/// Deduplicated per-static-sampler-set Vulkan layout bundle owned by [`PipelineState::layouts`].
pub(crate) type SharedLayout = (vk::PipelineLayout, vk::DescriptorSetLayout, Vec<vk::Sampler>);

/// Graphics/compute pipeline tables, background compilation workers, `GplCache`, `VkPipelineCache`,
/// warm-up tracking, indirect-argument scratch/clamp state, and internal helper pipelines owned by
/// [`crate::VulkanBackend`] (`be.pipes`).
pub struct PipelineState {
    pub(crate) pipelines: HashMap<u64, PipelineInfo>,
    pub(crate) built: HashMap<u64, Pipe>,
    /// Shared `VkPipelineLayout` + set-2 embedded sampler set layout + static samplers, deduplicated
    /// by `(layout::samplers_key, mip_lod_bias.to_bits())` so pipelines with identical static
    /// samplers share one layout handle and avoid redundant descriptor/sampler binds.
    pub(crate) layouts: HashMap<([u8; 16], u32), SharedLayout>,
    pub(crate) building: u64,
    pub(crate) pcache: vk::PipelineCache,
    pub(crate) pcache_path: Option<PathBuf>,
    pub(crate) pcache_off: Option<&'static str>,
    pub(crate) pcache_saved: (std::time::Instant, usize),
    pub(crate) workers: Option<pipejob::Workers>,
    pub(crate) gpl: Option<std::sync::Arc<gpl::GplCache>>,
    pub(crate) making: HashMap<u64, (u64, PartPipe)>,
    pub(crate) making_n: u64,
    pub(crate) pipe_failed: HashMap<u64, String>,
    pub(crate) rect_refused: HashSet<u64>,
    pub(crate) hold: pipewait::Hold,
    pub(crate) translating: xlate::Jobs,
    pub pipe_stats: (u64, u64),
    pub(crate) builders: HashSet<u64>,
    pub(crate) skip_pipes: HashSet<String>,
    pub(crate) prev_pipe: u64,
    pub(crate) warm: Option<warm::Warm>,
    pub(crate) warm_started: HashSet<u64>,
    pub(crate) warm_infos: HashMap<u64, ([u8; 16], PipelineInfo)>,
    pub(crate) warm_inserted: HashSet<u64>,
    pub(crate) signatures: HashMap<u64, IndirectKind>,
    pub(crate) scratch: Option<Buf>,
    pub(crate) scratch_next: u64,
    pub(crate) clamp: (vk::Pipeline, vk::PipelineLayout),
    pub(crate) clamp_rep: Option<dev::Buf>,
    pub(crate) clamp_tags: clampreport::Tags,
    pub(crate) flat_past: Option<dev::Buf>,
    pub(crate) flat_bda: Option<dev::Buf>,
    pub(crate) flat_bda_null: Option<vk::Buffer>,
    pub(crate) flat_past_seen: u32,
    pub(crate) flat_past_counts: Vec<u32>,
    pub(crate) detile: (vk::Pipeline, vk::PipelineLayout),
    pub(crate) rect: (vk::Pipeline, vk::PipelineLayout),
    pub(crate) rect_buf: Option<Buf>,
    pub(crate) rect_next: u64,
    pub(crate) writeback: (vk::Pipeline, vk::PipelineLayout),
    pub pstate: pipestate::Counts,
    pub(crate) last_vb_slots: Vec<u32>,
    pub(crate) last_vb_floats: u32,
    pub(crate) threads_x: u32,
}

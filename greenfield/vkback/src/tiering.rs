//! Warm VRAM <-> GTT texture & stale target tiering and shared GPU image relocation (`#503` Phases 4–5).
//!
//! # Ownership & Threading
//! All methods on [`VulkanBackend`] in this module run exclusively on the renderer thread
//! (`vkback-live`) alongside [`crate::arena::Arena`], [`crate::imgpool::ImgPool`], and
//! [`crate::srclife::Life`].
//!
//! # Dataflow & O5 Timeline Safety
//! - [`VulkanBackend::relocate_streamed_image`] moves an already-detiled sampled streamed texture
//!   (`flags & 7 == 0`, `!depth`, arena-backed, `!is_fresh`, not dirty/in-flight) into a
//!   destination ready arena block via `vkCmdCopyImage` on the setup stream (`Queue[0]`).
//! - **Warm VRAM -> GTT demotion (`EvictAction::WarmDemoteGtt`):** Under VRAM pressure when GTT
//!   has headroom, recently-used idle VRAM textures (`idle <= 10s`, bounded per sweep) copy into
//!   a ready GTT arena block instead of being destroyed to `lazy`, eliminating re-detile +
//!   `fill_ring` + `fb_tex_miss` storms on camera pan-backs. Never blocks on synchronous
//!   `vkAllocateMemory` (`Arena::alloc_ready_or_queue_spare` pre-warms via `vkback-arena`).
//! - **Hot GTT -> VRAM promotion (`VulkanBackend::promote_hot_gtt_textures`):** When VRAM is
//!   healthy (`!high_pressure && vram_has_safety_floor()`), actively named GTT textures that stay
//!   live for `>= PROMOTE_MIN_STREAK` consecutive sweeps promote back into existing ready
//!   non-empty VRAM arena holes (never allocating new VRAM BOs).
//! - **Stale unnamed target VRAM -> GTT demotion & auto-promotion (`#503` Phase 5):** Under VRAM
//!   pressure when GTT has headroom, GPU-written targets (`flags & 7 != 0`, `!opt_layout`,
//!   unnamed, not shown in any live descriptor slot, idle `>= IDLE_TARGET_FRAMES` presents) copy
//!   into GTT (own GTT memory for dedicated own-memory targets; persistent ready GTT arena blocks
//!   for arena-backed targets) via `vkCmdCopyImage`, freeing their VRAM immediately on the next
//!   completed serial. If a demoted target is later touched again (`touch_target`), it continues
//!   working in GTT with zero faults and auto-promotes back to VRAM once headroom returns.
//! - **INVARIANT (#503):** Every relocated image is bound to a ready block (`b.ready <= completed`)
//!   or timeline-gated via `arena.made_unready`, drains both SRV/UAV (`take_views`) and attachment
//!   (`attach_cache`/`attach_of`) views before retiring `old_img`, updates `life.gtt` atomically
//!   with `res.images`, retries all bound slots, and retires `old_img` via `retire_image` only
//!   after `vkCmdCopyImage` succeeds (`O5`).

use crate::{Img, VulkanBackend, aspect_of, img_bytes};
use ash::vk;
use std::collections::HashMap;

/// Maximum idle duration (ms) eligible for warm VRAM -> GTT demotion instead of destructive
/// eviction to `lazy` (`#503` Phase 4). Textures idle longer than this are truly cold.
pub(crate) const WARM_DEMOTE_MAX_IDLE_MS: u128 = 10_000;

/// Per-sweep image count cap for warm VRAM -> GTT demotion so setup CB copy time stays bounded.
pub(crate) const WARM_DEMOTE_SWEEP_MAX_IMAGES: usize = 16;

/// Per-sweep byte budget (16 MiB) for warm VRAM -> GTT demotion.
pub(crate) const WARM_DEMOTE_SWEEP_BUDGET: u64 = 16 << 20;

/// Consecutive active sweeps a named GTT texture must survive before promoting back to VRAM.
pub(crate) const PROMOTE_MIN_STREAK: u8 = 3;

/// Per-sweep image count cap for hot GTT -> VRAM promotion.
pub(crate) const PROMOTE_SWEEP_MAX_IMAGES: usize = 8;

/// Per-sweep byte budget (16 MiB) for hot GTT -> VRAM promotion.
pub(crate) const PROMOTE_SWEEP_BUDGET: u64 = 16 << 20;

/// Minimum free bytes already available in ready VRAM arena blocks before promoting from GTT.
const PROMOTE_MIN_VRAM_FREE: u64 = 64 << 20;

/// Minimum interval (ms) between stale idle-target VRAM -> GTT sweeps (`#503` Phase 5).
const TARGET_DEMOTE_SWEEP_MS: u128 = 250;

/// Per-sweep image count cap for stale idle-target VRAM -> GTT demotion (`#503` Phase 5).
pub(crate) const TARGET_DEMOTE_SWEEP_MAX_IMAGES: usize = 8;

/// Per-sweep byte budget (64 MiB) for stale idle-target VRAM -> GTT demotion (`#503` Phase 5).
pub(crate) const TARGET_DEMOTE_SWEEP_BUDGET: u64 = 64 << 20;

/// Per-sweep image count cap for touched GTT target -> VRAM auto-promotion (`#503` Phase 5).
pub(crate) const TARGET_PROMOTE_SWEEP_MAX_IMAGES: usize = 4;

/// Per-sweep byte budget (32 MiB) for touched GTT target -> VRAM auto-promotion (`#503` Phase 5).
pub(crate) const TARGET_PROMOTE_SWEEP_BUDGET: u64 = 32 << 20;

/// Disposition chosen for an idle unnamed streamed texture during `let_go_idle` (`#503` Phase 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvictAction {
    /// Relocate the already-detiled `VkImage` into a ready GTT arena block via `vkCmdCopyImage`,
    /// preserving its contents so camera pan-backs hit immediately with zero re-detile.
    WarmDemoteGtt,
    /// Destroy the image and move its resource ID back to `res.lazy` (cold eviction).
    DestroyToLazy,
}

/// Destination policy for [`VulkanBackend::relocate_streamed_image`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelocateTarget {
    /// Compact out of sparse VRAM block `src_blk` into a denser ready non-empty VRAM block.
    CompactVram { src_blk: usize },
    /// Warm-demote an idle VRAM texture into a ready GTT arena block (non-blocking).
    WarmDemoteGtt,
    /// Promote a hot GTT texture into an existing ready non-empty VRAM arena hole.
    PromoteVram,
}

/// Pure eviction classifier for `let_go_idle` (`#503` Phase 4).
///
/// Selects [`EvictAction::WarmDemoteGtt`] only when:
/// - `vram_pressure` is active (real VRAM pressure, not soft-cap or GTT pressure),
/// - `gtt_has_room` (`og < -2%` of budget),
/// - the image is currently in VRAM (`!is_gtt`),
/// - `idle_ms <= WARM_DEMOTE_MAX_IDLE_MS`, and
/// - per-sweep count and byte caps (`WARM_DEMOTE_SWEEP_MAX_IMAGES`, `WARM_DEMOTE_SWEEP_BUDGET`)
///   have not been reached.
pub(crate) fn classify_eviction(
    vram_pressure: bool,
    gtt_has_room: bool,
    is_gtt: bool,
    idle_ms: u128,
    warm_count: usize,
    warm_bytes: u64,
) -> EvictAction {
    if vram_pressure
        && gtt_has_room
        && !is_gtt
        && idle_ms <= WARM_DEMOTE_MAX_IDLE_MS
        && warm_count < WARM_DEMOTE_SWEEP_MAX_IMAGES
        && warm_bytes < WARM_DEMOTE_SWEEP_BUDGET
    {
        EvictAction::WarmDemoteGtt
    } else {
        EvictAction::DestroyToLazy
    }
}

/// Updates consecutive active-sweep streaks for currently named GTT texture IDs and returns IDs
/// that reached [`PROMOTE_MIN_STREAK`], ordered hottest-first (`streak DESC, id ASC`).
pub(crate) fn update_gtt_hot_streaks(
    streaks: &mut HashMap<u64, u8>,
    active_gtt_ids: &[u64],
) -> Vec<u64> {
    if active_gtt_ids.is_empty() {
        streaks.clear();
        return Vec::new();
    }
    let mut next: HashMap<u64, u8> = HashMap::with_capacity(active_gtt_ids.len());
    let mut ready: Vec<(u8, u64)> = Vec::new();
    for &id in active_gtt_ids {
        let s = streaks.get(&id).copied().unwrap_or(0).saturating_add(1);
        next.insert(id, s);
        if s >= PROMOTE_MIN_STREAK {
            ready.push((s, id));
        }
    }
    *streaks = next;
    ready.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ready.into_iter().map(|(_, id)| id).collect()
}

/// Pure gate deciding whether stale unnamed GPU-written targets (`>= IDLE_TARGET_FRAMES`) should
/// be demoted from VRAM to GTT on this sweep (`#503` Phase 5).
///
/// Active only under real VRAM pressure (`high_pressure || ov >= 0`) while GTT retains at least
/// `2%` of budget headroom (`og < -2 * pct`), so healthy 16 GiB GPUs incur zero work.
#[inline]
pub(crate) fn can_demote_stale_targets(high_pressure: bool, ov: i64, og: i64, budget: u64) -> bool {
    let pct = (budget / 100) as i64;
    (high_pressure || ov >= 0) && og < -2 * pct
}

/// Pure predicate checking that every live descriptor slot referencing a target has a known
/// guest descriptor address (for `retry_slots` rewrite) and is NOT a compute UAV slot
/// (`#503` Phase 5).
#[inline]
pub(crate) fn shown_slots_safe_for_relocation(
    slots: &[u32],
    has_addr: impl Fn(u32) -> bool,
    is_uav_slot: impl Fn(u32) -> bool,
) -> bool {
    slots.iter().all(|&s| has_addr(s) && !is_uav_slot(s))
}

/// Pure selector ordering stale unnamed VRAM target candidates `(id, last_used, approx_bytes,
/// is_own_memory)` that have been idle for at least `min_idle_frames` (`#503` Phase 5).
///
/// Prefers own-memory targets first (whose `vkFreeMemory` immediately returns physical VRAM to
/// the driver on the next serial without waiting for an entire arena block to empty), then
/// largest-first, then oldest-first, then `id` ascending.
pub(crate) fn select_stale_target_candidates(
    present_no: u64,
    min_idle_frames: u64,
    candidates: impl Iterator<Item = (u64, u64, u64, bool)>,
) -> Vec<u64> {
    let mut picked: Vec<(bool, u64, u64, u64)> = candidates
        .filter(|&(_, last, _, _)| present_no.saturating_sub(last) >= min_idle_frames)
        .map(|(id, last, bytes, is_own)| (is_own, bytes, last, id))
        .collect();
    picked.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    picked.into_iter().map(|(_, _, _, id)| id).collect()
}

impl VulkanBackend {
    /// Checks whether a live streamed texture `(id, img)` satisfies all preconditions for
    /// timeline-safe `vkCmdCopyImage` relocation (`O5`).
    pub(crate) fn can_relocate_streamed(&self, id: u64, img: &Img) -> bool {
        if img.mem != vk::DeviceMemory::null()
            || img.depth
            || (img.desc.flags & 7) != 0
            || self.res.arena.is_fresh(img.image)
            || self.texback.has_job(id)
            || self.res.texw.dirty.contains(&id)
        {
            return false;
        }
        self.res.img_slots.get(&id).is_none_or(|slots| {
            slots.iter().all(|&s| {
                self.res.slot_img.get(s as usize) != Some(&id) || self.slot_addr_of(s).is_some()
            })
        })
    }

    /// Relocates a live detiled streamed texture `id` via GPU `vkCmdCopyImage` into the requested
    /// [`RelocateTarget`], updating `arena_of`, `arena.made`, `img_pool`, `life.gtt`,
    /// `partial_min_lod`, `res.images`, and any bound descriptor slots, then retiring `old_img`.
    ///
    /// Returns `Some(piece_bytes)` on success, or `None` (leaving `old_img` untouched and
    /// freeing any temporary destination allocation) if allocation, bind, or copy fails.
    ///
    /// INVARIANT (#503, #194): Preserves `O5` timeline safety — destination blocks always have
    /// `b.ready <= completed`, `arena.made(new_image, self.sync.serial + 1)` gates descriptor
    /// publication, `img_pool.track_live` records `unbound.with_mem_ty(dst_mem_ty)`, and
    /// `old_img` is retired only after `vkCmdCopyImage` + post-copy barrier succeeds.
    pub(crate) fn relocate_streamed_image(
        &mut self,
        id: u64,
        old_img: Img,
        target: RelocateTarget,
        completed: u64,
        reason: &'static str,
    ) -> Option<u64> {
        let pool_key = self.res.img_pool.take_live_key(old_img.image)?;
        let unbound = pool_key.unbound();
        let (async_buf, async_len) = self.d.async_families_buf();
        let async_fams = &async_buf[..async_len];
        let mut ci = vk::ImageCreateInfo::default()
            .flags(unbound.flags)
            .image_type(unbound.image_type)
            .format(unbound.format)
            .extent(vk::Extent3D {
                width: unbound.extent[0],
                height: unbound.extent[1],
                depth: unbound.extent[2],
            })
            .mip_levels(unbound.mip_levels)
            .array_layers(unbound.array_layers)
            .samples(unbound.samples)
            .tiling(unbound.tiling)
            .usage(unbound.usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if unbound.sharing_concurrent && async_fams.len() > 1 {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(async_fams);
        }
        let (new_image, req) = if let Some(pre) = self.res.img_pool.take_precreated(&unbound) {
            pre
        } else {
            let Ok(im) = (unsafe { self.d.dev.create_image(&ci, None) }) else {
                self.res.img_pool.track_live(old_img.image, pool_key);
                return None;
            };
            let r = unsafe { self.d.dev.get_image_memory_requirements(im) };
            (im, r)
        };

        let dst_mem_ty = match target {
            RelocateTarget::CompactVram { .. } => Some(pool_key.mem_ty),
            RelocateTarget::WarmDemoteGtt => self.gtt_memory_type(req.memory_type_bits),
            RelocateTarget::PromoteVram => {
                self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            }
        };
        let Some(dst_mem_ty) = dst_mem_ty else {
            self.res.img_pool.track_live(old_img.image, pool_key);
            unsafe { self.d.dev.destroy_image(new_image, None) };
            return None;
        };

        let alloc = match target {
            RelocateTarget::CompactVram { src_blk } => self.res.arena.alloc_existing_excluding(
                dst_mem_ty,
                false,
                req,
                completed,
                src_blk,
            ),
            RelocateTarget::WarmDemoteGtt => self.res.arena.alloc_ready_or_queue_spare(
                &self.d.dev,
                dst_mem_ty,
                false,
                req,
                completed,
                self.sync.serial + 1,
            ),
            RelocateTarget::PromoteVram => self.res.arena.alloc_existing_excluding(
                dst_mem_ty,
                false,
                req,
                completed,
                usize::MAX,
            ),
        };
        let Some((dst_mem, dst_off, dst_piece)) = alloc else {
            self.res.img_pool.track_live(old_img.image, pool_key);
            unsafe { self.d.dev.destroy_image(new_image, None) };
            return None;
        };

        if unsafe { self.d.dev.bind_image_memory(new_image, dst_mem, dst_off) }.is_err() {
            self.res.img_pool.track_live(old_img.image, pool_key);
            self.res.arena.free(dst_piece);
            unsafe { self.d.dev.destroy_image(new_image, None) };
            return None;
        }

        let aspect = aspect_of(old_img.fmt, false);
        let sub_range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(vk::REMAINING_ARRAY_LAYERS);
        let mut regions = Vec::with_capacity(unbound.mip_levels as usize);
        for mip in 0..unbound.mip_levels {
            let sub = vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(mip)
                .base_array_layer(0)
                .layer_count(unbound.array_layers);
            regions.push(
                vk::ImageCopy::default()
                    .src_subresource(sub)
                    .dst_subresource(sub)
                    .extent(vk::Extent3D {
                        width: (unbound.extent[0] >> mip).max(1),
                        height: (unbound.extent[1] >> mip).max(1),
                        depth: (unbound.extent[2] >> mip).max(1),
                    }),
            );
        }
        let old_handle = old_img.image;
        let copy_ok = self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
            let pre = [
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(
                        vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(old_handle)
                    .subresource_range(sub_range),
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(new_image)
                    .subresource_range(sub_range),
            ];
            d.dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&pre),
            );
            d.dev.cmd_copy_image(
                cb,
                old_handle,
                vk::ImageLayout::GENERAL,
                new_image,
                vk::ImageLayout::GENERAL,
                &regions,
            );
            let post = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::TRANSFER_READ
                        | vk::AccessFlags2::TRANSFER_WRITE,
                )
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(new_image)
                .subresource_range(sub_range)];
            d.dev.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().image_memory_barriers(&post),
            );
        });
        if copy_ok.is_err() {
            self.res.img_pool.track_live(old_img.image, pool_key);
            self.res.arena.free(dst_piece);
            unsafe { self.d.dev.destroy_image(new_image, None) };
            return None;
        }

        self.res.arena_of.insert(new_image, dst_piece);
        self.res.arena.made(new_image, self.sync.serial + 1);
        self.res.img_pool.track_live(new_image, unbound.with_mem_ty(dst_mem_ty));
        if let Some(&lod) = self.res.life.partial_min_lod.get(&old_handle) {
            self.res.life.partial_min_lod.insert(new_image, lod);
        }
        match target {
            RelocateTarget::WarmDemoteGtt => {
                self.res.life.restore_gtt(new_image, dst_piece.2);
            }
            RelocateTarget::PromoteVram => {
                self.res.life.remove_gtt(old_handle);
            }
            RelocateTarget::CompactVram { .. } => {}
        }
        let mut new_img = old_img;
        new_img.image = new_image;
        self.res.images.insert(id, new_img);
        if let Some(slots) = self.res.img_slots.get(&id).cloned() {
            for s in slots {
                if self.res.slot_img.get(s as usize) == Some(&id)
                    && let Some(at) = self.slot_addr_of(s)
                {
                    self.desc.uncache.push(at);
                    self.desc.retry_slots.push(at);
                }
            }
        }
        let old_views = self.take_views(old_handle);
        self.retire_image(old_img, old_views, reason);
        Some(dst_piece.2)
    }

    /// Attempts warm VRAM -> GTT demotion of an idle unnamed streamed texture `id` during
    /// `let_go_idle` (`#503` Phase 4). Returns `Some(approx_vram_bytes)` on success (leaving `id`
    /// live in GTT and in `res.unnamed` so a later GTT-pressure or cold sweep can still destroy it),
    /// or `None` if the caller should fall back to destructive `DestroyToLazy`.
    pub(crate) fn try_warm_demote_idle(&mut self, id: u64, completed: u64) -> Option<u64> {
        if !self.live || !self.evictable(id) || self.res.naming.contains_key(&id) {
            return None;
        }
        let old_img = *self.res.images.get(&id)?;
        if self.res.life.is_gtt(old_img.image) || !self.can_relocate_streamed(id, &old_img) {
            return None;
        }
        let approx = img_bytes(&old_img);
        let moved_bytes = self.relocate_streamed_image(
            id,
            old_img,
            RelocateTarget::WarmDemoteGtt,
            completed,
            "idle VRAM texture warm-demoted to GTT (#503)",
        )?;
        self.res.life.warm_demoted += 1;
        self.res.life.warm_demoted_bytes += moved_bytes;
        Some(approx)
    }

    /// Promotes actively named GTT textures back into existing ready VRAM arena holes when VRAM
    /// has comfortable headroom (`!high_pressure && vram_has_safety_floor()`, `#503` Phase 4).
    /// O(1) no-op whenever no textures reside in GTT.
    pub(crate) fn promote_hot_gtt_textures(&mut self, completed: u64, high_pressure: bool) {
        if !self.live || self.res.life.gtt_is_empty() {
            self.res.life.gtt_hot.clear();
            return;
        }
        if high_pressure || !self.vram_has_safety_floor() {
            return;
        }
        let (_, v_free) = self.res.arena.usage_where(|ty| self.device_local(ty));
        if v_free < PROMOTE_MIN_VRAM_FREE {
            return;
        }
        let active_gtt: Vec<u64> = self
            .res
            .naming
            .keys()
            .copied()
            .filter(|id| {
                self.res
                    .images
                    .get(id)
                    .is_some_and(|img| self.res.life.is_gtt(img.image))
            })
            .collect();
        let candidates = update_gtt_hot_streaks(&mut self.res.life.gtt_hot, &active_gtt);
        if candidates.is_empty() {
            return;
        }
        let mut promoted = 0usize;
        let mut promoted_bytes = 0u64;
        for id in candidates {
            if promoted >= PROMOTE_SWEEP_MAX_IMAGES || promoted_bytes >= PROMOTE_SWEEP_BUDGET {
                break;
            }
            let Some(&old_img) = self.res.images.get(&id) else {
                continue;
            };
            if !self.res.life.is_gtt(old_img.image) || !self.can_relocate_streamed(id, &old_img) {
                continue;
            }
            let Some(bytes) = self.relocate_streamed_image(
                id,
                old_img,
                RelocateTarget::PromoteVram,
                completed,
                "hot GTT texture promoted back to VRAM (#503)",
            ) else {
                break;
            };
            self.res.life.gtt_hot.remove(&id);
            self.res.life.warm_promoted += 1;
            self.res.life.warm_promoted_bytes += bytes;
            promoted += 1;
            promoted_bytes += bytes;
        }
        if promoted > 0 {
            self.bump_tex_epoch();
        }
    }

    /// Checks whether a live GPU-written target `(id, img)` satisfies all preconditions for
    /// timeline-safe `vkCmdCopyImage` relocation between VRAM and GTT (`#503` Phase 5, `O5`).
    ///
    /// Supports both `GENERAL`-layout targets and non-UAV `opt_layout` color render targets
    /// (whose resting layout is guaranteed `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`).
    pub(crate) fn can_relocate_target(&self, id: u64, img: &Img) -> bool {
        use vk::Handle;
        let is_own = img.mem != vk::DeviceMemory::null();
        let is_arena = self.res.arena_of.contains_key(&img.image);
        let opt_unsupported = img.opt_layout && ((img.desc.flags & 4) != 0 || img.depth);
        if !self.live
            || (img.desc.flags & 7) == 0
            || (!is_own && !is_arena)
            || opt_unsupported
            || self.res.arena.is_fresh(img.image)
            || self.has_twin(id)
            || self.texback.has_job(id)
            || self.res.texw.dirty.contains(&id)
            || self.res.kept_shown.contains_key(&img.image.as_raw())
        {
            return false;
        }
        self.res.img_slots.get(&id).is_none_or(|slots| {
            slots.iter().all(|&s| {
                self.res.slot_img.get(s as usize) != Some(&id) || self.slot_addr_of(s).is_some()
            })
        })
    }

    /// Relocates a live GPU-written target `id` (`flags & 7 != 0`, `!opt_layout`) between VRAM and
    /// GTT via `vkCmdCopyImage` on the setup stream (`#503` Phase 5, `O5`).
    ///
    /// - Own-memory targets (`old_img.mem != null`) allocate dedicated own memory in the target
    ///   heap so freeing `old_img` immediately returns physical VRAM to the driver on the next
    ///   completed serial.
    /// - Arena-backed targets (`old_img.mem == null`) allocate from persistent target arena blocks
    ///   (`is_target = true`) without blocking on synchronous `vkAllocateMemory`.
    /// - Drains both SRV/UAV (`take_views`) and attachment (`attach_cache` / `attach_of`) views
    ///   before retiring `old_img`.
    ///
    /// INVARIANT (#503): Preserves `O5` timeline safety — destination images are gated by
    /// `arena.made` / `arena.made_unready`, both SRV/UAV and attachment views of `old_img` are
    /// retired with `old_img`, and `old_img` is retired only after `vkCmdCopyImage` succeeds.
    pub(crate) fn relocate_target_image(
        &mut self,
        id: u64,
        old_img: Img,
        to_gtt: bool,
        completed: u64,
        shown_slots: &[u32],
        reason: &'static str,
    ) -> Option<u64> {
        let (ty, extent) = match old_img.desc.dimension {
            2 => (
                vk::ImageType::TYPE_1D,
                vk::Extent3D {
                    width: ((old_img.desc.width as u32) >> old_img.base).max(1),
                    height: 1,
                    depth: 1,
                },
            ),
            3 => (
                vk::ImageType::TYPE_2D,
                vk::Extent3D {
                    width: ((old_img.desc.width as u32) >> old_img.base).max(1),
                    height: (old_img.desc.height >> old_img.base).max(1),
                    depth: 1,
                },
            ),
            4 => (
                vk::ImageType::TYPE_3D,
                vk::Extent3D {
                    width: ((old_img.desc.width as u32) >> old_img.base).max(1),
                    height: (old_img.desc.height >> old_img.base).max(1),
                    depth: ((u32::from(old_img.desc.depth_or_array)) >> old_img.base).max(1),
                },
            ),
            _ => return None,
        };
        let props = self.d.format_props(old_img.fmt).optimal_tiling_features;
        let extended = self.storage_needs_extended_usage(&old_img.desc, old_img.fmt, props);
        let is_opt = old_img.opt_layout && self.res.opt_layout_images.contains(&old_img.image);
        let eff_opt_mode = if is_opt {
            crate::optlayout::mode()
        } else {
            0
        };
        let (usage, flags, fmt_pair) = crate::imgmake::image_usage_and_flags(
            &old_img.desc,
            old_img.fmt,
            old_img.depth,
            ty,
            extent.width,
            extent.height,
            old_img.layers,
            props,
            extended,
            old_img.host_transfer,
            eff_opt_mode,
        );
        let usage = usage | crate::dev::vrs::usage_for(&old_img.desc, old_img.fmt, &self.d.vrs);
        let samples = vk::SampleCountFlags::from_raw(old_img.desc.samples.max(1));
        let (async_buf, async_len) = self.d.async_families_buf();
        let async_fams = &async_buf[..async_len];
        let sharing_concurrent = crate::imgmake::image_sharing_concurrent(
            old_img.desc.flags,
            self.d.title_compute_active(),
            async_fams.len(),
        );
        let mut ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(old_img.fmt)
            .extent(extent)
            .mip_levels(old_img.mips)
            .array_layers(old_img.layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if sharing_concurrent {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(async_fams);
        }
        let fmt_list_arr = fmt_pair.unwrap_or([old_img.fmt, old_img.fmt]);
        let mut fmt_list_ci = vk::ImageFormatListCreateInfo::default().view_formats(&fmt_list_arr);
        if fmt_pair.is_some() {
            ci = ci.push_next(&mut fmt_list_ci);
        }

        let new_image = unsafe { self.d.dev.create_image(&ci, None) }.ok()?;
        let req = unsafe { self.d.dev.get_image_memory_requirements(new_image) };
        let dst_mem_ty = if to_gtt {
            self.gtt_memory_type(req.memory_type_bits)
        } else {
            self.d
                .find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        };
        let Some(dst_mem_ty) = dst_mem_ty else {
            unsafe { self.d.dev.destroy_image(new_image, None) };
            return None;
        };

        let was_own = old_img.mem != vk::DeviceMemory::null();
        let (new_mem, dst_piece, moved_bytes) = if was_own {
            let prio = if to_gtt { None } else { Some(0.9) };
            let Ok(mem) = self.d.alloc_mem_type(req, dst_mem_ty, false, prio) else {
                unsafe { self.d.dev.destroy_image(new_image, None) };
                return None;
            };
            if unsafe { self.d.dev.bind_image_memory(new_image, mem, 0) }.is_err() {
                unsafe {
                    self.d.dev.destroy_image(new_image, None);
                    self.d.dev.free_memory(mem, None);
                }
                return None;
            }
            (mem, None, req.size)
        } else {
            let alloc = if to_gtt {
                self.res.arena.alloc_ready_or_queue_spare(
                    &self.d.dev,
                    dst_mem_ty,
                    true,
                    req,
                    completed,
                    self.sync.serial + 1,
                )
            } else {
                self.res.arena.alloc_existing_excluding(
                    dst_mem_ty,
                    true,
                    req,
                    completed,
                    usize::MAX,
                )
            };
            let Some((dst_mem, dst_off, piece)) = alloc else {
                unsafe { self.d.dev.destroy_image(new_image, None) };
                return None;
            };
            if unsafe { self.d.dev.bind_image_memory(new_image, dst_mem, dst_off) }.is_err() {
                self.res.arena.free(piece);
                unsafe { self.d.dev.destroy_image(new_image, None) };
                return None;
            }
            (vk::DeviceMemory::null(), Some(piece), piece.2)
        };

        let aspect = aspect_of(old_img.fmt, true);
        let sub_range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(vk::REMAINING_MIP_LEVELS)
            .layer_count(vk::REMAINING_ARRAY_LAYERS);
        let mut regions = Vec::with_capacity(old_img.mips as usize);
        for mip in 0..old_img.mips {
            let sub = vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(mip)
                .base_array_layer(0)
                .layer_count(old_img.layers);
            regions.push(
                vk::ImageCopy::default()
                    .src_subresource(sub)
                    .dst_subresource(sub)
                    .extent(vk::Extent3D {
                        width: (extent.width >> mip).max(1),
                        height: (extent.height >> mip).max(1),
                        depth: (extent.depth >> mip).max(1),
                    }),
            );
        }
        let old_handle = old_img.image;
        let copy_ok = self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
            if is_opt {
                let pre = [
                    crate::optlayout::to_transfer_src(old_handle),
                    crate::optlayout::to_transfer_dst(new_image, true),
                ];
                d.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&pre),
                );
                d.dev.cmd_copy_image(
                    cb,
                    old_handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
                let post = [crate::optlayout::from_transfer_dst(new_image)];
                d.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&post),
                );
            } else {
                let pre = [
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(
                            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                                | vk::AccessFlags2::SHADER_WRITE
                                | vk::AccessFlags2::TRANSFER_WRITE,
                        )
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(old_handle)
                        .subresource_range(sub_range),
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(new_image)
                        .subresource_range(sub_range),
                ];
                d.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&pre),
                );
                d.dev.cmd_copy_image(
                    cb,
                    old_handle,
                    vk::ImageLayout::GENERAL,
                    new_image,
                    vk::ImageLayout::GENERAL,
                    &regions,
                );
                let post = [vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(new_image)
                    .subresource_range(sub_range)];
                d.dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().image_memory_barriers(&post),
                );
            }
        });
        if copy_ok.is_err() {
            if let Some(piece) = dst_piece {
                self.res.arena.free(piece);
            }
            unsafe {
                self.d.dev.destroy_image(new_image, None);
                if new_mem != vk::DeviceMemory::null() {
                    self.d.dev.free_memory(new_mem, None);
                }
            }
            return None;
        }

        if let Some(piece) = dst_piece {
            self.res.arena_of.insert(new_image, piece);
            self.res.arena.made(new_image, self.sync.serial + 1);
        } else {
            self.res
                .arena
                .made_unready(new_image, self.sync.last_draw_serial, self.sync.serial + 1);
        }
        if to_gtt {
            self.res.life.restore_gtt(new_image, moved_bytes);
            self.res.life.gtt_targets.insert(id);
            self.res.life.gtt_target_touched.remove(&id);
        } else {
            self.res.life.remove_gtt(old_handle);
            self.res.life.gtt_targets.remove(&id);
            self.res.life.gtt_target_touched.remove(&id);
        }
        if is_opt {
            self.res.opt_layout_images.insert(new_image);
            if let Some(opt) = self.res.opt_images.get_mut(&id) {
                opt.image = new_image;
            }
        }
        let mut new_img = old_img;
        new_img.image = new_image;
        new_img.mem = new_mem;
        new_img.opt_layout = is_opt;
        self.res.images.insert(id, new_img);
        if let Some(slots) = self.res.img_slots.get(&id).cloned() {
            for s in slots {
                if self.res.slot_img.get(s as usize) == Some(&id)
                    && let Some(at) = self.slot_addr_of(s)
                {
                    self.desc.uncache.push(at);
                    self.desc.retry_slots.push(at);
                }
            }
        }
        // INVARIANT (#503): Never call `write_null_slot(s)` on live `shown_slots` — nulling a
        // bindless SRV slot while `new_image` is fresh causes a 1-frame null read (e.g., HDR
        // auto-exposure reading 0.0 luminance and latching solid white). Queue `uncache` +
        // `retry_slots` instead so `hold_new_keep_prev` keeps `old_img` bound until `new_image`'s
        // copy serial completes, then atomically swaps to `new_image` and releases `kept_shown`.
        for &s in shown_slots {
            if let Some(at) = self.slot_addr_of(s) {
                self.desc.uncache.push(at);
                self.desc.retry_slots.push(at);
            }
        }
        let mut old_views = self.take_views(old_handle);
        let indexed = self.res.attach_of.remove(&old_handle);
        let akeys: Vec<(crate::ViewKey, u32)> = match indexed {
            Some(k) => k,
            None => self
                .res
                .attach_cache
                .keys()
                .filter(|k| k.0.image == old_handle)
                .copied()
                .collect(),
        };
        old_views.extend(akeys.iter().filter_map(|k| self.res.attach_cache.remove(k)));
        self.retire_image(old_img, old_views, reason);
        self.res.target_bytes.set((None, 0, 0));
        Some(moved_bytes)
    }

    /// Collects live descriptor slots (`res.shown.0`) referencing any `vk::Image` raw handle in
    /// `raw_handles`, in a single pass over `res.shown.0` (`#503` Phase 5).
    fn collect_shown_slots(&self, raw_handles: &[u64]) -> HashMap<u64, Vec<u32>> {
        let mut map: HashMap<u64, Vec<u32>> = HashMap::with_capacity(raw_handles.len());
        for &raw in raw_handles {
            if self.res.shown.1.contains_key(&raw) {
                map.entry(raw).or_default();
            }
        }
        if map.is_empty() {
            return map;
        }
        for (slot, &raw) in self.res.shown.0.iter().enumerate() {
            if raw != 0
                && let Some(v) = map.get_mut(&raw)
            {
                v.push(slot as u32);
            }
        }
        map
    }

    /// Demotes long-idle (`>= IDLE_TARGET_FRAMES`), unnamed GPU-written VRAM targets to GTT under
    /// real VRAM pressure when GTT has headroom (`#503` Phase 5). O(1) no-op when VRAM is healthy.
    pub(crate) fn demote_stale_targets(&mut self, completed: u64, high_pressure: bool) {
        use vk::Handle;
        if !self.live || self.res.target_last_used.is_empty() {
            return;
        }
        if self
            .res
            .life
            .target_sweep_at
            .is_some_and(|t| t.elapsed().as_millis() < TARGET_DEMOTE_SWEEP_MS)
        {
            return;
        }
        let Some((ov, og, budget)) = self.over_line() else {
            return;
        };
        if !can_demote_stale_targets(high_pressure, ov, og, budget) {
            return;
        }
        self.res.life.target_sweep_at = Some(std::time::Instant::now());
        let candidates = select_stale_target_candidates(
            self.present_no,
            crate::residency::IDLE_TARGET_FRAMES,
            self.res.target_last_used.iter().filter_map(|(&id, &last)| {
                if self.res.naming.contains_key(&id) {
                    return None;
                }
                let img = self.res.images.get(&id)?;
                if self.res.life.is_gtt(img.image) || !self.can_relocate_target(id, img) {
                    return None;
                }
                Some((id, last, img_bytes(img), img.mem != vk::DeviceMemory::null()))
            }),
        );
        if candidates.is_empty() {
            return;
        }
        let batch_raws: Vec<u64> = candidates
            .iter()
            .take(TARGET_DEMOTE_SWEEP_MAX_IMAGES * 2)
            .filter_map(|id| self.res.images.get(id).map(|i| i.image.as_raw()))
            .collect();
        let shown_map = self.collect_shown_slots(&batch_raws);
        let mut demoted = 0usize;
        let mut demoted_bytes = 0u64;
        for id in candidates.into_iter().take(TARGET_DEMOTE_SWEEP_MAX_IMAGES * 2) {
            if demoted >= TARGET_DEMOTE_SWEEP_MAX_IMAGES
                || demoted_bytes >= TARGET_DEMOTE_SWEEP_BUDGET
            {
                break;
            }
            let Some(&old_img) = self.res.images.get(&id) else {
                continue;
            };
            if self.res.life.is_gtt(old_img.image) || !self.can_relocate_target(id, &old_img) {
                continue;
            }
            let raw = old_img.image.as_raw();
            let slots = shown_map.get(&raw).map(Vec::as_slice).unwrap_or(&[]);
            // INVARIANT (#503): Skip any target currently bound to a live compute UAV descriptor
            // slot (`uav_image_slots`): compute shaders may write to it via bindless indexing
            // without calling `OMSetRenderTargets`/`touch_target`, and `pin_prev_srv` protects
            // SRV slots only.
            if !shown_slots_safe_for_relocation(
                slots,
                |s| self.slot_addr_of(s).is_some(),
                |s| self.desc.uav_image_slots.contains(s),
            ) {
                continue;
            }
            let Some(bytes) = self.relocate_target_image(
                id,
                old_img,
                true,
                completed,
                slots,
                "stale idle target demoted to GTT (#503)",
            ) else {
                continue;
            };
            self.res.life.target_demoted += 1;
            self.res.life.target_demoted_bytes += bytes;
            demoted += 1;
            demoted_bytes += bytes;
        }
        if demoted > 0 {
            self.bump_tex_epoch();
            self.res.room_at.0 = std::time::Instant::now() - std::time::Duration::from_secs(1);
            self.res.life.gtt_room_at = None;
        }
    }

    /// Auto-promotes any GTT-demoted GPU-written target that the title touched again back to VRAM
    /// once VRAM has comfortable headroom (`!high_pressure && vram_has_safety_floor()`, `#503` Phase 5).
    /// O(1) no-op whenever no demoted targets have been touched.
    pub(crate) fn promote_touched_gtt_targets(&mut self, completed: u64, high_pressure: bool) {
        use vk::Handle;
        if !self.live || self.res.life.gtt_target_touched.is_empty() {
            return;
        }
        if high_pressure || !self.vram_has_safety_floor() {
            return;
        }
        let touched: Vec<u64> = self.res.life.gtt_target_touched.iter().copied().collect();
        let batch_raws: Vec<u64> = touched
            .iter()
            .filter_map(|id| self.res.images.get(id).map(|i| i.image.as_raw()))
            .collect();
        let shown_map = self.collect_shown_slots(&batch_raws);
        let mut promoted = 0usize;
        let mut promoted_bytes = 0u64;
        for id in touched {
            if promoted >= TARGET_PROMOTE_SWEEP_MAX_IMAGES
                || promoted_bytes >= TARGET_PROMOTE_SWEEP_BUDGET
            {
                break;
            }
            let Some(&old_img) = self.res.images.get(&id) else {
                self.res.life.target_destroyed(id);
                continue;
            };
            if !self.res.life.is_gtt(old_img.image) {
                self.res.life.gtt_targets.remove(&id);
                self.res.life.gtt_target_touched.remove(&id);
                continue;
            }
            if !self.can_relocate_target(id, &old_img) {
                continue;
            }
            let raw = old_img.image.as_raw();
            let slots = shown_map.get(&raw).map(Vec::as_slice).unwrap_or(&[]);
            // INVARIANT (#503): Skip any target currently bound to a live compute UAV descriptor
            // slot (`uav_image_slots`): compute shaders may write to it via bindless indexing
            // without calling `OMSetRenderTargets`/`touch_target`, and `pin_prev_srv` protects
            // SRV slots only.
            if !shown_slots_safe_for_relocation(
                slots,
                |s| self.slot_addr_of(s).is_some(),
                |s| self.desc.uav_image_slots.contains(s),
            ) {
                continue;
            }
            let Some(bytes) = self.relocate_target_image(
                id,
                old_img,
                false,
                completed,
                slots,
                "touched GTT target promoted back to VRAM (#503)",
            ) else {
                continue;
            };
            self.res.life.target_promoted += 1;
            self.res.life.target_promoted_bytes += bytes;
            promoted += 1;
            promoted_bytes += bytes;
        }
        if promoted > 0 {
            self.bump_tex_epoch();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        EvictAction, PROMOTE_MIN_STREAK, WARM_DEMOTE_MAX_IDLE_MS, WARM_DEMOTE_SWEEP_BUDGET,
        WARM_DEMOTE_SWEEP_MAX_IMAGES, can_demote_stale_targets, classify_eviction,
        select_stale_target_candidates, shown_slots_safe_for_relocation, update_gtt_hot_streaks,
    };
    use std::collections::HashMap;

    #[test]
    fn classify_eviction_warm_demotes_only_recent_vram_under_pressure_503() {
        assert_eq!(
            classify_eviction(true, true, false, 1500, 0, 0),
            EvictAction::WarmDemoteGtt
        );
        assert_eq!(
            classify_eviction(true, true, false, WARM_DEMOTE_MAX_IDLE_MS, 15, WARM_DEMOTE_SWEEP_BUDGET - 1),
            EvictAction::WarmDemoteGtt
        );
        // Soft-cap (not real VRAM pressure) preserves existing 16 GiB behavior.
        assert_eq!(
            classify_eviction(false, true, false, 1500, 0, 0),
            EvictAction::DestroyToLazy
        );
    }

    #[test]
    fn classify_eviction_falls_back_to_destroy_when_gtt_full_or_cold_or_capped_503() {
        assert_eq!(
            classify_eviction(true, false, false, 1500, 0, 0),
            EvictAction::DestroyToLazy,
            "must not warm-demote when GTT lacks room"
        );
        assert_eq!(
            classify_eviction(true, true, true, 1500, 0, 0),
            EvictAction::DestroyToLazy,
            "already-GTT images never warm-demote again"
        );
        assert_eq!(
            classify_eviction(true, true, false, WARM_DEMOTE_MAX_IDLE_MS + 1, 0, 0),
            EvictAction::DestroyToLazy,
            "truly cold textures destroy to lazy"
        );
        assert_eq!(
            classify_eviction(true, true, false, 1500, WARM_DEMOTE_SWEEP_MAX_IMAGES, 0),
            EvictAction::DestroyToLazy,
            "per-sweep image cap bounds setup CB copy cost"
        );
        assert_eq!(
            classify_eviction(true, true, false, 1500, 0, WARM_DEMOTE_SWEEP_BUDGET),
            EvictAction::DestroyToLazy,
            "per-sweep byte cap bounds setup CB copy cost"
        );
    }

    #[test]
    fn gtt_hot_streaks_require_consecutive_active_sweeps_and_drop_idle_503() {
        let mut streaks = HashMap::new();
        for sweep in 1..PROMOTE_MIN_STREAK {
            let ready = update_gtt_hot_streaks(&mut streaks, &[10, 20]);
            assert!(ready.is_empty(), "sweep {sweep} must not promote early");
        }
        // Texture 20 goes idle before reaching threshold; 10 stays hot and promotes.
        let ready = update_gtt_hot_streaks(&mut streaks, &[10, 30]);
        assert_eq!(ready, vec![10]);
        assert!(!streaks.contains_key(&20), "idle GTT texture must drop streak");
        assert_eq!(streaks.get(&30), Some(&1));

        // Emptying active set clears streaks cleanly.
        assert!(update_gtt_hot_streaks(&mut streaks, &[]).is_empty());
        assert!(streaks.is_empty());
    }

    #[test]
    fn stale_target_gate_requires_vram_pressure_and_gtt_headroom_503() {
        let budget = 6u64 << 30;
        let pct = (budget / 100) as i64;
        // Healthy 16 GiB / under-line GPU: never demotes stale targets.
        assert!(!can_demote_stale_targets(false, -100 << 20, -500 << 20, budget));
        // High VRAM pressure with comfortable GTT headroom: demotes.
        assert!(can_demote_stale_targets(true, -50 << 20, -3 * pct, budget));
        // Over VRAM line with comfortable GTT headroom: demotes.
        assert!(can_demote_stale_targets(false, 0, -3 * pct, budget));
        // GTT within 2% of its line: refuses demotion.
        assert!(!can_demote_stale_targets(true, 100 << 20, -pct, budget));
    }

    #[test]
    fn stale_target_selection_filters_idle_and_prefers_own_then_largest_503() {
        let items = [
            (1u64, 900u64, 64 << 20, true),  // idle 100f < 600f -> filtered out
            (2u64, 300u64, 16 << 20, false), // arena, 16 MiB
            (3u64, 200u64, 32 << 20, false), // arena, 32 MiB
            (4u64, 350u64, 32 << 20, true),  // own, 32 MiB
            (5u64, 400u64, 64 << 20, true),  // own, 64 MiB (exactly 600f idle)
            (6u64, 100u64, 32 << 20, true),  // own, 32 MiB, older than 4
        ];
        let picked = select_stale_target_candidates(1000, 600, items.into_iter());
        assert_eq!(picked, vec![5, 6, 4, 3, 2]);
    }

    #[test]
    fn gtt_target_destroy_clears_tracking_sets_503() {
        let mut life = crate::srclife::Life::default();
        life.gtt_targets.insert(42);
        life.gtt_target_touched.insert(42);
        life.target_destroyed(42);
        assert!(!life.gtt_targets.contains(&42));
        assert!(!life.gtt_target_touched.contains(&42));
    }

    #[test]
    fn shown_slots_reject_uav_and_unmapped_slots_503() {
        assert!(shown_slots_safe_for_relocation(&[], |_| false, |_| true));
        assert!(shown_slots_safe_for_relocation(&[1, 2], |_| true, |_| false));
        assert!(!shown_slots_safe_for_relocation(
            &[1, 2],
            |s| s == 1,
            |_| false
        ));
        assert!(!shown_slots_safe_for_relocation(
            &[1, 2],
            |_| true,
            |s| s == 2
        ));
    }
}

//! Warm VRAM <-> GTT texture tiering and shared GPU image relocation (`#503` Phase 4).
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
//! - **INVARIANT (#503):** Every relocated image is bound to a ready block (`b.ready <= completed`),
//!   registered with `arena.made(new_image, self.sync.serial + 1)` and the destination memory type
//!   (`unbound.with_mem_ty(dst_mem_ty)`), has `partial_min_lod` and `life.gtt` updated atomically
//!   with `res.images`, retries all bound slots, and retires the old image via `retire_image` only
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
}

#[cfg(test)]
mod tests {
    use super::{
        EvictAction, PROMOTE_MIN_STREAK, WARM_DEMOTE_MAX_IDLE_MS, WARM_DEMOTE_SWEEP_BUDGET,
        WARM_DEMOTE_SWEEP_MAX_IMAGES, classify_eviction, update_gtt_hot_streaks,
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
}

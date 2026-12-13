//! One-way lazy demotion of Phase 2 optimal-layout images to `VK_IMAGE_LAYOUT_GENERAL` (#313, O79).
//!
//! Under `VKB_OPT_LAYOUT=2` (`optlayout::mode()`), `ALLOW_RENDER_TARGET | ALLOW_UNORDERED_ACCESS`
//! color render targets are created with the canonical `SHADER_READ_ONLY_OPTIMAL` resting layout so
//! RADV keeps DCC. Many of them carry `ALLOW_UNORDERED_ACCESS` without *ever* binding a real UAV
//! view; those stay optimal for their whole life. The first real image UAV use — a storage
//! descriptor write (`slotwrite::write_slot`, `slotwrite_ext::commit_resolved_texture_slot`) or an
//! `UavPlan::Image` clear (`uavclear::plan_uav_image`, serial and `execpar` Stage 1) — calls
//! [`VulkanBackend::demote_opt_layout_on_uav`], which is idempotent and one-way:
//!
//! 1. flips `Img::opt_layout` `true -> false` (only the first call does work),
//! 2. removes the image from `res.opt_layout_images` and bumps `opt_layout_demoted_uav`,
//! 3. transitions `SHADER_READ_ONLY_OPTIMAL -> GENERAL` exactly once — after `end_pass` on the
//!    current command buffer, or on the setup stream (`Queue[0]`, ahead of the Execute) during
//!    pre-Execute slot reads. A demotion first requested while `execpar` Stage 1 plans a list is
//!    *deferred* (`SyncState::opt_demote_deferred`) so that list replays serially: earlier lists may
//!    already be taped against the optimal layout, and the setup stream would run before them.
//! 4. rebuilds the image's binding-0 descriptor blobs in `GENERAL`, immediately rewrites every shown
//!    SRV slot so the current Execute never reads a stale `SHADER_READ_ONLY_OPTIMAL` layout, queues
//!    those slots for a re-read (`uncache`/`retry_slots`), and bumps `tex_epoch` so `ViewBlobCache`
//!    drops cached optimal blobs.
//!
//! INVARIANT (#313): demotion is **only** for `mode == 2`. Phase 3 (`mode == 3`) keeps every
//! eligible image optimal for its whole life and emits stateless per-barrier
//! `SHADER_READ_ONLY_OPTIMAL <-> GENERAL` transitions instead (`optlayout::uav_transition`,
//! `backend_ops.rs`, `live/execworker.rs`), so this entry point is a no-op in mode 3 (and in modes
//! 0/1, where no UAV-capable image is `opt_layout`).
//!
//! Ownership & Threading: `&mut VulkanBackend` on the single-threaded `vkback-live` renderer thread
//! only (serial replay, slot reads, and `execpar` Stage 1). Never called from an `execworker`
//! thread; workers only ever resolve views that already exist, so an image with a UAV view has
//! already been demoted when they look at it (mode 2).

use crate::*;
use ash::vk::Handle;

impl VulkanBackend {
    /// Demotes `res_id`'s image from the canonical `SHADER_READ_ONLY_OPTIMAL` resting layout to
    /// `VK_IMAGE_LAYOUT_GENERAL` the first time a real UAV bind or UAV clear uses it (`#313`).
    ///
    /// No-op for unknown resources, already-demoted images, and images that were never eligible
    /// (`opt_layout == false`). Safe to call from any slot-write/clear-planning site: the layout
    /// barrier is emitted on the current command buffer (after `end_pass`) or on the setup stream,
    /// never in the middle of an open dynamic render pass.
    pub(crate) fn demote_opt_layout_on_uav(&mut self, res_id: u64) {
        // INVARIANT (#313): only Phase 2 demotes permanently. Mode 0/1 never make a UAV-capable
        // image optimal; mode 3 keeps it optimal and relies on the caller's D3D12 barrier to emit a
        // stateless `SHADER_READ_ONLY_OPTIMAL <-> GENERAL` transition (backend_ops/execworker).
        if crate::optlayout::mode() != 2 || res_id == 0 {
            return;
        }
        let Some(&img) = self.res.images.get(&res_id) else {
            return;
        };
        if !img.opt_layout {
            return;
        }
        // INVARIANT (#313): during `execpar` Stage 1 no command buffer is open yet, and earlier
        // lists in this Execute may already be taped against the optimal layout. A setup-stream
        // barrier would run *before* all of them, so defer instead: the caller replays this list
        // serially, where `sync.cb` is `Some` and the barrier is recorded in Execute order.
        if self.sync.stage1_preparing {
            self.sync.opt_demote_deferred = true;
            return;
        }
        let image = img.image;
        let Some(entry) = self.res.images.get_mut(&res_id) else {
            return;
        };
        if !crate::optlayout::demote_once(&mut entry.opt_layout) {
            return;
        }
        self.res.opt_layout_images.remove(&image);
        self.res.opt_layout_demoted_uav += 1;

        // INVARIANT (#313): flush any queued `UNDEFINED -> SHADER_READ_ONLY_OPTIMAL` setup
        // transition for this image first, so the one-way barrier below can never be recorded in
        // the setup command buffer *before* the image's initial transition.
        if let Err(e) = self.flush_pending_img_barriers() {
            self.note("opt_layout demotion: pending image setup flush failed", || e);
        }
        let bar = crate::optlayout::to_general_demote(image);
        // INVARIANT (#313): never emit an image barrier inside an open dynamic render pass. On the
        // serial path `end_pass` returns the bound color targets to SHADER_READ_ONLY_OPTIMAL first,
        // which is exactly the barrier's `old_layout`. With no command buffer open (pre-Execute slot
        // reads, before any list of this Execute is planned) the setup stream runs ahead of it.
        if let Some(cb) = self.sync.cb {
            self.end_pass(cb);
            unsafe {
                let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&bar));
                self.vk.cmd_pipeline_barrier2(cb, &dep);
            }
        } else {
            let _ = self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
                let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&bar));
                d.dev.cmd_pipeline_barrier2(cb, &dep);
            });
        }
        self.sync.dirty = true;

        // INVARIANT (#313): every sampled view of the image must advertise `GENERAL` from now on.
        // Drop `opt_layout_views` membership and the cached optimal blobs, then rebuild in GENERAL.
        let mut views: Vec<u64> = Vec::new();
        if let Some(keys) = self.res.views_of.get(&image) {
            views.reserve(keys.len());
            for k in keys {
                if let Some(v) = self.res.views.get(k) {
                    views.push(v.as_raw());
                }
            }
        }
        for &raw in &views {
            self.res.opt_layout_views.remove(&raw);
            self.desc.img_blobs.remove(&(0, raw));
        }

        // Slots currently showing this image as an SRV: rewrite their descriptor immediately so a
        // draw in the current Execute reads `VK_IMAGE_LAYOUT_GENERAL`, not a stale
        // `SHADER_READ_ONLY_OPTIMAL` layout (a mismatch RADV validates/faults on).
        if self.res.shown.1.contains_key(&image.as_raw()) {
            let mut rewrites: Vec<(u32, u64)> = Vec::new();
            for (idx, &rid) in self.res.slot_img.iter().enumerate() {
                if rid != res_id {
                    continue;
                }
                let idx = idx as u32;
                if self.desc.uav_image_slots.contains(idx) {
                    continue; // a storage descriptor already binds GENERAL
                }
                let view = self.desc.slot_view.get(&idx).copied().or_else(|| {
                    // Registry miss (e.g. a slot written by an older path): a single sampled view
                    // of the image is unambiguous, so use it rather than leave a stale layout.
                    (views.len() == 1).then_some(views[0])
                });
                if let Some(view) = view {
                    rewrites.push((idx, view));
                }
            }
            for (idx, raw) in rewrites {
                let view = vk::ImageView::from_raw(raw);
                self.desc.img_blobs.remove(&(0, raw));
                let blob = self.img_blob(0, view);
                self.queue_desc(0, idx, &blob);
                if let Some(addr) = self.slot_addr_of(idx) {
                    self.desc.uncache.push(addr);
                    self.desc.retry_slots.push(addr);
                }
            }
        }
        // INVARIANT (#313): parallel `ViewBlobCache` (Stage C) must drop cached optimal blobs.
        self.bump_tex_epoch();
    }
}

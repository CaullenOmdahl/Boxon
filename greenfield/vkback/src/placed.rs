//! Placed textures (views of title memory without a resource object): which ones are stale when a
//! new one is made, the levels each is filled from, and the GPU-written texture a view placed over
//! it shows. Mirrors boxon-gpu-vk's `descriptor::host::Spans` and `resource::placed_bytes_from`.
//!
//! Also the `index_slots` pacing of placed-image creation (#210, #233): which texture the
//! per-present budget (counters in `texwatch.rs`) refuses, and the queue of slots written again
//! later. That queue is four O(1) FIFO priority buckets (#283, [`PacedBucket`]) drained strictly
//! `Urgent -> High -> Normal -> Low`, with `TexWatch::paced_set` naming each slot's live bucket.
//! Renderer thread only, on `&mut VulkanBackend`.

use crate::{fmt, ResourceDesc, VulkanBackend, GPU_FILLED, GPU_UNFILLED};
use frame::backend::Backend;
use ash::vk;

/// The first bytes of a placed texture that are its own (boxon-gpu-vk `HEAD`).
const HEAD: u64 = 4096;

/// Whether one of two placed spans starts inside the other's head: its first [`HEAD`] bytes, or all
/// of it where it is shorter than that. The title packs its smallest textures back to back (colour
/// tables of 256 bytes, sixteen to a 4 KiB block): they start well within [`HEAD`] of one another
/// and share no byte, so none of them makes another stale. Port of boxon-gpu-vk `heads_meet`
/// (71add4c99, CristianCiubancan; descriptor/host.rs `Spans::note` under `Rule::Start`).
fn heads_meet(a: u64, a_end: u64, b: u64, b_end: u64) -> bool {
    let (low, low_end, high) = if a <= b { (a, a_end, b) } else { (b, b_end, a) };
    high < low.saturating_add(HEAD.min(low_end.saturating_sub(low)))
}

/// Computes the starting mip level `tf > req_first` of a `<= 128x128` (`<= 64 KiB` packed tail)
/// fallback chain for a non-target 2D single-layer placed texture when full-chain creation is
/// budget-paced (#210). Returns `None` when `rd` is already `<= 128x128` or has no lower mip tail.
#[inline]
pub(crate) fn tail_mip_first(rd: &ResourceDesc, req_first: u32) -> Option<u32> {
    if rd.dimension != 3 || (rd.flags & 7) != 0 || rd.depth_or_array > 1 || rd.samples > 1 {
        return None;
    }
    let mips = rd.mip_levels();
    if mips <= 1 || (rd.width <= 128 && rd.height <= 128) {
        return None;
    }
    let mut tf = req_first;
    while tf + 1 < mips && ((rd.width >> tf) > 128 || (rd.height >> tf) > 128) {
        tf += 1;
    }
    (tf > req_first && tf < mips).then_some(tf)
}

/// Returns `true` when `rd` fits inside a single `64 KiB` packed tail (`<= 128x128`, 1 layer) and
/// should never be deferred to null/pacing by `index_slots` (#210).
#[inline]
pub(crate) fn is_packed_tail_sized(rd: &ResourceDesc) -> bool {
    rd.dimension == 3
        && (rd.flags & 7) == 0
        && rd.depth_or_array <= 1
        && rd.samples <= 1
        && rd.width <= 128
        && rd.height <= 128
}

/// Texel or block bytes of `rd` over all mips and layers (1D lookup tables included), counted up
/// to the first mip that takes the sum past `cap` (that partial sum, `> cap`, is returned then).
/// `None` for what has no such size: targets, MSAA, 3D-less dimensions and unknown formats.
fn placed_bytes_upto(rd: &ResourceDesc, cap: u64) -> Option<u64> {
    if !matches!(rd.dimension, 2..=4) || (rd.flags & 7) != 0 || rd.samples > 1 {
        return None;
    }
    let (format, unit) = fmt::dxgi(rd.format, false)?;
    let block = if fmt::is_bc(format) { 4 } else { 1 };
    let level = |size: u64, mip: u32| size.checked_shr(mip).unwrap_or(0).max(1);
    let mut bytes = 0u64;
    for mip in 0..rd.mip_levels().min(64) {
        let width = level(rd.width, mip).div_ceil(block);
        let height = if rd.dimension == 2 { 1 } else { level(u64::from(rd.height), mip).div_ceil(block) };
        let deep = match rd.dimension {
            4 => level(u64::from(rd.depth_or_array), mip),
            _ => u64::from(rd.depth_or_array.max(1)),
        };
        bytes = bytes.saturating_add(width.saturating_mul(height).saturating_mul(deep).saturating_mul(u64::from(unit)));
        if bytes > cap {
            break;
        }
    }
    Some(bytes)
}

/// Whether `rd` is a texture of at most `TINY_PLACED_MAX_BYTES` over all mips and layers, 1D
/// lookup tables included (#233). Targets, MSAA and unknown formats are not.
pub(crate) fn is_tiny_placed(rd: &ResourceDesc) -> bool {
    let cap = crate::texwatch::TINY_PLACED_MAX_BYTES;
    placed_bytes_upto(rd, cap).is_some_and(|bytes| bytes <= cap)
}

/// Priority bucket of a paced placed-texture fill, drained strictly `Urgent -> High -> Normal ->
/// Low` by [`drain_paced_slots`] (#283). The discriminant is the index into `TexWatch::paced_buckets`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PacedBucket {
    /// An active-draw slot with no previous image and no tail-mip fallback: would bind null.
    Urgent = 0,
    /// An active-draw slot already showing a previous image or a `<= 128x128` tail-mip fallback.
    High = 1,
    /// A non-active-draw texture of at most `PACED_NORMAL_MAX_BYTES`, which details quickly.
    Normal = 2,
    /// A non-active-draw larger speculative texture (mip-0 upgrades and the like).
    Low = 3,
}

/// The [`PacedBucket`] of a slot being paced (#283, #486). `active`: the slot lies in a root-table
/// window the current `Execute` binds; `shows_something`: it keeps a previous image, a resident
/// lower-mip image or a tail-mip fallback, so waiting does not bind null; `rd`: the texture it will
/// show; `hot`: whether `HotAssets` marks this recurring texture as high-frequency (`#486`).
// INVARIANT (#283, #486): only an active-draw slot is ever `Urgent`/`High`; inactive hot large
// textures promote from `Low` to `Normal` (never `Urgent`/`High`), so active draws always drain
// strictly first.
pub(crate) fn paced_bucket_for(active: bool, shows_something: bool, rd: &ResourceDesc, hot: bool) -> PacedBucket {
    match (active, shows_something) {
        (true, false) => PacedBucket::Urgent,
        (true, true) => PacedBucket::High,
        (false, _) => {
            if hot {
                return PacedBucket::Normal;
            }
            match placed_bytes_upto(rd, crate::texwatch::PACED_NORMAL_MAX_BYTES) {
                Some(bytes) if bytes <= crate::texwatch::PACED_NORMAL_MAX_BYTES => PacedBucket::Normal,
                _ => PacedBucket::Low,
            }
        }
    }
}

/// Cold-asset shorthand for [`paced_bucket_for`] (#283).
#[cfg(test)]
pub(crate) fn paced_bucket(active: bool, shows_something: bool, rd: &ResourceDesc) -> PacedBucket {
    paced_bucket_for(active, shows_something, rd, false)
}

/// Whether a budget-refused SRV from level `first` gets a tail-mip fallback image instead of being
/// paced (#210): the slot has no ready previous SRV, the present may still make fallbacks
/// (`can_make`) and `rd` has a tail. Shared by the full write and its repeat (#233).
pub(crate) fn tail_fallback_first(rd: &ResourceDesc, first: u32, has_valid_prev: bool, can_make: bool) -> Option<u32> {
    (!has_valid_prev && can_make).then(|| tail_mip_first(rd, first)).flatten()
}

/// Read-only `alias_at` check shared between `VulkanBackend::alias_at` and parallel slot prep (#168).
#[inline]
pub(crate) fn alias_at_ro(
    targets_at: &std::collections::BTreeMap<u64, u64>,
    images: &crate::HashMap<u64, crate::Img>,
    address: u64,
    rd: &ResourceDesc,
) -> Option<u64> {
    if rd.flags & 7 != 0 {
        return None;
    }
    let &id = targets_at.get(&address)?;
    let t = images.get(&id)?;
    let (rd_fmt, bpp) = fmt::dxgi(rd.format, false)?;
    // Non-typeless non-UAV color render targets carry a DCC-compatible `VkImageFormatListCreateInfo`
    // (`[t.fmt, srgb_or_linear_twin]`), so cross-family format reinterpretations must not alias onto them (#196).
    let fmt_ok = (t.desc.flags & 4 != 0)
        || (t.desc.flags & 1 == 0)
        || fmt::is_typeless_dxgi(t.desc.format)
        || (!fmt::is_typeless_dxgi(rd.format) && fmt::dcc_view_compatible(t.fmt, rd_fmt));
    let same = fmt_ok
        && t.desc.width == rd.width
        && t.desc.height == rd.height
        && t.desc.depth_or_array == rd.depth_or_array
        && t.desc.mip_levels() == rd.mip_levels()
        && t.desc.dimension == rd.dimension
        && t.bpp == bpp
        && !t.depth;
    same.then_some(id)
}

impl VulkanBackend {
    /// The texture the GPU writes at `address` that a view placed there with description `rd`
    /// shows: same size, levels and layers, texels of the same width (boxon-gpu-vk `alias_of`).
    pub(crate) fn alias_at(&self, address: u64, rd: &ResourceDesc) -> Option<u64> {
        alias_at_ro(&self.res.targets_at, &self.res.images, address, rd)
    }

    /// The provider's key of texture `id`: its placed key, else its object.
    pub(crate) fn tex_key_of(&self, id: u64) -> frame::texture::TexKey {
        match self.res.placed_keys.get(&id) {
            Some(&(address, desc)) => frame::texture::TexKey::Placed { address, desc },
            None => frame::texture::TexKey::Object(id),
        }
    }

    /// A placed texture `id` was made at `address`: the placed textures it cannot be there with are
    /// stale, their slots null and their images retired. As boxon-gpu-vk's `Spans::note` under its
    /// default `Rule::Start` (descriptor/host.rs:663, 600-630): only those that start within the 4 KiB
    /// block of the smallest levels (`HEAD`) around `address`, at the same address only with another
    /// length. A texture whose larger levels the title never loaded has the next texture where they
    /// would be; overlap at full size says nothing. The overlap rule (vkback before 2026-11-27, the
    /// D3D12 path's before its run 188) made neighbours retire each other at every view write: t5 had
    /// 131,415 supersedes and ~8,000 refills per 5 s in a still room.
    ///
    /// The superseded texture's slots (`heap`: the start of the heap being written) are nulled and
    /// handed to Live (`superseded`), which takes their words out of its cache and remembers them:
    /// as boxon-gpu-vk's `unmake` (descriptor/host.rs:2456-2472: `quick_is(index, 0)`,
    /// `made.set(index, 0)`), after which the next `mirror` of the same record makes the slot
    /// again. With its guard: there, a record read at the heap sync (not by a draw) only waits for
    /// its texture's first use (`waiting_texture`, host.rs:3196-3204), a draw's table read makes it
    /// at once (`for_draw`). So Live writes such a slot again when a list reads the same words,
    /// not when they come with an Execute's index slots (`Live::stale_words`): made at the index
    /// slots, the stale record of a slot ring would supersede the texture that replaced it at
    /// every sync of its page (the ping-pong of t5 above). Until 2026-11-28 the words stayed
    /// cached and the slot null for as long as the title wrote the same words (audit A2: a
    /// texture streamed out and in again at its old place with its old description).
    pub(crate) fn supersede_placed(&mut self, id: u64, address: u64, desc: [u32; 14]) {
        // Address 0 is no memory: textures "placed" there replace nothing (boxon-gpu-vk keeps one
        // resource per description at 0, `resource::texture_at`). By the start rule they all went
        // stale at each other's creation, targets included (t5: 31,175 images made at 0).
        if address == 0 {
            self.res.placed_keys.insert(id, (address, desc));
            self.bump_tex_epoch();
            return;
        }
        let Some(len) = self
            .res
            .fill_info
            .get(&id)
            .and_then(|info| info.tiled_bytes)
            .or_else(|| self.res.tex.as_mut().and_then(|p| p(&frame::texture::TexKey::Placed { address, desc })).and_then(|(i, _)| i.tiled_bytes))
        else {
            return;
        };
        let end = address + len.max(1);
        let gone: Vec<u64> = self
            .res
            .placed_at
            .range((address.saturating_sub(HEAD - 1), 0)..(address.saturating_add(HEAD), 0))
            .filter(|&(&(at, other), &e)| other != id && !(at == address && e == end) && heads_meet(at, e, address, end))
            .map(|(&(_, other), _)| other)
            .collect();
        for old in gone {
            let keep_until_rewritten = self.res.images.contains_key(&old);
            let slots: Vec<u32> = self.res.img_slots.remove(&old).unwrap_or_default().into_iter().filter(|&s| self.res.slot_img.get(s as usize) == Some(&old)).collect();
            self.count_remade(crate::remade::Why::Supersede, slots.len());
            for s in slots {
                self.slot_set(s, None);
                if !keep_until_rewritten {
                    self.write_null_slot(s);
                }
                if let Some(at) = self.slot_addr_of(s) {
                    self.desc.superseded.push(at);
                }
            }
            if let Some(key) = self.res.placed_keys.remove(&old) {
                self.res.placed_ids.remove(&key);
                self.res.placed_at.remove(&(key.0, old));
            }
            self.res.hot_assets.remove_id(old);
            self.destroy_object(old);
            self.res.placed_gone += 1;
        }
        self.res.placed_at.insert((address, id), end);
        self.res.placed_keys.insert(id, (address, desc));
        self.bump_tex_epoch();
    }

    /// Slot `index`'s descriptor shows `image` now (None: no image).
    pub(crate) fn show_image(&mut self, index: u32, image: Option<vk::Image>) {
        use vk::Handle;
        let i = index as usize;
        // Bind log (device-loss study): which serials were in flight when a slot came to show an
        // image made while earlier batches may run, on the clock of the address-binding report
        // (devlost-3, H1 vs H2). Only those: a line for every slot write (~560k/s) cost the renderer
        // 4.1 of every 5 s (devlost3 d1/h2 against v1).
        if umem::bindlog_on() && image.is_some_and(|m| self.res.arena.is_fresh(m)) {
            let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
            umem::bindlog_line(format_args!("slot {index} img={:#x} serial={} done={done}", image.map_or(0, |m| m.as_raw()), self.sync.serial));
        }
        let new_raw = image.map_or(0, |m| m.as_raw());
        let old_raw = self.res.shown.0.get(i).copied().unwrap_or(0);
        if old_raw == new_raw {
            if new_raw != 0 {
                self.desc.image_slots.insert(index);
            }
            return;
        }
        if self.res.shown.0.len() <= i {
            self.res.shown.0.resize(i + 1, 0);
        }
        self.res.shown.0[i] = new_raw;
        if old_raw != 0
            && let Some(n) = self.res.shown.1.get_mut(&old_raw) {
                *n -= 1;
                if *n == 0 {
                    self.res.shown.1.remove(&old_raw);
                    // The last slot of an image kept for its slots (`retire_image`) shows something else.
                    if let Some((views, img)) = self.res.kept_shown.remove(&old_raw) {
                        let ep = self.retire_epoch(); self.res.retired.push((ep, views, Some(img)));
                    }
                }
            }
        if image.is_some() {
            self.desc.image_slots.insert(index);
            *self.res.shown.1.entry(new_raw).or_insert(0) += 1;
        }
    }

    /// Applies refcount/residency deltas produced by parallel `FastCommit` `FastOp::TexTransition`
    /// transient texture commits whose `shown.0[idx]`, `slot_img[idx]`, `image_slots`, and `non_null_slots`
    /// were already updated across worker shards (#168).
    pub(crate) fn apply_fast_tex_deltas(&mut self, img_deltas: &[(u64, u64)], res_deltas: &[(u64, u64, u32)]) {
        for &(old_raw, new_raw) in img_deltas {
            if old_raw != 0
                && let Some(n) = self.res.shown.1.get_mut(&old_raw) {
                    *n -= 1;
                    if *n == 0 {
                        self.res.shown.1.remove(&old_raw);
                        if let Some((views, img)) = self.res.kept_shown.remove(&old_raw) {
                            let ep = self.retire_epoch(); self.res.retired.push((ep, views, Some(img)));
                        }
                    }
                }
            if new_raw != 0 {
                *self.res.shown.1.entry(new_raw).or_insert(0) += 1;
            }
        }
        for &(old_res, new_res, index) in res_deltas {
            if old_res != 0
                && let Some(n) = self.res.naming.get_mut(&old_res) {
                    *n = n.saturating_sub(1);
                    if *n == 0 {
                        self.res.naming.remove(&old_res);
                        self.res.unnamed.insert(old_res, (std::time::Instant::now(), self.res.frame_no));
                    }
                }
            if new_res != 0 {
                let n = self.res.naming.entry(new_res).or_insert(0);
                *n += 1;
                let naming = *n as usize;
                let slots = self.res.img_slots.entry(new_res).or_default();
                slots.push(index);
                if slots.len() > 2 * naming + 16 {
                    let img = &self.res.slot_img;
                    slots.retain(|&s| img.get(s as usize) == Some(&new_res));
                    slots.sort_unstable();
                    slots.dedup();
                }
                if *n == 1 && !self.res.unnamed.is_empty() {
                    self.res.unnamed.remove(&new_res);
                }
                if !self.desc.twins.is_empty() && self.has_twin(new_res) {
                    self.desc.read_hooks.insert(index);
                }
                if !self.res.texw.deferred.is_empty() {
                    let _ = self.res.texw.wake_deferred(new_res);
                }
                self.res.hot_assets.record_activation(new_res, self.res.frame_no);
            }
        }
    }

    /// Image `img` and its `views` go once the GPU is past them, but not while a slot's descriptor
    /// still shows it (`why` counts those): it is kept until the last such slot is written again
    /// (`show_image`). As boxon-gpu-vk, where a host slot holds a reference to the resource it views
    /// (descriptor/host.rs:2836 `keep`, released by the next write or `unmake`), so a destroyed or
    /// superseded resource lives on behind the slots that still show it. Freed at once, those slots
    /// read freed arena memory that may hold another texture by then (t10/t11: 19-47 images, 66-126
    /// slots, outside `img_slots`). Callers null the slots they know of first, as `unmake` does.
    pub(crate) fn retire_image(&mut self, img: crate::Img, views: Vec<vk::ImageView>, why: &'static str) {
        use vk::Handle;
        self.res.opt_layout_images.remove(&img.image);
        // INVARIANT (#313): a retired image can no longer be named by a D3D12 barrier. Drop its
        // mode 3 transition record (keyed by resource id) so a recycled `VkImage` handle can never
        // be transitioned on behalf of a dead resource.
        if !self.res.opt_images.is_empty() {
            self.res.opt_images.retain(|_, o| o.image != img.image);
        }
        let raw = img.image.as_raw();
        if let Some(&n) = self.res.shown.1.get(&raw) {
            self.note(why, || format!("{n} slots; kept until they are written again"));
            self.res.kept_shown.insert(raw, (views, img));
            return;
        }
        // Recorded and not yet submitted work goes with the next serial at the latest.
        let ep = self.retire_epoch(); self.res.retired.push((ep, views, Some(img)));
    }

    /// #149: Sweeps stale descriptor slots that still show destroyed images pinned in
    /// `self.kept_shown`, rewriting each stale host slot to null so the image transitions
    /// into `self.retired` (`self.serial + 1`) instead of leaking VRAM across resets.
    pub(crate) fn sweep_kept_shown(&mut self) -> (usize, u64) {
        if self.res.kept_shown.is_empty() {
            return (0, 0);
        }
        let stale: Vec<u32> = self
            .res
            .shown
            .0
            .iter()
            .enumerate()
            .filter_map(|(slot, &raw)| (raw != 0 && self.res.kept_shown.contains_key(&raw)).then_some(slot as u32))
            .collect();
        if stale.is_empty() {
            return (0, 0);
        }
        let before = self.res.kept_shown.len();
        for slot in &stale {
            self.write_null_slot(*slot);
            if let Some(at) = self.slot_addr_of(*slot) {
                self.desc.uncache.push(at);
            }
        }
        let freed_imgs = before.saturating_sub(self.res.kept_shown.len());
        if freed_imgs > 0 {
            self.note("kept_shown swept (stale slots nulled)", || {
                format!("{} slots, {} images retired", stale.len(), freed_imgs)
            });
        }
        (stale.len(), freed_imgs as u64)
    }

    /// A view of placed texture `id` starts at level `first`: the levels it is filled and watched
    /// from (`held_from`, `TextureInfo::hold_from`) go down to it if they started higher, and an
    /// image made already is filled again with them. `filled`: a texture filled from title memory
    /// (not one the GPU writes). As boxon-gpu-vk: a host copy with more levels replaces the one a
    /// view starting lower cannot use (resource.rs `REPLACED`, texture.rs:1877 `read_from`).
    /// `index`, `v_addr`: the slot index and virtual slot address being written.
    pub(crate) fn hold_lower(&mut self, id: u64, first: u32, filled: bool, index: u32, v_addr: u64) {
        if !filled || (first == 0 && self.res.held_from.is_empty()) {
            return;
        }
        let exists = self.res.images.contains_key(&id);
        match self.res.held_from.get(&id).copied() {
            None if !exists && !self.res.lazy.contains_key(&id) => {
                if first > 0 {
                    self.res.held_from.insert(id, first);
                    self.bump_tex_epoch();
                }
            }
            Some(h) if first < h => {
                // INVARIANT (#210): When speculative `index_slots` placed-image creation is over
                // its per-present budget (including active-root bonus headroom) and a lower-mip
                // placed image is already resident, preserve `held_from`, keep `self.images[&id]`
                // alive, and leave its existing slots bound; queue `v_addr` into `paced_slots` and
                // `uncache` so it upgrades once budget allows.
                let over = self.desc.index_slots && self.live;
                let resident = self.res.images.get(&id).map(|i| i.desc);
                if over && let Some(d) = resident.filter(|d| self.index_placed_over_budget_rd(d, v_addr)) {
                    // The resident lower-mip image stays bound, so the slot shows something (#283).
                    self.index_placed_pace(v_addr, id, &d, true);
                    self.desc.uncache.push(v_addr);
                    return;
                }
                if first == 0 {
                    self.res.held_from.remove(&id);
                } else {
                    self.res.held_from.insert(id, first);
                }
                self.bump_tex_epoch();
                let (Some(img), Some(&(k, state))) = (self.res.images.get(&id).copied(), self.res.tex_keys.get(&id)) else { return };
                if state != GPU_FILLED && state != GPU_UNFILLED {
                    return;
                }
                let want = self.res.tex.as_mut().and_then(|p| p(&k)).map_or(0, |(info, _)| info.base_level(first));
                if want < img.base {
                    // The image lacks levels this view reads: it goes, and the caller makes one with
                    // them (boxon-gpu-vk replaces a host copy by one with more levels, resource.rs
                    // `REPLACED`). Its other slots read null until written again from title memory
                    // at the next Execute (`retry_slots`), by the heap being written now: slots of
                    // one texture in another heap stay null until the title writes them with other
                    // words (their words stay cached: which heap a slot index of the shared index
                    // space belongs to is not kept, audit A6; one shader-visible view heap at a
                    // time is the unproven assumption there).
                    let slots: Vec<u32> = self.res.img_slots.remove(&id).unwrap_or_default().into_iter().filter(|&s| s != index && self.res.slot_img.get(s as usize) == Some(&id)).collect();
                    self.count_remade(crate::remade::Why::Level, slots.len());
                    for s in slots {
                        self.slot_set(s, None);
                        self.write_null_slot(s);
                        if let Some(at) = self.slot_addr_of(s) {
                            self.desc.uncache.push(at);
                            self.desc.retry_slots.push(at);
                        }
                    }
                    self.res.images.remove(&id);
                    let views = self.take_views(img.image);
                    self.retire_image(img, views, "image replaced by one with more levels while descriptors show it");
                    self.bump_tex_epoch();
                    self.res.texw.remove(id);
                    self.res.texw.publish();
                    self.res.tex_keys.remove(&id);
                    self.res.fill_info.remove(&id);
                    self.res.base_replaced += 1;
                    return;
                }
                if state == GPU_UNFILLED {
                    // Already deferred as GPU_UNFILLED and image covers `first`; `held_from` now
                    // holds `first` so the pending fill in `refresh_dirty` will start there.
                    return;
                }
                self.res.texw.remove(id);
                self.res.tex_keys.remove(&id);
                self.res.fill_info.remove(&id);
                if let Err(e) = self.upload(id, &img, Some(k)) {
                    self.note("texture fill of more levels failed", || e);
                }
                if !self.tex_filled(id) {
                    // Not all of the levels are readable: back to what it held, which stays right.
                    // (A refusal for now left it watched for a retry of the lower levels; the fill
                    // below, of the levels it held, takes the watch over again. The lower levels are
                    // then filled only when a view that starts lower is written anew: open.)
                    self.note("texture fill of more levels refused (kept the levels it holds)", || format!("{id:#x} from {first} (held from {h})"));
                    self.res.held_from.insert(id, h);
                    self.bump_tex_epoch();
                    self.res.texw.remove(id);
                    self.res.tex_keys.remove(&id);
                    if let Err(e) = self.upload(id, &img, Some(k)) {
                        self.note("texture fill of the levels it held failed", || e);
                    }
                }
                self.res.held_refills += 1;
            }
            _ => {}
        }
    }

    /// Whether speculative `index_slots` placed-image creation has reached its per-present budget
    /// (`>= 256` images or `>= 4 ms` in `self.frame_no`).
    pub(crate) fn index_placed_over_budget(&mut self) -> bool {
        self.res.texw.index_placed_over_budget(self.res.frame_no)
    }

    /// Whether `rd`'s creation for slot `addr` is over this present's budget: active-draw
    /// root-table slots have headroom (#210), tiny textures answer to the time budget only (#233).
    pub(crate) fn index_placed_over_budget_rd(&mut self, rd: &ResourceDesc, addr: u64) -> bool {
        if is_tiny_placed(rd) {
            self.res.texw.index_placed_over_time_budget_for(self.res.frame_no, addr)
        } else {
            self.res.texw.index_placed_over_budget_for(self.res.frame_no, addr)
        }
    }

    /// Whether an `index_slots` write of slot `addr` must not make `rd` now: over budget, and
    /// neither a target nor a `<= 128x128` packed tail, which are never deferred (#210).
    // INVARIANT (#233): tiny textures answer to time budget only; packed tails are never deferred;
    // per-slot pacing queue keyed by slot addr is not the texture-identity dedup map.
    pub(crate) fn index_placed_defers(&mut self, rd: &ResourceDesc, addr: u64) -> bool {
        (rd.flags & 7) == 0 && !is_packed_tail_sized(rd) && self.index_placed_over_budget_rd(rd, addr)
    }

    /// Updates sorted, merged `[table, table + ROOT_TABLE_PRIORITY_WINDOW)` ranges for the current
    /// `Execute` so active-draw placed textures take priority over speculative heap writes (#210).
    pub(crate) fn set_active_root_tables(&mut self, tables: &[u64]) {
        self.res.texw.active_root_ranges.clear();
        if tables.is_empty() {
            return;
        }
        let win = crate::texwatch::ROOT_TABLE_PRIORITY_WINDOW;
        self.res.texw.active_root_ranges.reserve(tables.len());
        for &t in tables {
            if t != 0 {
                self.res.texw.active_root_ranges.push((t, t.saturating_add(win)));
            }
        }
        self.res.texw.active_root_ranges.sort_unstable_by_key(|r| r.0);
        let mut out = 0usize;
        for i in 0..self.res.texw.active_root_ranges.len() {
            let cur = self.res.texw.active_root_ranges[i];
            if out > 0 && cur.0 <= self.res.texw.active_root_ranges[out - 1].1 {
                self.res.texw.active_root_ranges[out - 1].1 =
                    self.res.texw.active_root_ranges[out - 1].1.max(cur.1);
            } else {
                self.res.texw.active_root_ranges[out] = cur;
                out += 1;
            }
        }
        self.res.texw.active_root_ranges.truncate(out);
    }

    /// Pre-creates and queues GPU detile for a newly registered placed texture SRV on `ViewEntry`
    /// arrival ahead of `ExecuteCommandLists`, bounded to `64` images / `1.5 ms` per present (#210).
    pub(crate) fn prewarm_placed_entry(&mut self, r: &[u32; 14], d: &[u32; 16], allow: bool) {
        if !allow || !self.live || (r[12] & 7) != 0 || !self.res.texw.prewarm_under_budget(self.res.frame_no) {
            return;
        }
        let address = u64::from(d[10]) | (u64::from(d[11]) << 32);
        if address == 0 || self.res.targets_at.contains_key(&address) {
            return;
        }
        let mut key_words = *r;
        key_words[1] = 0;
        key_words[13] = 0;
        if let Some(&existing_id) = self.res.placed_ids.get(&(address, key_words))
            && (self.res.images.contains_key(&existing_id) || self.res.lazy.contains_key(&existing_id))
        {
            return;
        }
        let mut b = [0u8; 56];
        for (i, w) in key_words.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let Some(rd) = ResourceDesc::parse(&b) else { return };
        if rd.is_buffer() || (rd.flags & 7) != 0 || !matches!(rd.dimension, 2..=4) {
            return;
        }
        let prev_gtt = self.res.life.next_in_gtt;
        let place = self.texture_place();
        if place == crate::srclife::Place::None {
            self.res.life.next_in_gtt = prev_gtt;
            return;
        }
        let next = 0x8000_0000_0000_0000u64 | self.res.placed_next;
        let id = *self.res.placed_ids.entry((address, key_words)).or_insert(next);
        if id == next {
            self.res.placed_next += 1;
        }
        if self.lazy_source_gone(id) {
            self.res.life.next_in_gtt = prev_gtt;
            return;
        }
        let first = if d[1] == 4 { d[4].min(15) } else { 0 };
        if first > 0 && !self.res.held_from.contains_key(&id) {
            self.res.held_from.insert(id, first);
            self.bump_tex_epoch();
        }
        let t0 = crate::tick::Tick::now();
        if let Ok(img) = self.make_image(&rd, id, Some(frame::texture::TexKey::Placed { address, desc: key_words })) {
            let us = t0.elapsed().as_micros() as u64;
            self.res.texw.prewarm_record(self.res.frame_no, us);
            self.pf("be:  prewarm placed image on ViewEntry", t0);
            self.res.images.insert(id, img);
            self.bump_tex_epoch();
            self.res.unnamed.insert(id, (std::time::Instant::now(), self.res.frame_no));
            self.supersede_placed(id, address, key_words);
        }
    }

    /// Records one speculative `index_slots` creation of `rd` taking `us` microseconds in the
    /// current `self.frame_no`.
    pub(crate) fn index_placed_record(&mut self, rd: &ResourceDesc, us: u64) {
        // INVARIANT (#233): tiny textures must not use up the count the large ones are paced by.
        if is_tiny_placed(rd) {
            self.res.texw.index_placed_record_tiny(self.res.frame_no, us);
        } else {
            self.res.texw.index_placed_record(self.res.frame_no, us);
        }
    }

    /// Queues a paced speculative placed-image slot for uncache + retry on a later `Present`, in
    /// the [`PacedBucket`] its current state ranks (#283, #486). `id`: placed texture id; `rd`: the
    /// texture it will show; `shows_something`: waiting for the fill leaves a previous image or
    /// fallback bound (not null).
    pub(crate) fn index_placed_pace(&mut self, addr: u64, id: u64, rd: &ResourceDesc, shows_something: bool) {
        let hot = self.res.hot_assets.is_hot(id);
        if hot {
            self.res.hot_assets.hot_promotions += 1;
        }
        let bucket = paced_bucket_for(self.res.texw.is_active_root_addr(addr), shows_something, rd, hot);
        pace_placed_slot_hot(&mut self.res.texw, addr, bucket, hot);
    }

    /// Drains up to the remaining present budget of paced placed-image slots into `uncache` and
    /// `retry_slots` at most once per `self.frame_no`.
    pub(crate) fn take_paced_slots(&mut self) {
        if self.res.texw.paced_pop_frame == Some(self.res.frame_no) || paced_is_empty(&self.res.texw) || self.index_placed_over_budget() {
            return;
        }
        let prev_gtt = self.res.life.next_in_gtt;
        let can_place = self.texture_place() != crate::srclife::Place::None;
        self.res.life.next_in_gtt = prev_gtt;
        drain_paced_slots(&mut self.res.texw, &mut self.desc.uncache, &mut self.desc.retry_slots, self.res.frame_no, can_place);
    }
}

/// Read-only equivalent of [`VulkanBackend::index_placed_over_budget_rd`] for parallel workers
/// and Stage 1 purity checks (#233).
#[inline]
pub(crate) fn index_placed_over_budget_rd_ro(
    texw: &crate::texwatch::TexWatch,
    frame_no: u64,
    rd: &ResourceDesc,
    addr: u64,
) -> bool {
    if is_tiny_placed(rd) {
        texw.is_index_placed_over_time_budget_for(frame_no, addr)
    } else {
        texw.is_index_placed_over_budget_for(frame_no, addr)
    }
}

/// Read-only equivalent of [`VulkanBackend::index_placed_defers`] (#233).
// INVARIANT (#233): tiny textures answer to time budget only; packed tails are never deferred;
// per-slot pacing queue keyed by slot addr is not the texture-identity dedup map.
#[inline]
pub(crate) fn index_placed_defers_ro(
    texw: &crate::texwatch::TexWatch,
    frame_no: u64,
    rd: &ResourceDesc,
    addr: u64,
) -> bool {
    (rd.flags & 7) == 0 && !is_packed_tail_sized(rd) && index_placed_over_budget_rd_ro(texw, frame_no, rd, addr)
}

/// Bit flag in `TexWatch::paced_set` values marking a slot queued in `paced_hot_buckets[bucket]`
/// ahead of cold FIFO entries in the same bucket (#486).
const PACED_HOT_BIT: u8 = 0x04;
const PACED_BUCKET_MASK: u8 = 0x03;

/// Priority rank of a `paced_set` tag (smaller = higher priority): strict bucket order
/// `Urgent -> High -> Normal -> Low`, with hot entries before cold entries inside each bucket.
#[inline]
const fn paced_tag_rank(tag: u8) -> u8 {
    ((tag & PACED_BUCKET_MASK) << 1) | if (tag & PACED_HOT_BIT) != 0 { 0 } else { 1 }
}

/// Whether no paced slot is queued in any bucket (stale entries of promoted slots included).
#[inline]
pub(crate) fn paced_is_empty(texw: &crate::texwatch::TexWatch) -> bool {
    texw.paced_buckets.iter().all(std::collections::VecDeque::is_empty)
        && texw.paced_hot_buckets.iter().all(std::collections::VecDeque::is_empty)
}

/// Cold-asset shorthand for [`pace_placed_slot_hot`] (#283).
#[cfg(test)]
pub(crate) fn pace_placed_slot(texw: &mut crate::texwatch::TexWatch, addr: u64, bucket: PacedBucket) {
    pace_placed_slot_hot(texw, addr, bucket, false);
}

/// Queues a paced speculative `index_slots` placed-image slot once, in FIFO order within `bucket`
/// (and its hot sub-queue when `hot` is true), without uncaching or scheduling a same-frame retry.
/// O(1): a slot already queued at the same or a higher priority is left alone; one queued lower is
/// promoted by pushing it into the target sub-queue and recording its new tag in `paced_set`, which
/// turns its old entry stale (#283, #486).
// INVARIANT (#283, #486): `paced_set[addr]` names the exact `(bucket | hot_bit)` sub-queue whose
// entry for `addr` is live; inactive hot promotion never exceeds `Normal` and never precedes
// `Urgent`/`High`.
pub(crate) fn pace_placed_slot_hot(texw: &mut crate::texwatch::TexWatch, addr: u64, bucket: PacedBucket, hot: bool) {
    let b = bucket as u8;
    let tag = b | if hot { PACED_HOT_BIT } else { 0 };
    let new_rank = paced_tag_rank(tag);
    match texw.paced_set.get_mut(&addr) {
        Some(queued) if paced_tag_rank(*queued) <= new_rank => {}
        Some(queued) => {
            *queued = tag;
            if hot {
                texw.paced_hot_buckets[usize::from(b)].push_back(addr);
            } else {
                texw.paced_buckets[usize::from(b)].push_back(addr);
            }
        }
        None => {
            texw.paced_set.insert(addr, tag);
            if hot {
                texw.paced_hot_buckets[usize::from(b)].push_back(addr);
            } else {
                texw.paced_buckets[usize::from(b)].push_back(addr);
            }
        }
    }
}

/// Drains up to `INDEX_PLACED_MAX_COUNT - placed_index_made` live paced addresses into `uncache`
/// and `retry_slots` at most once per `frame_no`: every `Urgent` slot first, then `High`, `Normal`
/// and `Low`, hot sub-queue before cold sub-queue and FIFO within each (#283, #486). Entries whose
/// slot left `paced_set` (written meanwhile) or was promoted into another bucket/sub-queue are
/// skipped without using budget.
// INVARIANT (#283, #486): an entry is live only if `paced_set[addr]` matches its `(bucket | hot_bit)`
// tag; popping it removes the slot, so each slot drains once however many stale duplicates it left.
pub(crate) fn drain_paced_slots(
    texw: &mut crate::texwatch::TexWatch,
    uncache: &mut Vec<u64>,
    retry_slots: &mut Vec<u64>,
    frame_no: u64,
    can_place: bool,
) {
    if texw.paced_pop_frame == Some(frame_no) || paced_is_empty(texw) || !can_place || texw.index_placed_over_budget(frame_no) {
        return;
    }
    texw.paced_pop_frame = Some(frame_no);
    let budget = (crate::texwatch::INDEX_PLACED_MAX_COUNT as usize).saturating_sub(texw.placed_index_made as usize);
    let mut popped = 0usize;
    for bucket in 0..crate::texwatch::PACED_BUCKETS {
        let hot_tag = (bucket as u8) | PACED_HOT_BIT;
        while popped < budget {
            let Some(addr) = texw.paced_hot_buckets[bucket].pop_front() else { break };
            if texw.paced_set.get(&addr) == Some(&hot_tag) {
                texw.paced_set.remove(&addr);
                uncache.push(addr);
                retry_slots.push(addr);
                popped += 1;
            }
        }
        let cold_tag = bucket as u8;
        while popped < budget {
            let Some(addr) = texw.paced_buckets[bucket].pop_front() else { break };
            if texw.paced_set.get(&addr) == Some(&cold_tag) {
                texw.paced_set.remove(&addr);
                uncache.push(addr);
                retry_slots.push(addr);
                popped += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{drain_paced_slots, heads_meet, pace_placed_slot, paced_bucket, paced_is_empty, PacedBucket};
    use crate::texwatch::TexWatch;

    /// The shapes of boxon-gpu-vk's `small_neighbours_stay` (71add4c99): 256-byte colour tables back
    /// to back do not meet; one starting inside another's bytes does; a large texture's head is its
    /// first 4 KiB.
    #[test]
    fn small_neighbours_stay() {
        let at = 0xc_042b_e000u64;
        let table = |from: u64| (at + from, at + from + 0x100);
        let (a, b, c) = (table(0), table(0x100), table(0xa00));
        assert!(!heads_meet(a.0, a.1, b.0, b.1));
        assert!(!heads_meet(b.0, b.1, a.0, a.1));
        assert!(!heads_meet(a.0, a.1, c.0, c.1));
        // Inside another's bytes: that one meets, and so does the neighbour it reaches into
        // (the fork's test: both 76_523 and 97_420 go stale); the one further on does not.
        assert!(heads_meet(a.0, a.1, a.0 + 0x80, a.0 + 0x180));
        assert!(heads_meet(b.0, b.1, a.0 + 0x80, a.0 + 0x180));
        assert!(!heads_meet(c.0, c.1, a.0 + 0x80, a.0 + 0x180));
        // At the same start with another length.
        assert!(heads_meet(c.0, c.1, c.0, c.0 + 0x400));
        // A larger texture's head is its first 4 KiB.
        let big = 0xb_86bf_8000u64;
        assert!(heads_meet(big, big + 0x2c000, big + 0x800, big + 0x800 + 0x2c000));
        assert!(!heads_meet(big, big + 0x2c000, big + 0x2800, big + 0x2800 + 0x2c000));
    }

    #[test]
    fn pace_deduplicates_and_defers_retry_to_next_present() {
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            texw.index_placed_record(1, 1);
        }
        assert!(texw.index_placed_over_budget(1));

        pace_placed_slot(&mut texw, 0x1000, PacedBucket::Normal);
        pace_placed_slot(&mut texw, 0x1000, PacedBucket::Normal);
        pace_placed_slot(&mut texw, 0x2000, PacedBucket::Normal);
        assert_eq!(texw.paced_buckets[2].iter().copied().collect::<Vec<_>>(), vec![0x1000, 0x2000]);
        assert_eq!(texw.paced_set.len(), 2);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());

        // Same frame: over budget, so nothing drains across multiple Executes.
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());
        assert_eq!(texw.paced_pop_frame, None);
        assert_eq!(texw.paced_buckets[2].len(), 2);
    }

    #[test]
    fn drain_honors_once_per_present_budget_and_place_gate() {
        let cap = crate::texwatch::INDEX_PLACED_MAX_COUNT as u64;
        let total = cap + 44;
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        for i in 0..total {
            pace_placed_slot(&mut texw, 0x1000 + i * 32, PacedBucket::Normal);
        }

        // Frame 2 with Place::None (`can_place = false`): does not drain or mark frame popped.
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 2, false);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());
        assert_eq!(texw.paced_pop_frame, None);

        // Frame 2 with 56 images already made: drains cap - 56 in FIFO order.
        for _ in 0..56 {
            texw.index_placed_record(2, 10);
        }
        let first_take = cap - 56;
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 2, true);
        let expected_first: Vec<u64> = (0..first_take).map(|i| 0x1000 + i * 32).collect();
        assert_eq!(uncache, expected_first);
        assert_eq!(retry_slots, expected_first);
        assert_eq!(texw.paced_pop_frame, Some(2));
        assert_eq!(texw.paced_buckets[2].len(), (total - first_take) as usize);

        // Second Execute in the same frame 2: still under cap made, but already drained this frame.
        uncache.clear();
        retry_slots.clear();
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 2, true);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());
        assert_eq!(texw.paced_buckets[2].len(), (total - first_take) as usize);

        // Frame 3 already over time budget: skipped.
        texw.index_placed_record(3, crate::texwatch::INDEX_PLACED_MAX_US);
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 3, true);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());

        // Frame 4: remaining drain in FIFO order.
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 4, true);
        let expected_last: Vec<u64> = (first_take..total).map(|i| 0x1000 + i * 32).collect();
        assert_eq!(uncache, expected_last);
        assert_eq!(retry_slots, expected_last);
        assert!(paced_is_empty(&texw));
        assert!(texw.paced_set.is_empty());
    }

    #[test]
    fn early_removed_paced_set_entries_do_not_consume_budget() {
        let cap = crate::texwatch::INDEX_PLACED_MAX_COUNT as u64;
        let total = cap + 4;
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        for i in 0..total {
            pace_placed_slot(&mut texw, 0x2000 + i * 32, PacedBucket::Normal);
        }
        let skipped = [0u64, 2, 5, 10];
        for i in skipped {
            assert!(texw.paced_set.remove(&(0x2000 + i * 32)).is_some());
        }

        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 2, true);
        let expected: Vec<u64> = (0..total).filter(|i| !skipped.contains(i)).map(|i| 0x2000 + i * 32).collect();
        assert_eq!(expected.len(), cap as usize);
        assert_eq!(retry_slots, expected);
        assert_eq!(uncache, expected);
        assert!(paced_is_empty(&texw));
        assert!(texw.paced_set.is_empty());
    }

    #[test]
    fn hold_lower_preserves_resident_lower_mip_when_index_placed_over_budget() {
        let tmp = std::env::temp_dir().join(format!("vkback-placed-hold-lower-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config {
            tools,
            capture: tmp.clone(),
            shaders: Vec::new(),
            skip_upload: Default::default(),
            heap_slots: 64,
            heap_addrs: Default::default(),
        };
        let mut be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new for hold_lower test");

        let id = 0x4242u64;
        let v_addr = 0x9000_0120u64;
        let img = crate::Img {
            image: ash::vk::Image::null(),
            mem: ash::vk::DeviceMemory::null(),
            desc: crate::ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 256,
                height: 256,
                depth_or_array: 1,
                mips: 8,
                format: 28,
                samples: 1,
                quality: 0,
                layout: 0,
                flags: 0,
            },
            fmt: ash::vk::Format::R8G8B8A8_UNORM,
            bpp: 4,
            layers: 1,
            mips: 6,
            depth: false,
            base: 2,
            host_transfer: false,
            opt_layout: false,
        };
        be.res.images.insert(id, img);
        be.res.held_from.insert(id, 2);
        be.res.tex_keys.insert(
            id,
            (frame::texture::TexKey::Placed { address: 0x4000, desc: [0; 14] }, crate::GPU_FILLED),
        );
        be.slot_set(5, Some(id));
        be.res.frame_no = 7;
        be.live = true;
        be.desc.index_slots = true;
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            be.index_placed_record(&img.desc, 1);
        }
        assert!(be.index_placed_over_budget());

        be.hold_lower(id, 0, true, 9, v_addr);

        assert_eq!(be.res.held_from.get(&id), Some(&2));
        assert!(be.res.images.contains_key(&id));
        assert!(be.res.retired.is_empty());
        assert!(be.res.kept_shown.is_empty());
        assert_eq!(be.res.base_replaced, 0);
        assert_eq!(be.res.slot_img.get(5), Some(&id));
        assert_eq!(be.res.texw.paced_buckets[3].iter().copied().collect::<Vec<_>>(), vec![v_addr]);
        assert_eq!(be.res.texw.paced_set.get(&v_addr), Some(&3), "256x256 RGBA8 over 256 KiB, not in an active draw: Low");
        assert_eq!(be.desc.uncache, vec![v_addr]);

        be.res.images.clear();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tail_mip_first_selects_packed_128_tail_and_drain_prioritizes_active_root_tables() {
        let rd_2k = crate::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 2048,
            height: 1024,
            depth_or_array: 1,
            mips: 12,
            format: 98,
            samples: 1,
            quality: 0,
            layout: 0,
            flags: 0,
        };
        // 2048 >> 4 == 128, 1024 >> 4 == 64 -> packed <=128x128 tail starts at mip 4.
        assert_eq!(super::tail_mip_first(&rd_2k, 0), Some(4));
        assert_eq!(super::tail_mip_first(&rd_2k, 4), None);

        let mut rd_small = rd_2k;
        rd_small.width = 128;
        rd_small.height = 64;
        rd_small.mips = 8;
        assert!(super::is_packed_tail_sized(&rd_small));
        assert_eq!(super::tail_mip_first(&rd_small, 0), None);

        // Active-draw slots rank by what they show; the drain order is the bucket order (#283).
        let mut texw = TexWatch::default();
        for _ in 0..(crate::texwatch::INDEX_PLACED_MAX_COUNT - 2) {
            texw.index_placed_record(5, 1);
        }
        texw.active_root_ranges.push((0x8000, 0x9000));
        let bucket = |texw: &TexWatch, addr: u64, shows: bool| paced_bucket(texw.is_active_root_addr(addr), shows, &rd_2k);
        assert_eq!(bucket(&texw, 0x8020, false), PacedBucket::Urgent);
        assert_eq!(bucket(&texw, 0x8040, true), PacedBucket::High);
        assert_eq!(bucket(&texw, 0x1000, true), PacedBucket::Low);
        let b = bucket(&texw, 0x1000, false);
        pace_placed_slot(&mut texw, 0x1000, b);
        pace_placed_slot(&mut texw, 0x2000, b);
        let b = bucket(&texw, 0x8020, false);
        pace_placed_slot(&mut texw, 0x8020, b);

        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 5, true);
        // Budget was 2: the active root slot 0x8020 drains FIRST, followed by FIFO head 0x1000; 0x2000 remains.
        assert_eq!(retry_slots, vec![0x8020, 0x1000]);
        assert_eq!(uncache, vec![0x8020, 0x1000]);
        assert_eq!(texw.paced_buckets[3].iter().copied().collect::<Vec<_>>(), vec![0x2000]);
    }

    fn paced_queue(texw: &TexWatch) -> Vec<Vec<u64>> {
        texw.paced_buckets.iter().map(|b| b.iter().copied().collect()).collect()
    }

    /// Strict `0 -> 1 -> 2 -> 3` drain over interleaved queueing (#283), FIFO inside each bucket.
    #[test]
    fn paced_drain_is_strictly_urgent_high_normal_low_283() {
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        let order = [
            (0x30, PacedBucket::Low),
            (0x20, PacedBucket::Normal),
            (0x31, PacedBucket::Low),
            (0x10, PacedBucket::High),
            (0x00, PacedBucket::Urgent),
            (0x21, PacedBucket::Normal),
            (0x01, PacedBucket::Urgent),
            (0x11, PacedBucket::High),
        ];
        for (addr, bucket) in order {
            pace_placed_slot(&mut texw, addr, bucket);
        }
        assert_eq!(paced_queue(&texw), vec![vec![0x00, 0x01], vec![0x10, 0x11], vec![0x20, 0x21], vec![0x30, 0x31]]);

        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        let expected = vec![0x00, 0x01, 0x10, 0x11, 0x20, 0x21, 0x30, 0x31];
        assert_eq!(uncache, expected);
        assert_eq!(retry_slots, expected);
        assert!(paced_is_empty(&texw));
        assert!(texw.paced_set.is_empty());
    }

    /// A budget smaller than the queue takes the best buckets first and leaves the rest queued in
    /// order for the next present (#283).
    #[test]
    fn paced_budget_is_spent_on_the_best_buckets_first_283() {
        let cap = crate::texwatch::INDEX_PLACED_MAX_COUNT as u64;
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        // `cap` Low slots queued first, then 3 Urgent and 2 High: the 5 best go first, then `cap - 5` Low.
        for i in 0..cap {
            pace_placed_slot(&mut texw, 0x10_000 + i * 32, PacedBucket::Low);
        }
        for i in 0..3 {
            pace_placed_slot(&mut texw, 0x100 + i, PacedBucket::Urgent);
        }
        for i in 0..2 {
            pace_placed_slot(&mut texw, 0x200 + i, PacedBucket::High);
        }
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        assert_eq!(uncache.len() as u64, cap);
        assert_eq!(&uncache[..5], &[0x100, 0x101, 0x102, 0x200, 0x201]);
        assert_eq!(uncache[5], 0x10_000);
        assert_eq!(texw.paced_buckets[3].len(), 5, "the last five Low slots wait for the next present");
        assert_eq!(texw.paced_buckets[3][0], 0x10_000 + (cap - 5) * 32);
        assert_eq!(texw.paced_set.len(), 5);
    }

    /// A slot queued Low and promoted to Urgent drains once, in Urgent; its stale Low entry is
    /// skipped and costs no budget. Re-queueing at the same or a lower priority is a no-op (#283).
    #[test]
    fn paced_promotion_drains_once_in_the_higher_bucket_and_skips_the_stale_entry_283() {
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        pace_placed_slot(&mut texw, 0xa000, PacedBucket::Low);
        pace_placed_slot(&mut texw, 0xb000, PacedBucket::Low);
        pace_placed_slot(&mut texw, 0xa000, PacedBucket::Urgent);
        assert_eq!(texw.paced_set.get(&0xa000), Some(&0));
        assert_eq!(paced_queue(&texw), vec![vec![0xa000], vec![], vec![], vec![0xa000, 0xb000]]);
        // Neither the same nor a lower priority queues it again or demotes it.
        pace_placed_slot(&mut texw, 0xa000, PacedBucket::Urgent);
        pace_placed_slot(&mut texw, 0xa000, PacedBucket::Normal);
        pace_placed_slot(&mut texw, 0xa000, PacedBucket::Low);
        assert_eq!(texw.paced_set.get(&0xa000), Some(&0));
        assert_eq!(paced_queue(&texw), vec![vec![0xa000], vec![], vec![], vec![0xa000, 0xb000]]);

        // Leave room for exactly 2 slots: the stale entry must not take one of them.
        for _ in 0..(crate::texwatch::INDEX_PLACED_MAX_COUNT - 2) {
            texw.index_placed_record(4, 1);
        }
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 4, true);
        assert_eq!(uncache, vec![0xa000, 0xb000]);
        assert_eq!(retry_slots, vec![0xa000, 0xb000]);
        assert!(paced_is_empty(&texw));
        assert!(texw.paced_set.is_empty());
    }

    /// A slot promoted Normal -> High and then written (removed from `paced_set`) leaves only stale
    /// entries; none drains, and it can be queued afresh (#283).
    #[test]
    fn paced_slot_written_after_promotion_leaves_only_stale_entries_283() {
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        pace_placed_slot(&mut texw, 0x1000, PacedBucket::Normal);
        pace_placed_slot(&mut texw, 0x1000, PacedBucket::High);
        assert_eq!(texw.paced_set.remove(&0x1000), Some(1));
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        assert!(uncache.is_empty() && retry_slots.is_empty());
        assert!(paced_is_empty(&texw), "the stale entries were popped for free");
        pace_placed_slot(&mut texw, 0x1000, PacedBucket::Low);
        assert_eq!(paced_queue(&texw), vec![vec![], vec![], vec![], vec![0x1000]]);
    }

    /// Under budget the buckets drain everything in one pass (no slot is held back by a bucket
    /// boundary), and an over-budget present drains nothing and keeps every bucket as queued (#283).
    #[test]
    fn paced_queue_drains_everything_when_under_budget_and_nothing_when_over_283() {
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        pace_placed_slot(&mut texw, 0x4, PacedBucket::Low);
        pace_placed_slot(&mut texw, 0x3, PacedBucket::Normal);
        pace_placed_slot(&mut texw, 0x2, PacedBucket::High);
        pace_placed_slot(&mut texw, 0x1, PacedBucket::Urgent);
        let before = paced_queue(&texw);

        texw.index_placed_record(1, crate::texwatch::INDEX_PLACED_MAX_US);
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        assert!(uncache.is_empty());
        assert_eq!(texw.paced_pop_frame, None);
        assert_eq!(paced_queue(&texw), before);

        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 2, true);
        assert_eq!(uncache, vec![0x1, 0x2, 0x3, 0x4]);
        assert_eq!(retry_slots, uncache);
        assert_eq!(texw.paced_pop_frame, Some(2));
        assert!(paced_is_empty(&texw));
    }

    /// Bucket choice (#283): active-draw slots rank by whether they would bind null, the rest by
    /// the texture's size (`<= 256 KiB` Normal, larger Low); targets and unknown formats are Low.
    #[test]
    fn paced_bucket_ranks_active_draws_first_then_by_size_283() {
        let small = desc(3, 256, 256, 1, 1, 28); // 256 KiB exactly
        let just_over = desc(3, 256, 256, 2, 1, 28);
        let big = desc(3, 1024, 1024, 1, 11, 28);
        let tail = desc(3, 128, 128, 1, 8, 28);
        assert_eq!(paced_bucket(true, false, &big), PacedBucket::Urgent);
        assert_eq!(paced_bucket(true, false, &small), PacedBucket::Urgent);
        assert_eq!(paced_bucket(true, true, &big), PacedBucket::High);
        assert_eq!(paced_bucket(false, false, &tail), PacedBucket::Normal);
        assert_eq!(paced_bucket(false, true, &small), PacedBucket::Normal);
        assert_eq!(paced_bucket(false, true, &just_over), PacedBucket::Low);
        assert_eq!(paced_bucket(false, false, &big), PacedBucket::Low);
        let mut target = small;
        target.flags = 1;
        assert_eq!(paced_bucket(false, false, &target), PacedBucket::Low);
        let mut unknown = small;
        unknown.format = 0xffff;
        assert_eq!(paced_bucket(false, false, &unknown), PacedBucket::Low);
        assert_eq!(PacedBucket::Urgent as usize, 0);
        assert_eq!(PacedBucket::Low as usize, crate::texwatch::PACED_BUCKETS - 1);
    }

    fn desc(dimension: u32, width: u64, height: u32, layers: u16, mips: u16, format: u32) -> crate::ResourceDesc {
        crate::ResourceDesc { dimension, alignment: 0, width, height, depth_or_array: layers, mips, format, samples: 1, quality: 0, layout: 0, flags: 0 }
    }

    #[test]
    fn tiny_placed_covers_1d_luts_and_sums_every_mip_and_layer_233() {
        use super::{is_packed_tail_sized, is_tiny_placed};
        // The 13x1 and 20x1 tables of #233 are 1D, which the packed-tail exemption never covered.
        for width in [13, 20] {
            let lut = desc(2, width, 1, 1, 1, 28);
            assert!(is_tiny_placed(&lut) && !is_packed_tail_sized(&lut));
        }
        assert!(is_tiny_placed(&desc(3, 256, 4, 1, 1, 28)), "exactly 4 KiB");
        assert!(!is_tiny_placed(&desc(3, 256, 4, 1, 2, 28)), "the second mip passes 4 KiB");
        assert!(!is_tiny_placed(&desc(3, 256, 4, 2, 1, 28)), "so does a second layer");
        assert!(!is_tiny_placed(&desc(2, 2048, 1, 1, 1, 28)), "a long 1D table is not tiny");
        // BC7 counts 16-byte 4x4 blocks: 64x64 is 4 KiB, 128x32 too, 68x64 is not.
        assert!(is_tiny_placed(&desc(3, 64, 64, 1, 1, 98)));
        assert!(!is_tiny_placed(&desc(3, 68, 64, 1, 1, 98)));
        assert!(!is_tiny_placed(&desc(4, 16, 16, 16, 1, 28)), "a 3D table's slices count");
        let mut target = desc(2, 13, 1, 1, 1, 28);
        target.flags = 4;
        assert!(!is_tiny_placed(&target));
        assert!(!is_tiny_placed(&desc(1, 256, 1, 1, 1, 0)), "buffers and unknown formats");
        assert!(!is_tiny_placed(&desc(3, u64::MAX, u32::MAX, u16::MAX, u16::MAX, 2)), "corrupt sizes do not overflow");
    }

    #[test]
    fn tiny_textures_neither_hit_nor_fill_the_count_budget_233() {
        use crate::texwatch::{ACTIVE_DRAW_PLACED_BONUS_US, INDEX_PLACED_MAX_COUNT, INDEX_PLACED_MAX_US};
        let mut texw = TexWatch::default();
        for _ in 0..INDEX_PLACED_MAX_COUNT * 4 {
            texw.index_placed_record_tiny(1, 1);
        }
        assert_eq!(texw.placed_index_made, 0);
        assert!(!texw.index_placed_over_budget_for(1, 0x1000), "large textures keep their whole count");
        for _ in 0..INDEX_PLACED_MAX_COUNT {
            texw.index_placed_record(1, 0);
        }
        assert!(texw.index_placed_over_budget_for(1, 0x1000));
        assert!(!texw.index_placed_over_time_budget_for(1, 0x1000), "a spent count does not refuse a tiny one");

        // The time budget still bounds them (#210), with the active-root headroom.
        texw.index_placed_record_tiny(2, INDEX_PLACED_MAX_US);
        texw.active_root_ranges.push((0x8000, 0x9000));
        assert!(texw.index_placed_over_time_budget_for(2, 0x1000));
        assert!(!texw.index_placed_over_time_budget_for(2, 0x8020));
        texw.index_placed_record_tiny(2, ACTIVE_DRAW_PLACED_BONUS_US);
        assert!(texw.index_placed_over_time_budget_for(2, 0x8020));
        assert!(!texw.index_placed_over_time_budget_for(3, 0x1000), "a new present starts over");
    }

    #[test]
    fn a_repeat_of_pacing_leaves_tail_fallbacks_to_the_full_path_233() {
        use super::tail_fallback_first;
        let rd = desc(3, 2048, 1024, 1, 12, 98);
        assert_eq!(tail_fallback_first(&rd, 0, false, true), Some(4), "no ready SRV: the full path makes the tail");
        assert_eq!(tail_fallback_first(&rd, 0, true, true), None, "a ready previous SRV stays bound");
        assert_eq!(tail_fallback_first(&rd, 0, false, false), None, "the fallback ceiling is spent");
        assert_eq!(tail_fallback_first(&desc(3, 256, 256, 1, 1, 98), 0, false, true), None, "no tail to show");
    }

    /// Serializes `VulkanBackend::new` tests in this module so parallel `cargo test` threads
    /// do not simultaneously allocate multiple 512 MiB Vulkan buffers and exhaust VRAM.
    static VK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Needs a Vulkan device. Every further slot of a paced texture is queued and answered
    /// without the full write path; one with budget headroom is not.
    #[test]
    fn further_slots_of_a_paced_texture_skip_the_full_write_233() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!("vkback-placed-paced-repeat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config { tools, capture: tmp.clone(), shaders: Vec::new(), skip_upload: Default::default(), heap_slots: 64, heap_addrs: Default::default() };
        let mut be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new for paced repeat test");
        be.res.frame_no = 7;
        be.live = true;
        be.desc.index_slots = true;

        let rd = desc(3, 256, 256, 1, 1, 28);
        let mut words = [0u32; 14];
        words[0] = rd.dimension;
        let (address, id) = (0x4000u64, 0x8000_0000_0000_0001u64);
        let key = crate::slotplan::normalize_placed_key(&words);
        be.res.placed_ids.insert((address, key), id);
        be.res.lazy.insert(id, (rd, frame::texture::TexKey::Placed { address: 0, desc: key }));
        let rest = [0u32; 14];
        let (a, b) = (0x9000_0000u64, 0x9000_0020u64);

        // Under budget: not a repeat, the full path makes the image.
        assert_eq!(be.write_placed_texture_slot(a, Some(1), false, &words, &rest, address), None);
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            be.index_placed_record(&rd, 0);
        }
        assert_eq!(be.write_placed_texture_slot(a, Some(1), false, &words, &rest, address), Some(true));
        assert_eq!(be.write_placed_texture_slot(b, Some(2), false, &words, &rest, address), Some(true));
        let queued: Vec<u64> = be.res.texw.paced_buckets.iter().flatten().copied().collect();
        assert_eq!(queued, vec![a, b]);
        assert!(be.res.images.is_empty());
        assert!(be.desc.uncache.is_empty(), "a null slot's words stay cached until the queue drains");
        // A UAV write is never answered here.
        assert_eq!(be.write_placed_texture_slot(a, Some(1), true, &words, &rest, address), None);
        // Active-draw headroom (#210): the full path makes it.
        be.set_active_root_tables(&[a]);
        assert_eq!(be.write_placed_texture_slot(a, Some(1), false, &words, &rest, address), None);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn paced_readonly_predicate_matches_backend_budget_233() {
        use super::{index_placed_defers_ro, index_placed_over_budget_rd_ro, is_packed_tail_sized, is_tiny_placed};
        use crate::texwatch::{ACTIVE_DRAW_PLACED_BONUS_COUNT, ACTIVE_DRAW_PLACED_BONUS_US, INDEX_PLACED_MAX_COUNT, INDEX_PLACED_MAX_US};

        let tiny_1d = desc(2, 13, 1, 1, 1, 28);
        let packed_2d = desc(3, 128, 128, 1, 1, 28);
        let large_2d = desc(3, 256, 256, 1, 1, 28);
        let mut target_2d = desc(3, 256, 256, 1, 1, 28);
        target_2d.flags = 1;
        let mut msaa_2d = desc(3, 256, 256, 1, 1, 28);
        msaa_2d.samples = 4;
        let unknown_fmt = desc(3, 256, 256, 1, 1, 0);
        let descs = [&tiny_1d, &packed_2d, &large_2d, &target_2d, &msaa_2d, &unknown_fmt];

        let mut tw = TexWatch::default();
        tw.active_root_ranges.push((0x8000, 0x9000));
        let states: &[(u64, u32, u64)] = &[
            (1, 0, 0),
            (1, INDEX_PLACED_MAX_COUNT, 0),
            (1, INDEX_PLACED_MAX_COUNT + ACTIVE_DRAW_PLACED_BONUS_COUNT, 0),
            (1, 0, INDEX_PLACED_MAX_US),
            (1, 0, INDEX_PLACED_MAX_US + ACTIVE_DRAW_PLACED_BONUS_US),
        ];

        for &(pf, made, us) in states {
            tw.placed_frame = pf;
            tw.placed_index_made = made;
            tw.placed_index_us = us;
            for frame_no in [pf, pf + 1] {
                for addr in [0x1000u64, 0x8020u64] {
                    for &rd in &descs {
                        let mut tw_mut = TexWatch::default();
                        tw_mut.active_root_ranges = tw.active_root_ranges.clone();
                        tw_mut.placed_frame = pf;
                        tw_mut.placed_index_made = made;
                        tw_mut.placed_index_us = us;
                        let expected_over = if is_tiny_placed(rd) {
                            tw_mut.index_placed_over_time_budget_for(frame_no, addr)
                        } else {
                            tw_mut.index_placed_over_budget_for(frame_no, addr)
                        };
                        let expected_defers = (rd.flags & 7) == 0 && !is_packed_tail_sized(rd) && expected_over;
                        assert_eq!(index_placed_over_budget_rd_ro(&tw, frame_no, rd, addr), expected_over);
                        assert_eq!(index_placed_defers_ro(&tw, frame_no, rd, addr), expected_defers);
                    }
                }
            }
        }
    }

    /// Needs a Vulkan device. Verifies `paced_placed` is cleared at `index_slots_begin` and `index_slots_end`.
    #[test]
    fn paced_batch_map_is_cleared_between_executes_233() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!("vkback-placed-batch-clear-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config { tools, capture: tmp.clone(), shaders: Vec::new(), skip_upload: Default::default(), heap_slots: 64, heap_addrs: Default::default() };
        let mut be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new");

        let key = (0x4000u64, [3u32; 14]);
        be.index_slots_begin();
        assert!(be.desc.index_slots);
        assert!(be.desc.paced_placed.is_empty());
        be.desc.paced_placed.insert(key, crate::state::PacedPlacedAnswer { id: Some(1), outcome: crate::state::PacedOutcome::PacedMissing });
        assert_eq!(be.desc.paced_placed.len(), 1);
        be.index_slots_end();
        assert!(!be.desc.index_slots);
        assert!(be.desc.paced_placed.is_empty(), "index_slots_end must clear paced_placed");

        be.desc.paced_placed.insert(key, crate::state::PacedPlacedAnswer { id: Some(1), outcome: crate::state::PacedOutcome::PacedMissing });
        be.index_slots_begin();
        assert!(be.desc.paced_placed.is_empty(), "index_slots_begin must clear paced_placed");
        be.index_slots_end();

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Needs a Vulkan device. Verifies `write_paced_missing_slot` revalidates and returns `None`
    /// whenever state changes so the full path runs.
    #[test]
    fn paced_repeat_revalidates_and_falls_back_on_state_change_233() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!("vkback-placed-reval-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config { tools, capture: tmp.clone(), shaders: Vec::new(), skip_upload: Default::default(), heap_slots: 64, heap_addrs: Default::default() };
        let mut be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new");
        be.res.frame_no = 7;
        be.live = true;
        be.desc.index_slots = true;

        let rd = desc(3, 256, 256, 1, 1, 28);
        let mut words = [0u32; 14];
        words[0] = rd.dimension;
        let key = crate::slotplan::normalize_placed_key(&words);
        let (address, id) = (0x4000u64, 0x8000_0000_0000_0002u64);
        let slot_a = 0x9000_0000u64;
        be.res.placed_ids.insert((address, key), id);
        be.res.lazy.insert(id, (rd, frame::texture::TexKey::Placed { address: 0, desc: key }));
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            be.index_placed_record(&rd, 0);
        }
        assert_eq!(be.write_paced_missing_slot(slot_a, Some(1), id, 0), Some(true));

        // 1. Active-root headroom -> returns None (full path).
        be.set_active_root_tables(&[slot_a]);
        assert_eq!(be.write_paced_missing_slot(slot_a, Some(1), id, 0), None);
        be.set_active_root_tables(&[]);

        // 2. Tail fallback becomes available (2048x1024 12-mip BC7) -> returns None.
        let rd_big = desc(3, 2048, 1024, 1, 12, 98);
        be.res.lazy.insert(id, (rd_big, frame::texture::TexKey::Placed { address: 0, desc: key }));
        assert_eq!(be.write_paced_missing_slot(slot_a, Some(1), id, 0), None);
        be.res.lazy.insert(id, (rd, frame::texture::TexKey::Placed { address: 0, desc: key }));

        // 3. Budget refills on next present -> returns None.
        be.res.frame_no = 8;
        assert_eq!(be.write_paced_missing_slot(slot_a, Some(1), id, 0), None);
        be.res.frame_no = 7;

        // 4. Lazy entry removed (e.g. image created or gone) -> returns None.
        be.res.lazy.remove(&id);
        assert_eq!(be.write_paced_missing_slot(slot_a, Some(1), id, 0), None);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Needs a Vulkan device. Verifies `held_from[id] > first` with no resident image still takes
    /// `write_paced_missing_slot` instead of re-entering full `write_slot` via `write_paced_clamped_slot`.
    #[test]
    fn paced_repeat_does_not_reenter_full_path_for_held_from_without_image_233() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = std::env::temp_dir().join(format!("vkback-placed-held-noimg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let tools = crate::Tools::offline(
            crate::shader::Containers::Store(None),
            tmp.join("tr.sqlite"),
            tmp.join("translate-dir"),
            tmp.join("dxil-probe"),
        );
        let cfg = crate::Config { tools, capture: tmp.clone(), shaders: Vec::new(), skip_upload: Default::default(), heap_slots: 64, heap_addrs: Default::default() };
        let mut be = crate::VulkanBackend::new(cfg).expect("VulkanBackend::new");
        be.res.frame_no = 7;
        be.live = true;
        be.desc.index_slots = true;

        let rd = desc(3, 256, 256, 1, 1, 28);
        let mut words = [0u32; 14];
        words[0] = rd.dimension;
        let key = crate::slotplan::normalize_placed_key(&words);
        let (address, id) = (0x4000u64, 0x8000_0000_0000_0003u64);
        let slot_a = 0x9000_0000u64;
        be.res.placed_ids.insert((address, key), id);
        be.res.lazy.insert(id, (rd, frame::texture::TexKey::Placed { address: 0, desc: key }));
        be.res.held_from.insert(id, 4); // held_from=4 > first=0, with NO resident image
        for _ in 0..crate::texwatch::INDEX_PLACED_MAX_COUNT {
            be.index_placed_record(&rd, 0);
        }

        let rest = [0u32; 14];
        assert_eq!(be.write_placed_texture_slot(slot_a, Some(1), false, &words, &rest, address), Some(true));
        let queued: Vec<u64> = be.res.texw.paced_buckets.iter().flatten().copied().collect();
        assert_eq!(queued, vec![slot_a]);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// INVARIANT (#283, #486): hot inactive large textures promote from `Low` to `Normal`, never
    /// into `Urgent`/`High`, so active-draw slots always drain strictly first.
    #[test]
    fn hot_large_inactive_promotes_only_below_high_and_never_starves_urgent_486() {
        let rd_2k = desc(3, 2048, 1024, 1, 12, 98);
        assert_eq!(super::paced_bucket_for(false, false, &rd_2k, false), PacedBucket::Low);
        assert_eq!(super::paced_bucket_for(false, false, &rd_2k, true), PacedBucket::Normal);
        assert_eq!(super::paced_bucket_for(false, true, &rd_2k, true), PacedBucket::Normal);
        assert_eq!(super::paced_bucket_for(true, false, &rd_2k, false), PacedBucket::Urgent);
        assert_eq!(super::paced_bucket_for(true, false, &rd_2k, true), PacedBucket::Urgent);
        assert_eq!(super::paced_bucket_for(true, true, &rd_2k, false), PacedBucket::High);
        assert_eq!(super::paced_bucket_for(true, true, &rd_2k, true), PacedBucket::High);
    }

    /// INVARIANT (#283, #486): within each bucket, hot sub-queue drains ahead of cold FIFO, while
    /// strict `Urgent -> High -> Normal -> Low` bucket priority and stale-entry skipping hold.
    #[test]
    fn hot_subqueue_drains_after_urgent_high_and_before_cold_same_bucket_486() {
        let mut texw = TexWatch::default();
        // Leave budget for 5 slots so the coldest entry stays queued.
        for _ in 0..(crate::texwatch::INDEX_PLACED_MAX_COUNT - 5) {
            texw.index_placed_record(1, 1);
        }
        super::pace_placed_slot_hot(&mut texw, 0x30, PacedBucket::Low, false);
        super::pace_placed_slot_hot(&mut texw, 0x31, PacedBucket::Low, true);
        super::pace_placed_slot_hot(&mut texw, 0x20, PacedBucket::Normal, false);
        super::pace_placed_slot_hot(&mut texw, 0x21, PacedBucket::Normal, true);
        super::pace_placed_slot_hot(&mut texw, 0x10, PacedBucket::High, false);
        super::pace_placed_slot_hot(&mut texw, 0x00, PacedBucket::Urgent, false);
        // Promote cold 0x20 to hot Normal: stale cold entry must not double-charge budget.
        super::pace_placed_slot_hot(&mut texw, 0x20, PacedBucket::Normal, true);

        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        assert_eq!(uncache, vec![0x00, 0x10, 0x21, 0x20, 0x31]);
        assert_eq!(retry_slots, uncache);
        // Only cold Low 0x30 remains queued.
        assert_eq!(texw.paced_set.len(), 1);
        assert!(texw.paced_set.contains_key(&0x30));
    }
}

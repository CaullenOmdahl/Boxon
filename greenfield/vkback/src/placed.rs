//! Placed textures (views of title memory without a resource object): which ones are stale when a
//! new one is made, the levels each is filled from, and the GPU-written texture a view placed over
//! it shows. Mirrors boxon-gpu-vk's `descriptor::host::Spans` and `resource::placed_bytes_from`.
//!
//! Also the `index_slots` pacing of placed-image creation (#210, #233): which texture the
//! per-present budget (counters in `texwatch.rs`) refuses, and the queue of slots written again
//! later: four priority buckets (`pacedq.rs`, #283) this module classifies slots into
//! ([`pace_placed_slot`]) and drains ([`drain_paced_slots`]). Renderer thread only, on
//! `&mut VulkanBackend`.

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

/// Whether `rd` is a texture of at most `TINY_PLACED_MAX_BYTES` over all mips and layers, 1D
/// lookup tables included (#233). Targets, MSAA and unknown formats are not.
pub(crate) fn is_tiny_placed(rd: &ResourceDesc) -> bool {
    placed_bytes_at_most(rd, crate::texwatch::TINY_PLACED_MAX_BYTES)
}

/// Whether `rd` is a texture of at most `cap` texel or block bytes over all mips and layers (the
/// count of #233, stopping as soon as it passes `cap`). Targets, MSAA and unknown formats are not.
pub(crate) fn placed_bytes_at_most(rd: &ResourceDesc, cap: u64) -> bool {
    if !matches!(rd.dimension, 2..=4) || (rd.flags & 7) != 0 || rd.samples > 1 {
        return false;
    }
    let Some((format, unit)) = fmt::dxgi(rd.format, false) else {
        return false;
    };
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
            return false;
        }
    }
    true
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
                        self.res.retired.push((self.sync.serial + 1, views, Some(img)));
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
                            self.res.retired.push((self.sync.serial + 1, views, Some(img)));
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
        let raw = img.image.as_raw();
        if let Some(&n) = self.res.shown.1.get(&raw) {
            self.note(why, || format!("{n} slots; kept until they are written again"));
            self.res.kept_shown.insert(raw, (views, img));
            return;
        }
        // Recorded and not yet submitted work goes with the next serial at the latest.
        self.res.retired.push((self.sync.serial + 1, views, Some(img)));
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
                // alive, and leave its existing slots bound; queue `v_addr` into `paced_set` and
                // `uncache` so it upgrades once budget allows (the resident lower mips are its
                // fallback: bucket 1 when active, #283).
                let over = self.desc.index_slots && self.live;
                if over
                    && let Some(d) = self.res.images.get(&id).map(|i| i.desc)
                    && self.index_placed_over_budget_rd(&d, v_addr)
                {
                    self.index_placed_pace(v_addr, &d, true);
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

    /// Queues a paced speculative placed-image slot of texture `rd` for uncache + retry on a later
    /// `Present`, in its priority bucket (#283). `fallback`: the slot shows something meanwhile
    /// (a tail-mip image, its previous ready SRV, or the resident lower mips); `false` means it
    /// binds null.
    pub(crate) fn index_placed_pace(&mut self, addr: u64, rd: &ResourceDesc, fallback: bool) {
        let small = placed_bytes_at_most(rd, crate::pacedq::SMALL_PACED_MAX_BYTES);
        pace_placed_slot(&mut self.res.texw, addr, small, fallback);
    }

    /// Drains up to the remaining present budget of paced placed-image slots into `uncache` and
    /// `retry_slots` at most once per `self.frame_no`.
    pub(crate) fn take_paced_slots(&mut self) {
        if self.res.texw.paced_pop_frame == Some(self.res.frame_no)
            || self.res.texw.paced_set.is_empty()
            || self.index_placed_over_budget()
        {
            return;
        }
        let prev_gtt = self.res.life.next_in_gtt;
        let can_place = self.texture_place() != crate::srclife::Place::None;
        self.res.life.next_in_gtt = prev_gtt;
        drain_paced_slots(&mut self.res.texw, &mut self.desc.uncache, &mut self.desc.retry_slots, self.res.frame_no, can_place);
    }
}

/// Queues a paced speculative `index_slots` placed-image slot once, without uncaching it or
/// scheduling a same-frame retry, in the bucket of its class (`pacedq`, #283): active (inside the
/// current `Execute`'s root-table windows, #210) and showing nothing → 0, active with `fallback`
/// → 1, else `small` (`<= SMALL_PACED_MAX_BYTES`) → 2, else 3. A queued slot paced again with a
/// higher class moves up.
pub(crate) fn pace_placed_slot(
    texw: &mut crate::texwatch::TexWatch,
    addr: u64,
    small: bool,
    fallback: bool,
) {
    let active = texw.is_active_root_addr(addr);
    let class = crate::pacedq::PacedClass {
        active,
        fallback,
        small,
    };
    texw.paced_set.push(addr, class);
}

/// Drains up to `INDEX_PLACED_MAX_COUNT - placed_index_made` live paced addresses into `uncache`
/// and `retry_slots` at most once per `frame_no`. Slots inside `texw.active_root_ranges` (the
/// `Execute` about to run) move up to bucket 0/1 first (#210), then the buckets drain 0 → 1 → 2 →
/// 3, FIFO within each (#283). An empty queue returns at once: no promotion, no frame mark.
pub(crate) fn drain_paced_slots(
    texw: &mut crate::texwatch::TexWatch,
    uncache: &mut Vec<u64>,
    retry_slots: &mut Vec<u64>,
    frame_no: u64,
    can_place: bool,
) {
    if texw.paced_pop_frame == Some(frame_no)
        || texw.paced_set.is_empty()
        || !can_place
        || texw.index_placed_over_budget(frame_no)
    {
        return;
    }
    texw.paced_pop_frame = Some(frame_no);
    let budget = (crate::texwatch::INDEX_PLACED_MAX_COUNT as usize).saturating_sub(texw.placed_index_made as usize);
    if budget == 0 {
        return;
    }
    texw.paced_set.promote_active(&texw.active_root_ranges);
    // INVARIANT (#283): `PacedSlots::drain` takes bucket 0 → 1 → 2 → 3; urgent active slots that
    // would bind null never wait behind speculative upgrades.
    texw.paced_set.drain(budget, |addr| {
        uncache.push(addr);
        retry_slots.push(addr);
    });
}

#[cfg(test)]
mod tests {
    use super::{drain_paced_slots, heads_meet, pace_placed_slot};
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

        pace_placed_slot(&mut texw, 0x1000, false, false);
        pace_placed_slot(&mut texw, 0x1000, false, false);
        pace_placed_slot(&mut texw, 0x2000, false, false);
        assert_eq!(texw.paced_set.live_order(), vec![0x1000, 0x2000]);
        assert_eq!(texw.paced_set.len(), 2);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());

        // Same frame: over budget, so nothing drains across multiple Executes.
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());
        assert_eq!(texw.paced_pop_frame, None);
        assert_eq!(texw.paced_set.len(), 2);
    }

    #[test]
    fn drain_honors_once_per_present_budget_and_place_gate() {
        let cap = crate::texwatch::INDEX_PLACED_MAX_COUNT as u64;
        let total = cap + 44;
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        for i in 0..total {
            pace_placed_slot(&mut texw, 0x1000 + i * 32, false, false);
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
        assert_eq!(texw.paced_set.len(), (total - first_take) as usize);

        // Second Execute in the same frame 2: still under cap made, but already drained this frame.
        uncache.clear();
        retry_slots.clear();
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 2, true);
        assert!(uncache.is_empty());
        assert!(retry_slots.is_empty());
        assert_eq!(texw.paced_set.len(), (total - first_take) as usize);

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
        assert!(texw.paced_set.is_empty());
        assert!(texw.paced_set.is_empty());
    }

    #[test]
    fn early_removed_paced_set_entries_do_not_consume_budget() {
        let cap = crate::texwatch::INDEX_PLACED_MAX_COUNT as u64;
        let total = cap + 4;
        let mut texw = TexWatch::default();
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        for i in 0..total {
            pace_placed_slot(&mut texw, 0x2000 + i * 32, false, false);
        }
        let skipped = [0u64, 2, 5, 10];
        for i in skipped {
            assert!(texw.paced_set.remove(&(0x2000 + i * 32)));
        }

        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 2, true);
        let expected: Vec<u64> = (0..total).filter(|i| !skipped.contains(i)).map(|i| 0x2000 + i * 32).collect();
        assert_eq!(expected.len(), cap as usize);
        assert_eq!(retry_slots, expected);
        assert_eq!(uncache, expected);
        assert!(texw.paced_set.is_empty());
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
        assert_eq!(be.res.texw.paced_set.live_order(), vec![v_addr]);
        assert!(be.res.texw.paced_set.contains(&v_addr));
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

        // Verify drain_paced_slots drains active_root_ranges ahead of earlier FIFO slots (slots
        // queued before the window was bound move up at the drain, #283).
        let mut texw = TexWatch::default();
        for _ in 0..(crate::texwatch::INDEX_PLACED_MAX_COUNT - 2) {
            texw.index_placed_record(5, 1);
        }
        pace_placed_slot(&mut texw, 0x1000, false, false);
        pace_placed_slot(&mut texw, 0x2000, false, false);
        pace_placed_slot(&mut texw, 0x8020, false, false); // inside active root table [0x8000, 0x9000)
        texw.active_root_ranges.push((0x8000, 0x9000));

        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 5, true);
        // Budget was 2: active root slot 0x8020 drains FIRST, followed by FIFO head 0x1000; 0x2000 remains.
        assert_eq!(retry_slots, vec![0x8020, 0x1000]);
        assert_eq!(uncache, vec![0x8020, 0x1000]);
        assert_eq!(texw.paced_set.live_order(), vec![0x2000]);
    }

    /// Budget left to drain in `frame`: `INDEX_PLACED_MAX_COUNT - made`.
    fn texw_with_budget(frame: u64, left: u32) -> TexWatch {
        let mut texw = TexWatch::default();
        for _ in 0..(crate::texwatch::INDEX_PLACED_MAX_COUNT - left) {
            texw.index_placed_record(frame, 1);
        }
        texw
    }

    #[test]
    fn drain_takes_urgent_high_normal_low_in_order_283() {
        let mut texw = texw_with_budget(5, 3);
        texw.active_root_ranges.push((0x8000, 0x9000));
        pace_placed_slot(&mut texw, 0x1000, false, false); // low: large, not drawn
        pace_placed_slot(&mut texw, 0x2000, true, true); // normal: small, not drawn
        pace_placed_slot(&mut texw, 0x8020, false, true); // high: drawn, tail/previous SRV shown
        pace_placed_slot(&mut texw, 0x8040, false, false); // urgent: drawn, binds null
        pace_placed_slot(&mut texw, 0x8060, true, false); // urgent, behind 0x8040
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 5, true);
        assert_eq!(retry_slots, vec![0x8040, 0x8060, 0x8020]);
        assert_eq!(uncache, retry_slots);
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 6, true);
        assert_eq!(retry_slots, vec![0x8040, 0x8060, 0x8020, 0x2000, 0x1000]);
        assert!(texw.paced_set.is_empty());
        let line = texw.paced_set.take_window_line().unwrap();
        let want = "drained urgent 2 high 1 normal 1 low 1, promoted 0, queued now 0";
        assert!(line.contains(want), "{line}");
        assert_eq!(texw.paced_set.take_window_line(), None, "a new window");
    }

    #[test]
    fn a_queued_slot_moves_up_when_paced_again_from_an_active_draw_283() {
        let mut texw = texw_with_budget(5, 2);
        pace_placed_slot(&mut texw, 0x1000, false, false);
        pace_placed_slot(&mut texw, 0x8020, false, true);
        pace_placed_slot(&mut texw, 0x1020, false, false);
        assert_eq!(texw.paced_set.bucket_of(0x8020), Some(3), "not drawn yet");
        // A later Execute binds its table and the slot is paced again, its fallback gone.
        texw.active_root_ranges.push((0x8000, 0x9000));
        pace_placed_slot(&mut texw, 0x8020, false, false);
        assert_eq!(texw.paced_set.bucket_of(0x8020), Some(0));
        assert_eq!(texw.paced_set.len(), 3);
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 5, true);
        assert_eq!(retry_slots, vec![0x8020, 0x1000]);
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 6, true);
        // Drained once: its stale bucket-3 entry is skipped.
        assert_eq!(retry_slots, vec![0x8020, 0x1000, 0x1020]);
        assert!(texw.paced_set.is_empty());
    }

    /// Under budget nothing is paced: the drain is a no-op that marks no frame, promotes nothing
    /// and logs nothing, as before #283.
    #[test]
    fn under_budget_the_queue_stays_empty_and_the_drain_does_nothing_283() {
        let mut texw = TexWatch::default();
        texw.active_root_ranges.push((0x8000, 0x9000));
        assert!(!texw.index_placed_over_budget_for(1, 0x8020));
        let (mut uncache, mut retry_slots) = (Vec::new(), Vec::new());
        drain_paced_slots(&mut texw, &mut uncache, &mut retry_slots, 1, true);
        assert!(uncache.is_empty() && retry_slots.is_empty());
        assert_eq!(texw.paced_pop_frame, None);
        assert_eq!(texw.paced_set.take_window_line(), None);
    }

    #[test]
    fn small_paced_textures_are_at_most_256_kib_283() {
        use super::placed_bytes_at_most;
        let cap = crate::pacedq::SMALL_PACED_MAX_BYTES;
        // RGBA8 256x256 is exactly 256 KiB; its second mip passes it.
        assert!(placed_bytes_at_most(&desc(3, 256, 256, 1, 1, 28), cap));
        assert!(!placed_bytes_at_most(&desc(3, 256, 256, 1, 2, 28), cap));
        // BC7 512x512: 256 KiB of 16-byte blocks.
        assert!(placed_bytes_at_most(&desc(3, 512, 512, 1, 1, 98), cap));
        assert!(!placed_bytes_at_most(&desc(3, 2048, 2048, 1, 12, 98), cap));
        let lut = desc(2, 13, 1, 1, 1, 28);
        let tiny = crate::texwatch::TINY_PLACED_MAX_BYTES;
        assert_eq!(
            placed_bytes_at_most(&lut, tiny),
            super::is_tiny_placed(&lut)
        );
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

    /// Needs a Vulkan device. Every further slot of a paced texture is queued and answered
    /// without the full write path; one with budget headroom is not.
    #[test]
    fn further_slots_of_a_paced_texture_skip_the_full_write_233() {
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
        assert_eq!(be.res.texw.paced_set.live_order(), vec![a, b]);
        assert!(be.res.images.is_empty());
        assert!(be.desc.uncache.is_empty(), "a null slot's words stay cached until the queue drains");
        // A UAV write is never answered here.
        assert_eq!(be.write_placed_texture_slot(a, Some(1), true, &words, &rest, address), None);
        // Active-draw headroom (#210): the full path makes it.
        be.set_active_root_tables(&[a]);
        assert_eq!(be.write_placed_texture_slot(a, Some(1), false, &words, &rest, address), None);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

//! Buffer views in descriptor slots: the storage/uniform descriptor, its raw twin, its texel form
//! and the t255 stride table (moved out of lib.rs unchanged, 2026-11-27, to keep lib.rs under its
//! allowlisted size).

use crate::*;

/// Encodes one `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` descriptor (`tlas_addr == 0` -> null).
pub(crate) fn as_blob(dbx: &ash::ext::descriptor_buffer::Device, dsz: u64, tlas_addr: u64) -> crate::Blob {
    let mut out = crate::Blob::new(dsz);
    let g = vk::DescriptorGetInfoEXT::default()
        .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
        .data(vk::DescriptorDataEXT { acceleration_structure: tlas_addr });
    unsafe { dbx.get_descriptor(&g, &mut out) };
    out
}

/// Returns whether a buffer view starting at `at` satisfies `view_align` and (when `typed`)
/// `texel_align`.
#[inline]
pub(crate) fn buffer_view_aligned(at: u64, typed: bool, view_align: u64, texel_align: u64) -> bool {
    at.is_multiple_of(view_align) && (!typed || at.is_multiple_of(texel_align))
}

impl VulkanBackend {
    /// Initializes every slot of binding 7 (`AS_BINDING`) with the null AS descriptor.
    pub(crate) fn null_fill_as(&mut self) -> Result<(), String> {
        let Some((boff, dsz, cnt)) = self.rtas.desc_layout() else {
            return Ok(());
        };
        let blob = as_blob(&self.desc.dbx, dsz, 0);
        let total = u64::from(cnt) * dsz;
        let db = self.desc.dbuf0.buf;
        if blob.iter().all(|&b| b == 0) {
            return self.one_shot_timed(|cb| unsafe { self.vk.cmd_fill_buffer(cb, db, boff, total, 0) });
        }
        let sz = blob.len() as u64;
        let chunk = (STAGE_SIZE / sz) * sz;
        let mut done = 0;
        while done < total {
            let n = chunk.min(total - done);
            for i in 0..(n / sz) {
                unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), self.desc.stage.ptr.add((i * sz) as usize), sz as usize) };
            }
            let sb = self.desc.stage.buf;
            self.one_shot_timed(|cb| unsafe {
                self.vk.cmd_copy_buffer(cb, sb, db, &[vk::BufferCopy { src_offset: 0, dst_offset: boff + done, size: n }])
            })?;
            done += n;
        }
        Ok(())
    }

    /// Writes `tlas_addr` (0 = null) to binding 7 (`AS_BINDING`) at heap slot `index` in GPU setup
    /// command order so live descriptor buffers never swap in an unsubmitted TLAS address ahead of
    /// in-flight work.
    pub(crate) fn write_as_slot(&mut self, index: u32, tlas_addr: u64) {
        self.write_as_slots(&[index], tlas_addr);
    }

    /// Writes `tlas_addr` (0 = null) to binding 7 (`AS_BINDING`) across all `slots` in one setup
    /// command batch with a single trailing descriptor-buffer barrier.
    pub(crate) fn write_as_slots(&mut self, slots: &[u32], tlas_addr: u64) {
        if slots.is_empty() {
            return;
        }
        let Some((boff, dsz, cnt)) = self.rtas.desc_layout() else {
            return;
        };
        if slots.iter().all(|&s| s >= cnt) {
            return;
        }
        let blob = as_blob(&self.desc.dbx, dsz, tlas_addr);
        let dbuf = self.desc.dbuf0.buf;
        let st = self.desc.strides.as_ref().map(|b| b.buf);
        let stride_word = if tlas_addr != 0 { fmt::VIEW_AS } else { 0u32 };
        let _ = self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
            for &index in slots {
                if index < cnt {
                    let off = boff + u64::from(index) * dsz;
                    d.dev.cmd_update_buffer(cb, dbuf, off, &blob);
                }
                if let Some(st_buf) = st
                    && u64::from(index) < SLOT_STRIDES_COUNT
                {
                    d.dev.cmd_update_buffer(cb, st_buf, u64::from(index) * 4, &stride_word.to_le_bytes());
                }
            }
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT | vk::AccessFlags2::MEMORY_READ)];
            d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
        });
    }

    /// Prunes a stale ray-tracing structure view binding on `index` when overwritten by a non-AS
    /// view or explicit null, clearing `AS_BINDING` (binding 7) only when the slot was tracked.
    #[inline]
    pub(crate) fn clear_structure_view_slot(&mut self, index: u32) {
        if self.rtas.active_structure_views() > 0 && self.rtas.clear_structure_view(index) {
            self.write_as_slot(index, 0);
        }
    }

    /// Maps a flat descriptor slot index back to its guest virtual slot address across all live heaps.
    #[inline]
    pub(crate) fn slot_addr_of(&self, index: u32) -> Option<u64> {
        crate::slotwrite::slot_addr_of_heaps(&self.desc.view_heaps, index)
    }

    /// Nulls whichever image descriptor binding (`0` SRV or `1` UAV) was active before a slot stopped showing an image.
    #[inline]
    pub(crate) fn null_cleared_image_binding(&mut self, index: u32) {
        let was_uav = self.desc.uav_image_slots.remove(index);
        let nb = self.desc.null_blobs[usize::from(was_uav)];
        self.queue_desc(u32::from(was_uav), index, &nb);
    }

    /// Updates `uav_image_slots` / `read_hooks` when writing an image view and nulls the opposite binding on SRV <-> UAV swaps.
    #[inline]
    pub(crate) fn update_img_binding_bits(&mut self, index: u32, srv: bool, had_img: bool) {
        self.update_img_binding_bits_ordered(index, srv, had_img, false);
    }

    /// Updates `uav_image_slots` and nulls the vacated SRV/UAV binding when switching view kind,
    /// routing through GPU-ordered `dbuf0` writes when `gpu_ordered` is set.
    fn update_img_binding_bits_ordered(&mut self, index: u32, srv: bool, had_img: bool, gpu_ordered: bool) {
        if srv {
            if self.desc.uav_image_slots.remove(index) {
                let nb = self.desc.null_blobs[1];
                if gpu_ordered {
                    self.queue_desc_gpu_ordered(1, index, &nb);
                } else {
                    self.queue_desc(1, index, &nb);
                }
            }
        } else {
            if had_img && !self.desc.uav_image_slots.contains(index) {
                let nb = self.desc.null_blobs[0];
                if gpu_ordered {
                    self.queue_desc_gpu_ordered(0, index, &nb);
                } else {
                    self.queue_desc(0, index, &nb);
                }
            }
            self.desc.uav_image_slots.insert(index);
            // INVARIANT (#117, #197): Do not insert `read_hooks` unconditionally for every UAV
            // image; `texback_slot` / `twin` / `exact` manage `read_hooks`, while `FastCommit` +
            // `SlotPrepSnap` maintain `uav_image_slots` directly so buffer overwrites stay parallel.
        }
    }

    /// Finalizes a resolved image descriptor write across fresh/non-fresh paths.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_resolved_tex_write(
        &mut self,
        addr: u64,
        index: u32,
        srv: bool,
        prev_had_img: bool,
        resource: u64,
        image: vk::Image,
        view: vk::ImageView,
        known_placed: bool,
        gpu_ordered: bool,
    ) {
        let binding = if srv { 0 } else { 1 };
        // INVARIANT (#201): Only arm texback_slot once hold_new_keep_prev commits a live UAV descriptor.
        self.texback_slot(index, (!srv).then_some(resource));
        self.update_img_binding_bits_ordered(index, srv, prev_had_img, gpu_ordered);
        let blob = self.img_blob(binding, view);
        if srv && crate::optlayout::mode() == 2 && self.res.opt_layout_images.contains(&image) {
            self.desc.slot_view.insert(index, ash::vk::Handle::as_raw(view));
        }
        if gpu_ordered {
            self.queue_desc_gpu_ordered(binding, index, &blob);
        } else {
            self.queue_desc(binding, index, &blob);
        }
        self.show_image(index, Some(image));
        if known_placed || self.res.placed_keys.contains_key(&resource) || self.evictable(resource) || self.res.images.get(&resource).is_some_and(|i| i.depth) {
            self.slot_set(index, Some(resource));
        } else if self.res.slot_img.get(index as usize).copied().unwrap_or(0) != 0 {
            self.slot_set(index, None);
        }
        self.slot_read_hooks(addr, index);
        self.end_fast_slot(addr);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_buffer_view(&mut self, index: u32, slot_addr: u64, srv: bool, base: u64, rsize: u64, format: u32, first: u64, num: u64, stride: u32, raw: bool) {
        self.write_buffer_view_at(index, slot_addr, None, srv, base, rsize, format, first, num, stride, raw)
    }

    /// Decodes a buffer SRV/UAV view range and writes its buffer, raw twin, and (if typed) texel
    /// descriptors; unaligned views (including typed views failing `texel_align` even when
    /// `view_align` passes) route through [`Self::exact_view`] before [`Self::exact_texel`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_buffer_view_at(&mut self, index: u32, slot_addr: u64, fast_idx: Option<u32>, srv: bool, base: u64, rsize: u64, format: u32, first: u64, num: u64, stride: u32, raw: bool) {
        crate::watch::bind(index, slot_addr, srv, base, rsize, first, num, stride, self.rec.cur_pipeline);
        // One `locate_span` for the view, its raw twin and its texel form (`write_buffer`; where
        // it is not located, address 0, not aligned or not committed, the twin and the texel form
        // read null with the slot).
        let decoded = crate::slotplan::decode_buf_desc(srv, format, first, num, stride, raw, base, rsize);
        let (at, len, entry, texel, typed) = match decoded {
            Some(d) => (d.at, d.len, d.entry, d.texel, d.texel.is_some()),
            None => (0, 0, 0, None, false),
        };
        // VKB_WATCH_SHADER: the decoded view next to its description (`watch_dump`).
        if !self.desc.slot_dbg.is_empty()
            && let Some(d) = self.desc.slot_dbg.get_mut(&index) {
                d.push_str(&format!(" => buffer {at:#x}+{len:#x} entry {entry:#x}"));
            }
        let kind = if srv { 0 } else { 1 };
        // INVARIANT (#207): Any typed view failing `texel_align` (even when `texel_align >
        // view_align` and `at % view_align == 0`) must attach an `exact_view` home in
        // `write_buffer_at` before `exact_texel` runs, or `exact.home_of(index)` is `None`.
        if !self.write_buffer_at(index, slot_addr, fast_idx, kind, at, len, entry, false, true, texel, false) && typed {
            self.exact_texel(index, srv, format);
        }
    }

    /// A ray-tracing structure's view: nothing to bind (the walking programs read the structure's
    /// nodes by address, through the views over the title window), but the view's address is the structure's: what a
    /// program gets when it takes the address of the view at this slot (user words 0x101/0x102 and
    /// the stride table's address entries), as for a buffer view (`write_buffer`).
    ///
    /// Mirrors boxon-gpu-vk `descriptor/host.rs` `view_address` (9a9091d1): a shader or
    /// placed shader view of dimension 11 gives words 4-5, `None` (0) when they are 0; any other
    /// view its buffer range's start. Before, such a view fell to the texture path with resource 0:
    /// a null image view and address 0, so the programs walked title address 0.
    // INVARIANT (#202): Sentinel in view_addr distinguishing BOXON_RT=0 nulled structure views
    // from unset/corrupt 0 view addresses (user word 0x101).
    pub(crate) const RT_NULLED_VIEW_ADDR: u64 = u64::MAX;

    /// Maps a `view_addr` word to `(addr, from_rt_nulled)` (#202).
    #[inline(always)]
    pub(crate) fn decode_user_view_addr(raw: u64) -> (u64, bool) {
        if raw == Self::RT_NULLED_VIEW_ADDR { (0, true) } else { (raw, false) }
    }

    pub(crate) fn write_structure_view(&mut self, index: u32, slot_addr: u64, at: u64, words: &[u32]) {
        let rt_on = crate::config_overlay::rt_enabled();
        let eff_at = if rt_on { at } else { 0 };
        let stored_at = if !rt_on && at != 0 { Self::RT_NULLED_VIEW_ADDR } else { eff_at };
        self.desc.view_addr.insert(slot_addr, stored_at);
        self.rtas.register_structure_view(index, eff_at, self.present_no);
        let tlas_addr = if eff_at != 0 { self.rtas.tlas_address_for(eff_at).unwrap_or(0) } else { 0 };
        self.write_as_slot(index, tlas_addr);
        let st = self.desc.strides.as_ref().map(|b| b.buf).filter(|_| u64::from(index) < SLOT_STRIDES_COUNT);
        if let Some(st) = st {
            // The entries `slot_reset` owed are these.
            if self.desc.stride_owed == Some(index) {
                self.desc.stride_owed = None;
            }
            if eff_at != 0 {
                self.desc.buffer_slots.insert(index);
            }
            let stride_word = if tlas_addr != 0 { fmt::VIEW_AS } else { 0u32 };
            self.queue_write(st, u64::from(index) * 4, &stride_word.to_le_bytes());
            self.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &eff_at.to_le_bytes());
        }
        if !rt_on && at != 0 {
            self.note("structure view nulled (BOXON_RT=0)", || format!("slot {index} at {at:#x}"));
        } else if eff_at == 0 {
            self.fail("structure view without an address (null)", || format!("slot {index} words {:x?}", &words[..words.len().min(8)]));
        } else {
            self.note("census: structure view, its Location is the view's address", || format!("slot {index} at {eff_at:#x} words {:x?}", &words[..words.len().min(8)]));
        }
        self.write_null_slot(index);
    }

    /// SSBO (binding 4 read-only/5 read-write) or, for a CBV, UBO (6) + raw twin; fills the stride table.
    /// `twin`, `texel`: the raw twin and the texel form too (`descjob::Ctx::buf_view`). Its located part
    /// is a job (`descjob`): made aside while an Execute's slots are, else now (`now`: always now).
    /// False when the slot was nulled (or given an exact copy); true when it wrote a view or the job
    /// was collected.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_buffer(&mut self, index: u32, slot_addr: u64, kind: u32, addr: u64, len: u64, entry: u32, cbv: bool, twin: bool, texel: Option<(bool, u32)>, now: bool) -> bool {
        self.write_buffer_at(index, slot_addr, None, kind, addr, len, entry, cbv, twin, texel, now)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_buffer_at(&mut self, index: u32, slot_addr: u64, fast_idx: Option<u32>, kind: u32, addr: u64, len: u64, entry: u32, cbv: bool, twin: bool, texel: Option<(bool, u32)>, now: bool) -> bool {
        static COVER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        if let Some(c) = *COVER.get_or_init(|| crate::envc!("VKB_COVER").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()))
            && !cbv && addr <= c && c < addr + len {
                eprintln!("[cover] {} view slot {index} {addr:#x}+{len:#x} covers {c:#x} (pipeline {:#x})", if kind == 0 { "SRV" } else { "UAV" }, self.rec.cur_pipeline);
            }
        if fast_idx.is_some() {
            self.desc.view_addr.insert_at(slot_addr, fast_idx, addr);
        } else {
            self.desc.view_addr.insert(slot_addr, addr);
        }
        // The stride table first: a slot that ends up null below must not keep the previous view's
        // entry (vk18: a null CBV kept 0x80000008, sending its reads down the typed-buffer path).
        // boxon-gpu-vk `write_view_address`: a buffer view's title address (where it begins), 0 for a
        // constant view. Written here where the view is nulled or copied below, else by its job.
        let st = self.desc.strides.as_ref().map(|b| b.buf).filter(|_| u64::from(index) < SLOT_STRIDES_COUNT);
        let va = if cbv { 0 } else { addr };
        let mut had_buf = false;
        if st.is_some() {
            // The entries `slot_reset` owed are these.
            if self.desc.stride_owed == Some(index) {
                self.desc.stride_owed = None;
                had_buf = true;
            }
            if va != 0 || entry != 0 {
                self.desc.buffer_slots.insert(index);
            } else {
                had_buf |= self.desc.buffer_slots.remove(index);
            }
        }
        let stride_now = |be: &mut Self| {
            if let Some(st) = st {
                be.queue_write(st, u64::from(index) * 4, &entry.to_le_bytes());
                be.queue_write(st, VIEW_ADDRESSES + u64::from(index) * 8, &va.to_le_bytes());
            }
        };
        // A view of address 0 (a null CBV, an unset buffer view) or a 0-element storage/texel view
        // reads as null, as the D3D12 path's "buffer None"; returning without a write left the
        // slot's previous descriptor in place (#203).
        // INVARIANT (#312): a UAV buffer view can be written by the GPU, so its pages are never
        // mirrored (a later write would make the mirror stale without a copy hook).
        if !cbv && kind == 1 && len > 0 {
            self.shadow_gpu_written(addr, len);
        }
        let min_unit = if cbv {
            0
        } else if let Some((_, format)) = texel {
            u64::from(fmt::dxgi(format, false).map_or(4, |f| f.1))
        } else {
            4
        };
        if addr == 0 || len < min_unit {
            if entry != 0 {
                stride_now(self);
            } else if had_buf {
                self.desc.stride_owed = Some(index);
            }
            if addr == 0 && self.hot_counts.record_addr_zero() {
                self.note("buffer view of address 0 (null)", || format!("slot {index} len {len}"));
            }
            let already_null = u64::from(index) < SLOT_STRIDES_COUNT
                && !self.desc.non_null_slots.contains(index)
                && !had_buf
                && entry == 0
                && !self.desc.image_slots.contains(index)
                && !self.desc.read_hooks.contains(index);
            if !already_null {
                self.write_null_slot(index);
            }
            return false;
        }
        // A view that does not meet its descriptor alignment (`view_align`, or `texel_align` when
        // typed) is no buffer the GPU can take in place (bound in place, writes landed on the
        // dword below: over the title's objects at 0xd00000000 for the stale words 0xd00000007 ...,
        // the w24/w27 crash). The console reads it from that very byte (a buffer descriptor's base
        // is a byte address): it gets a copy of its bytes, copied before every op that reads it,
        // an unordered one written back where changed (`exact_view`); over no title memory it is
        // null.
        if !buffer_view_aligned(addr, texel.is_some(), self.view_align(), self.texel_align()) {
            if va != 0 || entry != 0 || had_buf {
                stride_now(self);
            }
            self.write_null_slot(index);
            if u64::from(index) >= SLOT_STRIDES_COUNT {
                self.fail("buffer view not on 4 bytes past the twinned slots (null)", || format!("slot {index} {addr:#x}"));
                return false;
            }
            let kind = if cbv { exact::ExactKind::Constant } else if kind == 0 { exact::ExactKind::Shader } else { exact::ExactKind::Unordered };
            self.desc.read_hooks.insert(index);
            self.exact_view(index, exact::Key { addr, len, kind });
            return false;
        }
        self.desc.non_null_slots.insert(index);
        let entry_opt = st.and_then(|_| (va != 0 || entry != 0 || had_buf).then_some(entry));
        let job = descjob::BufJob { index, kind: kind as u8, cbv, twin, addr, len, texel, entry: entry_opt, clear_img: false };
        let made = self.run_job(descjob::Job::Buf(job), now);
        if made == descjob::Located::Uncommitted {
            let c = self.tm.as_ref().is_some_and(|t| t.is_committed(addr, 1));
            let (what, pipe) = (if cbv { "CBV" } else if kind == 0 { "SRV" } else { "UAV" }, self.rec.cur_pipeline);
            let tl = umem::timeline::hole("buffer view over no title memory", addr);
            self.note(descjob::uncommitted_kind(addr), || format!("{what} {addr:#x} len {len} tm_committed {c} slot {index} pipeline {pipe:#x} {tl}"));
            if !self.sync.batch {
                eprintln!("[uncommitted-view] {} slot {index} {addr:#x}+{len:#x} (pipeline {:#x})", if kind == 0 { "SRV" } else { "UAV" }, self.rec.cur_pipeline);
            }
        }
        made == descjob::Located::Yes
    }

    /// Offset alignment of a storage or uniform buffer view (a CBV is both: binding 6 and its raw twin). RADV: 4.
    pub(crate) fn view_align(&self) -> u64 {
        let l = &self.d.limits;
        l.min_storage_buffer_offset_alignment.max(l.min_uniform_buffer_offset_alignment).max(4)
    }

    /// Offset alignment of a texel buffer view.
    pub(crate) fn texel_align(&self) -> u64 {
        self.d.limits.min_texel_buffer_offset_alignment.max(4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::{ExactKind, Homes, Key};

    #[test]
    fn typed_view_misaligned_for_texel_align_routes_to_exact_home() {
        let (view_align, texel_align) = (4, 16);
        assert!(buffer_view_aligned(0x1004, false, view_align, texel_align));
        assert!(!buffer_view_aligned(0x1004, true, view_align, texel_align));
        assert!(buffer_view_aligned(0x1010, true, view_align, texel_align));
        assert!(!buffer_view_aligned(0x1002, false, view_align, texel_align));
        assert!(!buffer_view_aligned(0x1002, true, view_align, texel_align));

        let mut homes = Homes::default();
        let off = homes.attach(7, Key { addr: 0x1004, len: 64, kind: ExactKind::Shader }, 1).unwrap();
        assert_eq!(off % texel_align, 0);
        assert_eq!(homes.home_of(7).map(|(_, o)| o), Some(off));
    }
}

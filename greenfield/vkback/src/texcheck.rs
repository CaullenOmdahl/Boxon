//! Live diagnostic (`<VKB_LIVE_SHOT>.texcheck`): do the textures filled from title memory hold what
//! that memory holds now? For every GPU-filled texture some slot shows, the detile pass runs again
//! from title memory into one readback buffer and the image is copied into another with the same
//! regions; the two are compared per subresource. A texture that differs while not marked dirty
//! is stale (a write was not seen); one that matches but looks wrong on screen is wrong upstream
//! (the title memory itself, or how it is viewed). RenderDoc shows the image, not our detile of the
//! title's bytes at that moment, hence this. Owner: textures agent; remove once the texture refresh is
//! proven (no stale textures in a world run).
use crate::{VulkanBackend, GPU_FILLED};
use ash::vk;

/// Bytes compared per submission.
const BATCH: u64 = 256 << 20;

impl VulkanBackend {
    /// Runs the check; returns the report lines. Writes the worst textures' two contents to
    /// `<dir>/texcheck-<id>-{title,image}.bin`.
    pub fn tex_check(&mut self, dir: &std::path::Path) -> Vec<String> {
        let mut out = vec![];
        // Not device_wait_idle: submissions held behind the title's waits never finish (t2 hung here).
        self.flush_setup();
        // The fill ring stays out of it: its pieces are tagged with the next timeline serial, which
        // no submission here reaches, so a full ring waited forever (t3 hung here). Each fill gets a
        // staging buffer of its own (in `temps`, freed per batch).
        let ring = self.res.fill_ring.take();
        let live = std::mem::replace(&mut self.live, false);
        // Cap checked textures so <VKB_LIVE_SHOT>.texcheck completes in ~1s instead of scanning all live textures;
        // owner: runtime/textures, removal: once texcheck itself is removed.
        let limit = std::env::var("VKB_TEXCHECK_LIMIT").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let mut ids: Vec<u64> = self
            .res
            .tex_keys
            .iter()
            .filter(|(id, (_, v))| *v == GPU_FILLED && self.res.img_slots.get(id).is_some_and(|s| !s.is_empty()) && self.res.fill_info.contains_key(id))
            .map(|(&id, _)| id)
            .collect();
        let total_shown = ids.len();
        if limit > 0 && ids.len() > limit {
            ids.sort_unstable();
            ids.truncate(limit);
        }
        let (mut same, mut differ, mut differ_dirty, mut failed) = (0u64, 0u64, 0u64, 0u64);
        let mut worst: Vec<(f64, u64)> = vec![];
        let mut i = 0;
        while i < ids.len() {
            // One batch: fills prepared, readback buffers made, one submission, compare.
            let (mut temps, mut work) = (vec![], vec![]);
            let mut batch: Vec<(u64, crate::dev::Buf, crate::dev::Buf, u64)> = vec![];
            let mut bytes = 0u64;
            while i < ids.len() && bytes < BATCH {
                let id = ids[i];
                i += 1;
                let (Some(img), Some(info)) = (self.res.images.get(&id).copied(), self.res.fill_info.get(&id).cloned()) else { continue };
                let n0 = work.len();
                if !matches!(self.gpu_fill_prepare(&img, &info, None, &mut temps, &mut work, false, true), Ok(crate::fill::Prepared::Yes)) || work.len() != n0 + 1 {
                    failed += 1;
                    continue;
                }
                self.res.gpu_filled -= 1;
                let len = work[n0].bytes;
                let (Ok(a), Ok(b)) = (self.d.buffer(len, vk::BufferUsageFlags::TRANSFER_DST, true), self.d.buffer(len, vk::BufferUsageFlags::TRANSFER_DST, true)) else {
                    work.pop();
                    failed += 1;
                    continue;
                };
                bytes += len;
                batch.push((id, a, b, len));
            }
            let layout = self.pipes.detile.1;
            let r = self.one_shot_timed(|cb| unsafe {
                let d = &self.d;
                crate::fill::record_detile(d, layout, cb, &work);
                for (w, (_, a, b, len)) in work.iter().zip(&batch) {
                    d.dev.cmd_copy_buffer(cb, w.lin, a.buf, &[vk::BufferCopy { src_offset: w.lin_off, dst_offset: 0, size: *len }]);
                    let regions: Vec<_> = w.regions.iter().map(|r| r.buffer_offset(r.buffer_offset - w.lin_off)).collect();
                    d.dev.cmd_copy_image_to_buffer(cb, w.image, vk::ImageLayout::GENERAL, b.buf, &regions);
                }
                let bar = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[bar], &[], &[]);
            });
            if let Err(e) = r {
                out.push(format!("texcheck: submission failed: {e}"));
                break;
            }
            for (w, (id, a, b, len)) in work.iter().zip(batch) {
                let info = self.res.fill_info[&id].clone();
                let (ta, tb) = unsafe { (std::slice::from_raw_parts(a.ptr, len as usize), std::slice::from_raw_parts(b.ptr, len as usize)) };
                // Per subresource: bytes that differ (only those the image holds).
                let mut per = vec![];
                let mut total = (0u64, 0u64);
                let img = self.res.images[&id];
                for s in info.subresources.iter().filter(|s| img.level(s.mip).is_some() && s.layer < img.layers) {
                    let (o, n) = (s.offset as usize, s.size as usize);
                    if o + n > ta.len() {
                        continue;
                    }
                    let d = ta[o..o + n].iter().zip(&tb[o..o + n]).filter(|(x, y)| x != y).count();
                    total.0 += d as u64;
                    total.1 += n as u64;
                    if d != 0 {
                        per.push(format!("m{}l{} {:.0}%", s.mip, s.layer, 100.0 * d as f64 / n.max(1) as f64));
                    }
                }
                let dirty = self.res.texw.dirty.contains(&id);
                if total.0 == 0 {
                    same += 1;
                } else {
                    if dirty {
                        differ_dirty += 1;
                    } else {
                        differ += 1;
                    }
                    let frac = total.0 as f64 / total.1.max(1) as f64;
                    let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { unreachable!() };
                    out.push(format!(
                        "texcheck: {id:#x} differs {:.1}%{} at {address:#x}+{tiled_bytes:#x} fmt {} {}x{}x{} mips {} layers {} {:?}: {}",
                        frac * 100.0,
                        if dirty { " (dirty)" } else { "" },
                        info.format,
                        info.width,
                        info.height,
                        info.depth,
                        info.mips,
                        info.layers,
                        info.tiling,
                        per.join(" ")
                    ));
                    worst.push((frac, id));
                    if worst.len() <= 6 {
                        let _ = std::fs::write(dir.join(format!("texcheck-{id:x}-title.bin")), ta);
                        let _ = std::fs::write(dir.join(format!("texcheck-{id:x}-image.bin")), tb);
                    }
                }
                let _ = w;
                self.d.free_buf(a);
                self.d.free_buf(b);
            }
            for t in temps {
                self.d.free_buf(t);
            }
        }
        self.res.fill_ring = ring;
        self.live = live;
        let checked_label = if ids.len() < total_shown {
            format!("{} of {total_shown}", ids.len())
        } else {
            format!("{total_shown}")
        };
        out.push(format!(
            "texcheck: {checked_label} textures shown and GPU-filled: same {same}, differ {differ} (not dirty) + {differ_dirty} (dirty, refill pending), not checked {failed}",
        ));
        out
    }
}

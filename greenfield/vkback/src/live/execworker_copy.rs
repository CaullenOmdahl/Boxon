//! Copy recording helpers split out of `live/execworker.rs` to stay under the module line cap.

use super::*;

impl<'a, 'b> WorkerCtx<'a, 'b> {
    pub(super) fn copy_memory_range(&mut self, mut dst: u64, mut src: u64, mut len: u64) {
        self.pin_va(dst, len);
        self.pin_va(src, len);
        self.pre_op("op: copy");
        while len > 0 {
            let (Some(d), Some(s)) = (
                self.snap.tm.and_then(|t| t.locate(dst)),
                self.snap.tm.and_then(|t| t.locate(src)),
            ) else {
                self.fail("memory copy over memory that is not committed", format!("{dst:#x} <- {src:#x}"));
                return;
            };
            let n = len.min(d.remaining).min(s.remaining);
            self.cur_tape().push(Op::CopyBuffer(
                s.buffer,
                d.buffer,
                vec![vk::BufferCopy { src_offset: s.offset, dst_offset: d.offset, size: n }],
            ));
            // INVARIANT (#312): a mirror over the copied destination is refreshed in the same
            // command buffer, from the same source bytes, so a same-Execute draw sees them; the
            // caller's `out.dirty` puts the transfer->shader barrier before the next draw/dispatch.
            if let Some(sh) = self.snap.srv_shadow {
                for o in sh.gpu_copy(dst, n) {
                    self.cur_tape().push(Op::CopyBuffer(
                        s.buffer,
                        o.buf,
                        vec![vk::BufferCopy { src_offset: s.offset + o.sub_off, dst_offset: o.shadow_off, size: o.len }],
                    ));
                }
            }
            dst += n;
            src += n;
            len -= n;
        }
        self.out.dirty = true;
    }

    pub(super) fn copy_resource(&mut self, dst: u64, src: u64) {
        if let (Some(&(db, dsz)), Some(&(sb, ssz))) = (self.snap.buffers.get(&dst), self.snap.buffers.get(&src)) {
            self.copy_memory_range(db, sb, dsz.min(ssz));
            return;
        }
        let (Some(&d), Some(&s)) = (self.snap.images.get(&dst), self.snap.images.get(&src)) else {
            return;
        };
        self.pre_op("op: copy");
        let ext = |i: &crate::Img| match i.desc.dimension {
            4 => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height, depth: u32::from(i.desc.depth_or_array) },
            _ => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height.max(1), depth: 1 },
        };
        let regions: Vec<_> = (0..d.mips.min(s.mips))
            .map(|m| {
                let sub = |i: &crate::Img| {
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect_of(i.fmt, true))
                        .mip_level(m)
                        .layer_count(i.layers.min(d.layers))
                };
                let e = ext(&s);
                vk::ImageCopy::default()
                    .src_subresource(sub(&s))
                    .dst_subresource(sub(&d))
                    .extent(vk::Extent3D {
                        width: (e.width >> m).max(1),
                        height: (e.height >> m).max(1),
                        depth: (e.depth >> m).max(1),
                    })
            })
            .collect();
        let plan = crate::optlayout::CopyLayouts::plan(s.image, s.opt_layout, d.image, d.opt_layout);
        let tape = self.cur_tape();
        tape.img_barriers2(plan.pre_barriers());
        tape.push(Op::CopyImage(s.image, plan.src_layout, d.image, plan.dst_layout, regions));
        tape.img_barriers2(plan.post_barriers());
        self.out.dirty = true;
    }

    pub(super) fn copy_texture_region(&mut self, pc: &PreparedTexCopy) {
        self.pre_op("op: copy");
        match *pc {
            PreparedTexCopy::BufToImg { src_buf, dst_img, dst_opt, region, .. } => {
                let tape = self.cur_tape();
                if dst_opt {
                    tape.img_barriers2(&[crate::optlayout::to_transfer_dst(dst_img, false)]);
                }
                tape.push(Op::CopyBufferToImage(
                    src_buf,
                    dst_img,
                    crate::optlayout::transfer_dst_layout(dst_opt),
                    vec![region],
                ));
                if dst_opt {
                    tape.img_barriers2(&[crate::optlayout::from_transfer_dst(dst_img)]);
                }
            }
            PreparedTexCopy::ImgToImg { src_img, src_opt, dst_img, dst_opt, region, .. } => {
                let plan = crate::optlayout::CopyLayouts::plan(src_img, src_opt, dst_img, dst_opt);
                let tape = self.cur_tape();
                tape.img_barriers2(plan.pre_barriers());
                tape.push(Op::CopyImage(
                    src_img,
                    plan.src_layout,
                    dst_img,
                    plan.dst_layout,
                    vec![region],
                ));
                tape.img_barriers2(plan.post_barriers());
            }
            PreparedTexCopy::Resolve { src_img, src_opt, dst_img, dst_opt, region, .. } => {
                let plan = crate::optlayout::CopyLayouts::plan(src_img, src_opt, dst_img, dst_opt);
                let tape = self.cur_tape();
                tape.img_barriers2(plan.pre_barriers());
                tape.push(Op::ResolveImage(
                    src_img,
                    plan.src_layout,
                    dst_img,
                    plan.dst_layout,
                    vec![region],
                ));
                tape.img_barriers2(plan.post_barriers());
            }
        }
        self.out.dirty = true;
    }
}

pub(in crate::live::execpar) fn resolve_dry_ok(be: &crate::VulkanBackend, dst: u64, src: u64, format: u32) -> bool {
    let (Some(d), Some(s)) = (be.res.images.get(&dst), be.res.images.get(&src)) else {
        return false;
    };
    !s.depth
        && !d.depth
        && s.fmt == d.fmt
        && !(fmt::is_vk_integer(s.fmt) && !fmt::is_integer(format))
        && !be.twin_newer_any(dst)
        && !be.twin_newer_any(src)
        && !be.res.texw.deferred.contains(&dst)
        && !be.res.texw.deferred.contains(&src)
}

pub(in crate::live::execpar) fn prepare_resolve_call(
    be: &mut crate::VulkanBackend,
    call_idx: u32,
    dst: u64,
    dst_sub: u32,
    src: u64,
    src_sub: u32,
    format: u32,
) -> Option<PreparedTexCopy> {
    let (Some(&d), Some(&s)) = (be.res.images.get(&dst), be.res.images.get(&src)) else {
        return None;
    };
    if s.depth || d.depth || s.fmt != d.fmt || (fmt::is_vk_integer(s.fmt) && !fmt::is_integer(format)) {
        return None;
    }
    be.gpu_wrote(dst);
    be.twin_copy_use(dst, src);
    let (ss, ds) = (crate::copysub::sub_layers(s.fmt, s.mips, s.layers, src_sub), crate::copysub::sub_layers(d.fmt, d.mips, d.layers, dst_sub));
    let ext = crate::copysub::resolve_extent((s.desc.width as u32, s.desc.height), (d.desc.width as u32, d.desc.height), ss.mip_level, ds.mip_level);
    let region = vk::ImageResolve::default().src_subresource(ss).dst_subresource(ds).extent(ext);
    Some(PreparedTexCopy::Resolve { call_idx, src_img: s.image, src_opt: s.opt_layout, dst_img: d.image, dst_opt: d.opt_layout, region })
}

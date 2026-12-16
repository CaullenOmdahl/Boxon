//! Draw, dispatch, push-constant, pipeline-bind, and clear recording helpers split out of
//! `live/execworker.rs` to stay under the module line cap.

use super::*;

impl<'a, 'b> crate::draw::PushEnv for WorkerCtx<'a, 'b> {
    #[inline]
    fn list_rec(&self) -> &crate::listrec::ListRec {
        self.rec
    }

    #[inline]
    fn strides_addr(&self) -> Option<u64> {
        self.snap.strides_addr
    }

    #[inline]
    fn zero_buf_addr(&self) -> Option<u64> {
        self.snap.zero_buf.map(|z| z.1)
    }

    #[inline]
    fn resolve_root_va(&mut self, guest_addr: u64) -> Option<u64> {
        self.device_addr_cached(guest_addr)
    }

    #[inline]
    fn view_heap_origin(&self) -> Option<u64> {
        self.cur_view_heap_origin
    }

    #[inline]
    fn mem_base(&self) -> u32 {
        self.snap.mem_base
    }

    #[inline]
    fn view_addr_raw(&mut self, addr: u64) -> u64 {
        self.snap.view_addr.get_shared(addr)
    }

    #[inline]
    fn threads_x(&self) -> u32 {
        self.threads_x
    }

    #[inline]
    fn push_note(&mut self, what: &'static str, detail: impl FnOnce() -> String) {
        self.note(what, detail);
    }

    #[inline]
    fn push_fail(&mut self, what: &'static str, detail: impl FnOnce() -> String) {
        self.fail(what, detail());
    }
}

impl<'a, 'b> WorkerCtx<'a, 'b> {
    pub(super) fn bind_cached(&mut self, bp: vk::PipelineBindPoint, pipeline: vk::Pipeline, layout: vk::PipelineLayout) {
        let i = usize::from(bp == vk::PipelineBindPoint::COMPUTE);
        let cb = self.local_cb;
        if self.bound.0 != cb {
            self.bound = (cb, [vk::Pipeline::null(); 2], [vk::PipelineLayout::null(); 2]);
            self.desc_bound = [false; 2];
            self.last_quad = None;
            self.rec.list_state.set.cb = vk::CommandBuffer::null();
        }
        if self.bound.1[i] != pipeline {
            self.cur_tape().push(Op::BindPipeline(bp, pipeline));
            self.bound.1[i] = pipeline;
        }
        if !self.desc_bound[i] {
            let addrs = self.snap.dbuf_addrs;
            self.cur_tape().push(Op::BindDescriptors(bp, layout, addrs));
            self.bound.2[i] = layout;
            self.desc_bound[i] = true;
        } else if self.bound.2[i] != layout {
            // INVARIANT (layout-dedup): all title pipeline layouts share identical descriptor set
            // layouts for sets 0 & 1 and identical `[0..256, ALL]` push-constant ranges; only set 2
            // (immutable static samplers) can differ across deduplicated layouts, so switching
            // layouts only needs `vkCmdBindDescriptorBufferEmbeddedSamplersEXT` for set 2.
            self.cur_tape().push(Op::BindEmbeddedSamplers(bp, layout));
            self.bound.2[i] = layout;
        }
    }

    #[inline]
    fn push_block(&mut self, stage: Stage, trs: &[crate::shader::Translated]) -> ([u32; 64], usize) {
        crate::draw::build_push_block(self, stage, trs)
    }

    #[inline]
    pub(super) fn lookup_pipe(&mut self, id: u64) -> (Option<&'a crate::Pipe>, Option<&'a frame::gfx::GraphicsState>) {
        if self.cached_pipe.0 != id {
            let b = self.snap.built.get(&id);
            let g = self.snap.pipelines.get(&id).and_then(|p| p.graphics.as_deref());
            self.cached_pipe = (id, b, g);
        }
        (self.cached_pipe.1, self.cached_pipe.2)
    }

    fn census_draw(&mut self, pipe: u64, g: Option<&frame::gfx::GraphicsState>) {
        let Some(g) = g else { return };
        let n = (g.rt_count as usize).min(8).min(self.rec.targets.len());
        let vkf = |f: u32, depth: bool| fmt::dxgi(f, depth).map_or(vk::Format::UNDEFINED, |f| f.0);
        for i in 0..n {
            let have = self.cur_rt_fmts[i];
            if have == vk::Format::UNDEFINED {
                continue;
            }
            let (made, host) = (vkf(g.rt_formats[i], false), vkf(g.host_rt_formats[i], false));
            if have != made {
                let rtf = g.rt_formats[i];
                self.note(
                    "census: target view format differs from the pipeline's",
                    || format!("pipeline {pipe:#x} rt {i}: pipeline {rtf} {made:?}, view {have:?}"),
                );
            }
            if have != host {
                let (rtf, hrtf) = (g.rt_formats[i], g.host_rt_formats[i]);
                self.note(
                    "census: target view the PE side's stand-in format would have mismatched",
                    || format!("pipeline {pipe:#x} rt {i}: title {rtf} host {hrtf} {host:?}, view {have:?}"),
                );
            }
        }
        if self.rec.depth_target.is_some() {
            let have = self.cur_depth_fmt;
            let (made, host) = (vkf(g.depth_format, true), vkf(g.host_depth_format, true));
            if have != vk::Format::UNDEFINED && have != made {
                let df = g.depth_format;
                self.note(
                    "census: depth view format differs from the pipeline's",
                    || format!("pipeline {pipe:#x}: pipeline {df} {made:?}, view {have:?}"),
                );
            }
            if have != vk::Format::UNDEFINED && host != have {
                let (df, hdf) = (g.depth_format, g.host_depth_format);
                self.note(
                    "census: depth view the PE side's stand-in format would have mismatched",
                    || format!("pipeline {pipe:#x}: title {df} host {hdf} {host:?}, view {have:?}"),
                );
            }
        }
    }

    pub(super) fn draw_call(&mut self, call: DrawCall) {
        let call_kind_mesh = matches!(call, DrawCall::Mesh { .. } | DrawCall::Indirect { kind: IndirectKind::DispatchMesh, .. });
        let id = self.rec.cur_pipeline;
        let (built_opt, g) = self.lookup_pipe(id);
        let Some(built) = built_opt else {
            self.flush_dgc_run();
            self.fail("graphics pipeline unavailable", format!("{id:#x}"));
            return;
        };
        self.census_draw(id, g);
        let (trs, pipeline, layout, vb_slots, has_root_uav, rect_gs) = (&built.trs, built.pipeline, built.layout, &built.vb_slots, built.has_root_uav, built.rect_gs);
        // INVARIANT (#468): Fast-path continuation absorbs push-only same-pipeline draws into the
        // open DGC run without repeating pass/bind/dynamic/VB/IB setup. Any disqualifier flushes
        // the open run before any new op is pushed onto the tape.
        if self.dgc_try_continue_draw(id, trs, has_root_uav, &call) {
            return;
        }
        self.pre_op("op: draw");
        let (words_buf, words_len) = self.push_block(Stage::Graphics, trs);
        let can_reuse = self.same_pass();
        let mut ext = vk::Extent2D { width: 0, height: 0 };
        // The pass's shading-rate attachment (#214): kept with an open pass, decided at the start of a new one.
        let pass_vrs;
        if can_reuse {
            ext = self.pass_open.as_ref().unwrap().3;
            pass_vrs = self.pass_open.as_ref().unwrap().4;
        } else {
            let n_colors = self.rec.targets.len();
            let mut colors = [vk::RenderingAttachmentInfo::default(); 8];
            let mut att_layers = u32::MAX;
            let mut pass_opt = crate::optlayout::PassOptImgs::default();
            // reason: `i` also indexes `cur_rt_views` and `rec.targets`, and names the attachment in the failure.
            #[allow(clippy::needless_range_loop)]
            for i in 0..n_colors {
                let Some(att) = self.cur_rt_views[i] else {
                    self.fail("color target unavailable", format!("{:#x}", self.rec.targets[i].resource));
                    return;
                };
                ext = att.ext;
                att_layers = att_layers.min(att.layers);
                if att.opt_layout {
                    pass_opt.push(att.image);
                }
                colors[i] = vk::RenderingAttachmentInfo::default()
                    .image_view(att.view)
                    .image_layout(crate::optlayout::attachment_layout(att.opt_layout))
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
            }
            let mut depth_att = None;
            let mut has_stencil = false;
            if self.rec.depth_target.is_some() {
                let Some(att) = self.cur_depth_att else {
                    self.fail("depth target unavailable", String::new());
                    return;
                };
                ext = att.ext;
                att_layers = att_layers.min(att.layers);
                has_stencil = att.has_stencil;
                depth_att = Some(
                    vk::RenderingAttachmentInfo::default()
                        .image_view(att.view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::STORE),
                );
            }
            let mut ri = vk::RenderingInfo::default()
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: ext })
                .layer_count(if att_layers == u32::MAX { 1 } else { att_layers })
                .color_attachments(&colors[..n_colors]);
            if let Some(d) = depth_att.as_ref() {
                ri = ri.depth_attachment(d);
                if has_stencil {
                    ri = ri.stencil_attachment(d);
                }
            }
            if self.snap.debug_labels {
                self.cur_tape().push_bytes(c"pass: draw".to_bytes_with_nul(), |at, len| Op::BeginLabel {
                    at,
                    len,
                    color: [0.25, 0.65, 0.95, 1.0],
                });
            }
            // INVARIANT (#313): Transition bound opt_layout color targets to COLOR_ATTACHMENT_OPTIMAL
            // before begin_rendering_vrs; end_pass transitions them back to SHADER_READ_ONLY_OPTIMAL.
            if !pass_opt.is_empty() {
                let (bars, n) = pass_opt.begin_barriers();
                self.cur_tape().img_barriers2(&bars[..n]);
            }
            let want = crate::dev::vrs::want_attachment(self.rec.vrs_att, &self.snap.vrs, crate::config_overlay::vrs_mode());
            let (pv, vrs_pass) = crate::dev::vrs::begin_pass(want, ext, &self.snap.vrs);
            pass_vrs = pv;
            self.cur_tape().begin_rendering_vrs(&ri, vrs_pass);
            let mut rts = [TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8];
            let n = self.rec.targets.len().min(8);
            rts[..n].copy_from_slice(&self.rec.targets[..n]);
            self.pass_open = Some((rts, n as u8, self.rec.depth_target, ext, pass_vrs, pass_opt));
        }
        let (vp_buf, sc_buf, n_vp) = viewport::rects(&self.rec.viewports, &self.rec.scissors, ext);
        let (vp, sc) = (&vp_buf[..n_vp], &sc_buf[..n_vp]);
        let topo = pipestate::topology(self.rec.topology);
        self.bind_cached(vk::PipelineBindPoint::GRAPHICS, pipeline, layout);
        self.out.pstate.pipeline = id;
        let cb = self.local_cb;
        let vrs = crate::dev::vrs::draw_rate(self.rec.shading_rate, self.rec.shading_rate_image, &self.snap.vrs, crate::config_overlay::vrs_mode(), pass_vrs);
        unsafe {
            self.rec.list_state.record(
                &mut self.out.cbs[self.cur_cb_idx],
                cb,
                g,
                topo,
                call_kind_mesh,
                vp,
                sc,
                vrs,
                &mut self.out.pstate,
            );
        }
        self.rec.list_state.set.pipeline(!call_kind_mesh && pipejob::strides_dynamic(vb_slots.len()));
        if !call_kind_mesh {
            for &s in &**vb_slots {
                let vv = self.rec.vertex_views[s as usize];
                let (buf, off, size, stride) = match vv.and_then(|v| self.span(v.address, u64::from(v.size), "vertex buffer past its buffer object run").map(|l| (l, v))) {
                    Some((l, v)) => (l.buffer, l.offset, u64::from(v.size).min(l.remaining), u64::from(v.stride)),
                    None => {
                        let (a, tl) = (vv.map(|v| v.address), vv.map_or(String::new(), |v| umem::timeline::hole("vertex buffer over no title memory", v.address)));
                        self.fail("vertex buffer over memory that is not committed", format!("slot {s} {a:x?} {tl}"));
                        match self.snap.zero_buf {
                            Some((zb, _, zsz)) => (zb, 0, zsz, 0),
                            None => continue,
                        }
                    }
                };
                if self.rec.list_state.set.vertex_changed(s, buf, off, size, stride) {
                    self.cur_tape().push(Op::BindVertexBuffer {
                        first: s,
                        buf,
                        offset: off,
                        size: Some(size),
                        stride: Some(stride),
                    });
                }
            }
        }
        if matches!(call, DrawCall::Indexed { .. } | DrawCall::Indirect { kind: IndirectKind::DrawIndexed, .. }) {
            let iv = self
                .rec
                .index_view
                .and_then(|v| self.span(v.address, u64::from(v.size), "index buffer past its buffer object run").map(|l| (l, v)));
            match iv {
                Some((l, v)) => {
                    let (ty, isz) = if v.format == 57 { (vk::IndexType::UINT16, 2) } else { (vk::IndexType::UINT32, 4) };
                    let size = u64::from(v.size).min(l.remaining) / isz * isz;
                    match (self.snap.has_m5, self.snap.zero_buf.map(|z| z.0)) {
                        (true, _) if size > 0 => {
                            if self.rec.list_state.set.index_changed(l.buffer, l.offset, size, ty) {
                                self.cur_tape().push(Op::BindIndexBuffer2(l.buffer, l.offset, size, ty));
                            }
                        }
                        (true, Some(z)) => {
                            self.fail("index buffer of size 0 (zero indices)", format!("{:#x}", v.address));
                            if self.rec.list_state.set.index_changed(z, 0, isz, ty) {
                                self.cur_tape().push(Op::BindIndexBuffer2(z, 0, isz, ty));
                            }
                        }
                        _ => {
                            let (va, vs) = (v.address, v.size);
                            self.note("index buffer bound without a size (no maintenance5)", || format!("{va:#x}+{vs:#x}"));
                            if self.rec.list_state.set.index_changed(l.buffer, l.offset, u64::MAX, ty) {
                                self.cur_tape().push(Op::BindIndexBuffer(l.buffer, l.offset, ty));
                            }
                        }
                    }
                }
                None => {
                    let a = self.rec.index_view.map(|v| v.address);
                    let tl = a.map_or(String::new(), |a| umem::timeline::hole("index buffer over no title memory", a));
                    self.fail("index buffer over memory that is not committed", format!("{a:x?} {tl}"));
                    self.end_pass();
                    return;
                }
            }
        }
        let quad_on = crate::config_overlay::quad_sample_fades();
        let quad_val = crate::spv_pass::quadmask::push_value(self.rec.quad_sample_mask, quad_on);
        let quad = crate::spv_pass::quadmask::push_bytes(self.rec.quad_sample_mask, quad_on);
        // INVARIANT (#468): All pass/pipeline/descriptor/dynamic/VB/IB setup is already taped above.
        // Either open a new DGC run holding this first draw (deferring push+draw until flush), or
        // emit the normal `Op::Push` + quad mask + `Op::Draw*` immediately.
        if !self.dgc_try_open_draw(id, pipeline, layout, rect_gs, words_buf, words_len, quad, quad_val, &call) {
            let words = &words_buf[..words_len];
            let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
            self.cur_tape().push_bytes(bytes, |at, len| Op::Push {
                layout,
                stages: vk::ShaderStageFlags::ALL,
                offset: 0,
                at,
                len,
            });
            if bytes.len() > crate::spv_pass::quadmask::PUSH_OFFSET as usize {
                self.last_quad = None;
            }
            // INVARIANT (#215): as `draw.rs`: cached per command buffer (all title pipeline layouts
            // share the identical `[0..256, ALL]` push range; reset on CB/foreign-layout change).
            if self.last_quad != Some(quad_val) {
                self.cur_tape().push_bytes(&quad, |at, len| Op::Push {
                    layout,
                    stages: vk::ShaderStageFlags::ALL,
                    offset: crate::spv_pass::quadmask::PUSH_OFFSET,
                    at,
                    len,
                });
                self.last_quad = Some(quad_val);
            }
            let op = match call {
                DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                    Op::DrawIndexed(index_count, instance_count, start_index, base_vertex, start_instance)
                }
                DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                    Op::Draw(vertex_count, instance_count, start_vertex, start_instance)
                }
                DrawCall::Mesh { x, y, z } => Op::DrawMesh(x, y, z),
                DrawCall::Indirect { kind: IndirectKind::Draw, buffer, offset } => Op::DrawIndirect(buffer, offset, 1, 16),
                DrawCall::Indirect { kind: IndirectKind::DrawIndexed, buffer, offset } => Op::DrawIndexedIndirect(buffer, offset, 1, 20),
                DrawCall::Indirect { buffer, offset, .. } => Op::DrawMeshIndirect(buffer, offset, 1, 12),
            };
            self.cur_tape().push(op);
        }
        self.out.dirty = true;
        if has_root_uav {
            self.record_pro_root_uavs(Stage::Graphics, trs);
        }
        self.out.draws += 1;
        self.out.prev_pipe = id;
    }

    pub(super) fn dispatch_call(&mut self, direct: Option<(u32, u32, u32)>, indirect: Option<(vk::Buffer, u64)>) {
        self.flush_dgc_run();
        let id = self.rec.cur_pipeline;
        let Some(built) = self.lookup_pipe(id).0 else {
            self.fail("compute pipeline unavailable", format!("{id:#x}"));
            return;
        };
        let (tr, pipeline, layout) = (&built.trs, built.pipeline, built.layout);
        let mut direct = direct;
        if let Some(threads) = self.rec.counted_threads.take() {
            let Some(size) = tr.first().and_then(|t| t.threads) else {
                self.fail("dispatch counted in threads without the program's group size (dropped)", format!("{id:#x}"));
                return;
            };
            direct = Some((
                threads[0].div_ceil(size[0].max(1)),
                threads[1].div_ceil(size[1].max(1)),
                threads[2].div_ceil(size[2].max(1)),
            ));
            self.threads_x = threads[0];
        }
        self.pre_op("op: dispatch");
        let (words_buf, words_len) = self.push_block(Stage::Compute, tr);
        let words = &words_buf[..words_len];
        self.threads_x = 0;
        self.bind_cached(vk::PipelineBindPoint::COMPUTE, pipeline, layout);
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
        self.cur_tape().push_bytes(bytes, |at, len| Op::Push {
            layout,
            stages: vk::ShaderStageFlags::ALL,
            offset: 0,
            at,
            len,
        });
        if bytes.len() > crate::spv_pass::quadmask::PUSH_OFFSET as usize {
            self.last_quad = None;
        }
        match (direct, indirect) {
            (Some((x, y, z)), _) => self.cur_tape().push(Op::Dispatch(x, y, z)),
            (_, Some((b, o))) => self.cur_tape().push(Op::DispatchIndirect(b, o)),
            _ => {}
        }
        self.out.dirty = true;
        self.record_pro_root_uavs(Stage::Compute, tr);
        self.out.dispatches += 1;
        self.out.prev_pipe = id;
    }

    pub(super) fn record_pro_root_uavs(&mut self, stage: Stage, trs: &[crate::shader::Translated]) {
        if self.clamp_pro_idx.is_none() {
            return;
        }
        for tr in trs {
            for (c, slot) in &tr.roots {
                if *c == 'u'
                    && let Some(a) = self.rec.root_view(stage, *slot).filter(|&a| a != 0)
                        && self.ws.pro_root_uavs.last() != Some(&a) {
                            self.ws.pro_root_uavs.push(a);
                        }
            }
        }
    }

    fn clear_rects_pass(&mut self, res: u64, att: ResolvedAtt, aspect: vk::ImageAspectFlags, value: vk::ClearValue, rects: &[vk::Rect2D], stencil_too: bool) {
        if rects.is_empty() {
            self.fail("clear rects: all outside the subresource (nothing cleared)", format!("{res:#x}"));
            return;
        }
        self.note(
            "clear rects: part of a target cleared (vkCmdClearAttachments)",
            || format!("{res:#x} {} rects, first {:?}, extent {}x{}", rects.len(), rects[0], att.ext.width, att.ext.height),
        );
        let layers = if att.layers == u32::MAX { 1 } else { att.layers.max(1) };
        self.end_pass();
        let opt_color = aspect.contains(vk::ImageAspectFlags::COLOR) && att.opt_layout;
        let a_info = vk::RenderingAttachmentInfo::default()
            .image_view(att.view)
            .image_layout(crate::optlayout::attachment_layout(opt_color))
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let colors = [a_info];
        let mut ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: att.ext })
            .layer_count(layers);
        if aspect.contains(vk::ImageAspectFlags::COLOR) {
            ri = ri.color_attachments(&colors);
        } else {
            ri = ri.depth_attachment(&colors[0]);
            if stencil_too {
                ri = ri.stencil_attachment(&colors[0]);
            }
        }
        let clear = vec![vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: value }];
        let cr: Vec<vk::ClearRect> = rects.iter().map(|&rect| vk::ClearRect { rect, base_array_layer: 0, layer_count: layers }).collect();
        let tape = self.cur_tape();
        if opt_color {
            tape.img_barriers2(&[crate::optlayout::to_color_attachment(att.image)]);
        }
        tape.begin_rendering(&ri);
        tape.push(Op::ClearAttachments(clear, cr));
        tape.push(Op::EndRendering);
        if opt_color {
            tape.img_barriers2(&[crate::optlayout::from_color_attachment(att.image)]);
        }
        self.out.dirty = true;
    }

    pub(super) fn clear_color(&mut self, pc: &PreClearCall, color: [f32; 4], rects: &[Rect]) {
        let t = pc.target;
        self.clear_att = Some(t.resource);
        self.pre_op("op: clear");
        let Some(img) = self.snap.images.get(&t.resource) else {
            self.fail("clear of a target without image", format!("{:#x}", t.resource));
            return;
        };
        let (image, dim, opt_layout) = (img.image, img.desc.dimension, img.opt_layout);
        let sub = snap_target_sub(self.snap.images, &t);
        let (mip, layer, layers) = match sub {
            Some((_, _, m, l, n, ..)) if dim != 4 => (m, l, n),
            Some((_, _, m, ..)) => (m, 0, 1),
            None => (0, 0, 1),
        };
        let view_fmt = sub.map_or(vk::Format::UNDEFINED, |s| s.1);
        let c = crate::clear::color_value(view_fmt, color);
        if let (Some(s), Some(att)) = (sub, pc.att)
            && let Some(r) = crate::clear::clip(rects, s.5) {
                self.clear_rects_pass(t.resource, att, vk::ImageAspectFlags::COLOR, vk::ClearValue { color: c }, &r, false);
                return;
            }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(layers);
        let tape = self.cur_tape();
        if opt_layout {
            tape.img_barriers2(&[crate::optlayout::to_transfer_dst(image, false)]);
        }
        tape.push(Op::ClearColor(image, crate::optlayout::transfer_dst_layout(opt_layout), c, vec![range]));
        if opt_layout {
            tape.img_barriers2(&[crate::optlayout::from_transfer_dst(image)]);
        }
        self.out.dirty = true;
    }

    /// A UAV clear Stage 1 resolved (`PreClearCall::uav`): the same two commands as
    /// `VulkanBackend::clear_unordered`, taped. Always one `op: copy` (what `SyncStep::Copy`
    /// simulated), also when there is nothing to write.
    pub(super) fn clear_uav(&mut self, pc: &PreClearCall) {
        use crate::uavclear::UavPlan;
        let Some(plan) = pc.uav.as_ref() else { return };
        if let UavPlan::Buffer(b) = plan {
            for &(addr, len) in &b.runs {
                self.pin_va(addr, len);
            }
        }
        self.pre_op("op: copy");
        match plan {
            UavPlan::Nothing | UavPlan::Skip(_) => {}
            UavPlan::Image(c) => match &c.part {
                None => {
                    self.cur_tape().push(Op::ClearColor(c.image, vk::ImageLayout::GENERAL, c.value, vec![c.range]));
                    self.out.dirty = true;
                }
                Some(p) => {
                    let att = ResolvedAtt { view: p.view, image: c.image, opt_layout: false, ext: p.extent, layers: p.layers, has_stencil: false };
                    self.clear_rects_pass(c.id, att, vk::ImageAspectFlags::COLOR, vk::ClearValue { color: c.value }, &p.rects, false);
                }
            },
            UavPlan::Buffer(b) => {
                for &(addr, len) in &b.runs {
                    if let Some(sh) = self.snap.srv_shadow {
                        sh.gpu_written(addr, len);
                    }
                    let (mut at, mut left) = (addr, len);
                    while left > 0 {
                        let Some(l) = self.snap.tm.and_then(|t| t.locate(at)) else {
                            self.fail("UAV clear over memory that is not committed", format!("{at:#x}"));
                            return;
                        };
                        let n = left.min(l.remaining) & !3;
                        if n == 0 || l.offset % 4 != 0 {
                            self.fail("UAV clear over a mapping piece that is not 4-byte aligned", format!("{at:#x}"));
                            return;
                        }
                        self.cur_tape().push(Op::FillBuffer(l.buffer, l.offset, n, b.pattern));
                        at += n;
                        left -= n;
                    }
                }
                self.out.dirty = true;
            }
        }
    }

    pub(super) fn clear_depth(&mut self, pc: &PreClearCall, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) {
        let t = pc.target;
        self.clear_att = Some(t.resource);
        self.pre_op("op: clear");
        let Some(img) = self.snap.images.get(&t.resource) else {
            self.fail("clear of a target without image", format!("{:#x}", t.resource));
            return;
        };
        let (image, stencil_fmt) = (img.image, fmt::has_stencil(img.fmt));
        let mut aspect = vk::ImageAspectFlags::empty();
        if flags & 1 != 0 {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if flags & 2 != 0 && stencil_fmt {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let sub = snap_target_sub(self.snap.images, &t);
        let (mip, layer, layers) = sub.map_or((0, 0, 1), |(_, _, m, l, n, ..)| (m, l, n));
        let c = vk::ClearDepthStencilValue { depth, stencil: u32::from(stencil) };
        if let (Some(s), Some(att)) = (sub, pc.att)
            && let Some(r) = crate::clear::clip(rects, s.5) {
                self.clear_rects_pass(t.resource, att, aspect, vk::ClearValue { depth_stencil: c }, &r, stencil_fmt);
                return;
            }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(layers);
        self.cur_tape().push(Op::ClearDepth(image, vk::ImageLayout::GENERAL, c, vec![range]));
        self.out.dirty = true;
    }
}

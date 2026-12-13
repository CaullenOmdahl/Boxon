//! Draw, dispatch, and push-constant block recording on `VulkanBackend`.

use crate::fmt;
use crate::pipejob;
use crate::pipestate;
use crate::shader::Translated;
use crate::viewport;
use crate::{DrawCall, RECT_SLOT, RECT_SLOTS};
use ash::vk;
use frame::backend::Stage;
use frame::indirect::IndirectKind;

/// Read/diagnostic environment shared by [`build_push_block`] across `VulkanBackend`
/// (serial) and `WorkerCtx` (parallel Stage 2).
pub(crate) trait PushEnv {
    /// Returns the active command-list binding state.
    fn list_rec(&self) -> &crate::listrec::ListRec;
    /// Device address of `SLOT_STRIDES` (`('s', 255)`).
    fn strides_addr(&self) -> Option<u64>;
    /// Fallback zero-buffer device address when a root VA is unbound/uncommitted.
    fn zero_buf_addr(&self) -> Option<u64>;
    /// Translates and transiently pins guest root-view address `guest_addr`.
    fn resolve_root_va(&mut self, guest_addr: u64) -> Option<u64>;
    /// Origin VA of the currently bound descriptor heap (`kind == 0`).
    fn view_heap_origin(&self) -> Option<u64>;
    /// Title memory GPU base (user word `0x100`).
    fn mem_base(&self) -> u32;
    /// Reads the raw tracked descriptor-view address word at table byte address `addr`.
    fn view_addr_raw(&mut self, addr: u64) -> u64;
    /// Counted thread X dimension for `DispatchX` (user word `0x106`).
    fn threads_x(&self) -> u32;
    /// Emits a non-fatal diagnostic note without formatting unless recorded.
    fn push_note(&mut self, what: &'static str, detail: impl FnOnce() -> String);
    /// Emits a failure diagnostic when a shader input falls back to 0 or unknown user word.
    fn push_fail(&mut self, what: &'static str, detail: impl FnOnce() -> String);
}

impl PushEnv for crate::VulkanBackend {
    #[inline]
    fn list_rec(&self) -> &crate::listrec::ListRec {
        &self.rec
    }

    #[inline]
    fn strides_addr(&self) -> Option<u64> {
        self.desc.strides.as_ref().map(|b| b.addr)
    }

    #[inline]
    fn zero_buf_addr(&self) -> Option<u64> {
        self.desc.zero_buf.as_ref().map(|z| z.addr)
    }

    #[inline]
    fn resolve_root_va(&mut self, guest_addr: u64) -> Option<u64> {
        let d = self.tm.as_ref().and_then(|t| t.device_address(guest_addr))?;
        self.res.pins.pin_transient(guest_addr, 65536);
        Some(d)
    }

    #[inline]
    fn view_heap_origin(&self) -> Option<u64> {
        self.rec
            .bound_heaps
            .iter()
            .filter_map(|i| self.desc.heaps.get(i))
            .find(|x| x.kind == 0)
            .map(|x| x.view_origin())
    }

    #[inline]
    fn mem_base(&self) -> u32 {
        self.desc.mem_base
    }

    #[inline]
    fn view_addr_raw(&mut self, addr: u64) -> u64 {
        self.desc.view_addr.get(addr)
    }

    #[inline]
    fn threads_x(&self) -> u32 {
        self.pipes.threads_x
    }

    #[inline]
    fn push_note(&mut self, what: &'static str, detail: impl FnOnce() -> String) {
        self.note(what, detail);
    }

    #[inline]
    fn push_fail(&mut self, what: &'static str, detail: impl FnOnce() -> String) {
        self.fail(what, detail);
    }
}

/// Builds the 256-byte push-constant word block for `trs` at `stage`.
// INVARIANT (#186): Single push-constant/root-VA/Heap::view_origin/user-word builder
// shared by VulkanBackend (serial) and WorkerCtx (parallel).
pub(crate) fn build_push_block<E: PushEnv>(
    env: &mut E,
    stage: Stage,
    trs: &[Translated],
) -> ([u32; 64], usize) {
    let mut w = [0u32; 64];
    let mut len = 0;
    for tr in trs {
        build_push_one(env, stage, tr, &mut w);
        len = len.max(tr.push_base as usize + 2 * tr.roots.len() + tr.user_dwords as usize);
    }
    if len > 64 {
        env.push_note("push block does not fit 256 bytes", || format!("{len} words"));
    }
    (w, len.min(64))
}

/// Populates push-constant words for one translated shader stage `tr` into `w`.
pub(crate) fn build_push_one<E: PushEnv>(
    env: &mut E,
    stage: Stage,
    tr: &Translated,
    w: &mut [u32],
) {
    let pipe = env.list_rec().cur_pipeline;
    for (i, (c, slot)) in tr.roots.iter().enumerate() {
        let va = match (*c, *slot) {
            ('s', 255) => env.strides_addr(),
            _ => match env.list_rec().root_view(stage, *slot) {
                Some(a) => match env.resolve_root_va(a) {
                    Some(d) => Some(d),
                    None => {
                        let (c, slot) = (*c, *slot);
                        env.push_fail("root view over memory that is not committed", || {
                            format!("{c}{slot} = {a:#x}")
                        });
                        None
                    }
                },
                None => {
                    let (c, slot) = (*c, *slot);
                    env.push_fail("root view not set", || format!("{c}{slot}"));
                    None
                }
            },
        };
        // A root view with nothing behind it reads/writes a zeroed scratch buffer instead of address 0 (a GPU fault).
        let va = va.or_else(|| env.zero_buf_addr()).unwrap_or(0);
        if va == 0 {
            let (c, slot) = (*c, *slot);
            env.push_fail("address 0 handed to the GPU: root view (no zero buffer)", || {
                format!("pipeline {pipe:#x} {c}{slot}")
            });
        }
        let at = tr.push_base as usize + 2 * i;
        if at + 1 < w.len() {
            w[at] = va as u32;
            w[at + 1] = (va >> 32) as u32;
        }
    }
    let base = tr.push_base as usize + 2 * tr.roots.len();
    let origin = env.view_heap_origin();
    for u in &tr.user_words {
        let v = match u.root {
            0 => env.list_rec().root_const(stage, u.slot, u.dword),
            2 => match (env.list_rec().root_table(stage, u.slot), origin) {
                (Some(t), Some(o)) => t.wrapping_sub(o) as u32,
                (Some(t), None) => t as u32,
                (None, Some(_)) => (crate::RAW_TWIN - 1) << 5,
                (None, None) => 0,
            },
            r if r >= 6 => match r - 6 {
                0x100 => {
                    let mb = env.mem_base();
                    if mb == 0 {
                        env.push_fail(
                            "address 0 handed to the GPU: memory base (user word 0x100)",
                            || format!("pipeline {pipe:#x}"),
                        );
                    }
                    mb
                }
                k @ (0x101 | 0x102) => {
                    let t = env.list_rec().root_table(stage, u.slot).unwrap_or(0);
                    let (a, rt_nulled) = crate::VulkanBackend::decode_user_view_addr(
                        env.view_addr_raw(t + u64::from(u.dword) * 4),
                    );
                    if a == 0 && k == 0x101 {
                        let dword = u.dword;
                        if rt_nulled {
                            env.push_note(
                                "view address 0 from nulled structure view (BOXON_RT=0)",
                                || format!("pipeline {pipe:#x} table {t:#x} dword {dword}"),
                            );
                        } else {
                            env.push_fail(
                                "address 0 handed to the GPU: view address (user word 0x101)",
                                || format!("pipeline {pipe:#x} table {t:#x} dword {dword}"),
                            );
                        }
                    }
                    if k == 0x101 { a as u32 } else { (a >> 32) as u32 }
                }
                0x103 => 0,
                0x106 => env.threads_x(),
                k @ (0x104 | 0x105) => {
                    let set = env.list_rec().root_view(stage, u.slot);
                    let a = set.unwrap_or(0);
                    if a == 0 && k == 0x104 {
                        let slot = u.slot;
                        if set.is_some() {
                            env.push_note(
                                "root view address 0 bound by the title (user word 0x104)",
                                || format!("pipeline {pipe:#x} slot {slot}"),
                            );
                        } else {
                            env.push_fail(
                                "address 0 handed to the GPU: root address never set (user word 0x104)",
                                || format!("pipeline {pipe:#x} slot {slot}"),
                            );
                        }
                    }
                    if k == 0x104 { a as u32 } else { (a >> 32) as u32 }
                }
                k => {
                    env.push_fail("host user word unknown", || format!("{k:#x}"));
                    0
                }
            },
            r => {
                env.push_fail("user word kind not filled", || format!("root code {r}"));
                0
            }
        };
        if base + (u.index as usize) < w.len() {
            w[base + u.index as usize] = v;
        }
    }
}

impl crate::VulkanBackend {
    fn record_pro_root_uavs(&mut self, stage: Stage, trs: &[Translated]) {
        if self.sync.clamp_pro.is_none() {
            return;
        }
        for tr in trs {
            for (c, slot) in &tr.roots {
                if *c == 'u'
                    && let Some(a) = self.rec.root_view(stage, *slot)
                        && a != 0 && self.sync.pro_root_uavs.last() != Some(&a) {
                            self.sync.pro_root_uavs.push(a);
                        }
            }
        }
    }

    /// The push block the shader expects: root descriptor VAs, then user data.
    pub(crate) fn push_block(&mut self, stage: Stage, trs: &[Translated]) -> ([u32; 64], usize) {
        build_push_block(self, stage, trs)
    }

    pub(crate) fn draw_call(&mut self, call: DrawCall) {
        let t0 = crate::tick::Tick::now();
        self.draw_call_inner(call);
        self.pf("rec: draw/dispatch recording (incl. pipeline build, pre_op)", t0);
    }

    fn draw_call_inner(&mut self, call: DrawCall) {
        let call_kind_mesh = matches!(call, DrawCall::Mesh { .. } | DrawCall::Indirect { kind: IndirectKind::DispatchMesh, .. });
        let Some(cb) = self.sync.cb else { return };
        let id = self.rec.cur_pipeline;
        if self.skip_listed(id) {
            self.note("pipeline skipped (skip list)", || format!("{id:#x}"));
            return;
        }
        if let Err(e) = self.build_pipeline(id) {
            self.fail("graphics pipeline unavailable", || e.to_string());
            return;
        }
        self.census_draw();
        let built = &self.pipes.built[&id];
        let has_root_uav = built.has_root_uav;
        let (trs, pipeline, layout, rect_gs, vb_slots, vb_floats) =
            (built.trs.clone(), built.pipeline, built.layout, built.rect_gs, built.vb_slots.clone(), built.vb_floats);
        // Rectangles (topology 17) without the geometry stage that completes them (`rect_stage`):
        // as boxon-gpu-vk's `draw` without one. Direct ones are expanded below; indexed ones are not
        // drawn (draw.rs `draw_indexed`: "indexed rectangles not drawn"); indirect ones are drawn as
        // their first triangle when the pipeline has no per-vertex inputs, else not at all
        // (draw.rs `indirect`, `made_rects`).
        if self.rec.topology == 17 && !rect_gs && !call_kind_mesh {
            let inputs = !vb_slots.is_empty();
            match call {
                DrawCall::Indexed { .. } => {
                    self.fail("indexed rectangles not drawn (no geometry stage)", || format!("pipeline {id:#x}"));
                    return;
                }
                DrawCall::Indirect { .. } if inputs => {
                    self.fail("indirect rectangles with vertex inputs not drawn (no geometry stage)", || format!("pipeline {id:#x}"));
                    return;
                }
                DrawCall::Indirect { .. } => self.fail("indirect rectangles drawn as their first triangle (no geometry stage)", || format!("pipeline {id:#x}")),
                _ => {}
            }
        }
        let cb = self.pre_op(cb, "op: draw");
        if self.rec.topology == 17 && !rect_gs && !call_kind_mesh && self.sync.precise && self.sync.sync_stats.pending.any() {
            self.end_pass(cb);
            self.barrier_since(cb);
        }
        let (words_buf, words_len) = self.push_block(Stage::Graphics, &trs);
        let words = &words_buf[..words_len];
        if self.qstats {
            eprintln!("[draw push] pipeline {id:#x} words {words:x?} heap start {:#x?}", self.rec.bound_heaps.iter().filter_map(|i| self.desc.heaps.get(i)).map(|x| (x.kind, x.start)).collect::<Vec<_>>());
        }
        if self.watched(id) {
            self.watch_dump(id, words);
        }
        let keep = self.sync.precise && !self.qstats;
        let can_reuse = keep && self.same_pass() && !(self.rec.topology == 17 && !rect_gs);
        let (mut colors, mut ext, mut att_layers, mut depth_att, mut has_stencil) =
            (Vec::new(), vk::Extent2D { width: 0, height: 0 }, u32::MAX, None, false);
        // The pass's shading-rate attachment (#214): kept with an open pass, decided at the start of a new one.
        let mut pass_vrs = crate::dev::vrs::PassVrs::default();
        let mut pass_opt = crate::optlayout::PassOptImgs::default();
        if can_reuse {
            ext = self.sync.pass_open.as_ref().unwrap().2;
            pass_vrs = self.sync.pass_open.as_ref().unwrap().3;
            pass_opt = self.sync.pass_open.as_ref().unwrap().4;
        } else {
            for i in 0..self.rec.targets.len() {
                let r = self.rec.targets[i].resource;
                if !self.touched.contains(&r) {
                    self.touched.push(r);
                }
            }
            if let Some(d) = self.rec.depth_target
                && !self.touched.contains(&d.resource) {
                    self.touched.push(d.resource);
                }
            colors.reserve(self.rec.targets.len());
            for i in 0..self.rec.targets.len() {
                let t = self.rec.targets[i];
                if !self.res.images.contains_key(&t.resource) && self.null_target(&t, &mut colors) {
                    continue;
                }
                let opt_img = self.res.images.get(&t.resource).filter(|im| im.opt_layout).map(|im| im.image);
                match self.attach_view(&t) {
                    Ok((v, e, l)) => {
                        ext = e;
                        att_layers = att_layers.min(l);
                        if let Some(im) = opt_img {
                            pass_opt.push(im);
                        }
                        colors.push(
                            vk::RenderingAttachmentInfo::default()
                                .image_view(v)
                                .image_layout(crate::optlayout::attachment_layout(opt_img.is_some()))
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::STORE),
                        );
                    }
                    Err(e) => {
                        self.fail("color target unavailable", || e);
                        return;
                    }
                }
            }
            if let Some(t) = self.rec.depth_target {
                match self.attach_view(&t) {
                    Ok((v, e, l)) => {
                        ext = e;
                        att_layers = att_layers.min(l);
                        depth_att = Some(vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE));
                    }
                    Err(e) => {
                        self.fail("depth target unavailable", || e);
                        return;
                    }
                }
            }
            has_stencil = self.rec.depth_target.and_then(|t| self.res.images.get(&t.resource)).is_some_and(|i| fmt::has_stencil(i.fmt));
        }
        let (vp_buf, sc_buf, n_vp) = viewport::rects(&self.rec.viewports, &self.rec.scissors, ext);
        let (vp, sc) = (&vp_buf[..n_vp], &sc_buf[..n_vp]);
        let topo = pipestate::topology(self.rec.topology);
        if crate::envc!("VKB_TRACE").is_ok() {
            eprintln!("[draw state] viewport {vp:?} scissor {sc:?} ext {ext:?} topo {}", self.rec.topology);
        }
        // Rect lists: each three vertices become a 4-vertex strip (the fourth corner computed
        // from the title's vertex buffer, or vertex id 3 for shaders without one).
        let mut rects: Option<(Vec<u64>, u64)> = None;
        if self.rec.topology == 17 && !rect_gs
            && let DrawCall::Draw { vertex_count, start_vertex, .. } = call {
                let (slots, floats) = (&*vb_slots, vb_floats);
                let n = (vertex_count / 3).min(64);
                if vertex_count / 3 > 64 {
                    // Our expansion's cap, not the console's: the rectangles past 64 are not drawn (rule 32).
                    self.fail("rect list over 64 rectangles (the rest not drawn)", || format!("vertex_count {vertex_count} start_vertex {start_vertex} pipeline {id:#x}"));
                }
                if slots.is_empty() {
                    rects = Some((vec![], 0));
                } else if slots == [0] {
                    let v = self.rec.vertex_views[0];
                    let need = (u64::from(start_vertex) + 3 * u64::from(n)) * v.map_or(0, |v| u64::from(v.stride));
                    // The compute pass reads the vertices by raw device address, unbounded: a run (or a view)
                    // shorter than the vertices it reads is not expanded (counted by `span`, then the triangle-list
                    // fallback below), since it would read another object's bytes (spans review #8).
                    let located = v.and_then(|v| self.span(v.address, need, "rect vertices past their buffer object run").map(|l| (l, v)));
                    if let Some((l, v)) = located.filter(|(l, v)| l.remaining >= need && need <= u64::from(v.size)) {
                        self.res.pins.pin_transient(v.address, need);
                        let words = v.stride / 4;
                        if words > 0 && words <= 64 && v.stride % 4 == 0 {
                            let rb = self.pipes.rect_buf.as_ref().unwrap().addr;
                            let mut offs = vec![];
                            // A compute pass cannot run inside a render pass (merged passes stay open).
                            self.end_pass(cb);
                            // The bind cache does not know about this compute pipeline.
                            self.sync.bound.1[1] = vk::Pipeline::null();
                            self.sync.bound.2[1] = vk::PipelineLayout::null();
                            self.sync.desc_bound[1] = false;
                            self.sync.last_quad = None;
                            unsafe {
                                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.rect.0);
                                for r in 0..n {
                                    let off = (self.pipes.rect_next % RECT_SLOTS) * RECT_SLOT;
                                    self.pipes.rect_next += 1;
                                    let src = l.device_address + (u64::from(start_vertex) + 3 * u64::from(r)) * u64::from(v.stride);
                                    let mut pc = [0u8; 24];
                                    pc[..8].copy_from_slice(&src.to_le_bytes());
                                    pc[8..16].copy_from_slice(&(rb + off).to_le_bytes());
                                    pc[16..20].copy_from_slice(&words.to_le_bytes());
                                    pc[20..24].copy_from_slice(&floats.to_le_bytes());
                                    self.vk.cmd_push_constants(cb, self.pipes.rect.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                                    self.vk.cmd_dispatch(cb, 1, 1, 1);
                                    offs.push(off);
                                }
                                let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::VERTEX_ATTRIBUTE_READ);
                                self.vk.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::VERTEX_INPUT, vk::DependencyFlags::empty(), &[b], &[], &[]);
                            }
                            rects = Some((offs, u64::from(v.stride)));
                        }
                    }
                }
                if rects.is_none() {
                    self.fail("rect list drawn as a triangle list", || format!("pipeline {id:#x} slots {slots:?}"));
                }
            }
        let topo = if rects.is_some() { vk::PrimitiveTopology::TRIANGLE_STRIP } else { topo };
        unsafe {
            if self.qstats {
                self.vk.cmd_reset_query_pool(cb, self.qpool, 0, 1);
            }
            if !can_reuse {
                let mut ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: ext }).layer_count(if att_layers == u32::MAX { 1 } else { att_layers }).color_attachments(&colors);
                if let Some(d) = depth_att.as_ref() {
                    ri = ri.depth_attachment(d);
                    if has_stencil {
                        ri = ri.stencil_attachment(d);
                    }
                }
                if self.d.has_debug_labels() {
                    self.vk.cmd_begin_debug_label(cb, c"pass: draw", [0.25, 0.65, 0.95, 1.0]);
                }
                // INVARIANT (#313): Transition bound opt_layout color targets from canonical
                // SHADER_READ_ONLY_OPTIMAL to COLOR_ATTACHMENT_OPTIMAL before vkCmdBeginRendering.
                if !pass_opt.is_empty() {
                    let (bars, n) = pass_opt.begin_barriers();
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&bars[..n]);
                    self.vk.cmd_pipeline_barrier2(cb, &dep);
                }
                let want = crate::dev::vrs::want_attachment(self.rec.vrs_att, &self.d.vrs, crate::config_overlay::vrs_mode());
                let (pv, vrs_pass) = crate::dev::vrs::begin_pass(want, ext, &self.d.vrs);
                pass_vrs = pv;
                self.vk.cmd_begin_rendering_vrs(cb, &ri, vrs_pass);
                self.prof_render_pass(ext);
                if keep {
                    self.sync.pass_open = Some((self.rec.targets.clone(), self.rec.depth_target, ext, pass_vrs, pass_opt));
                }
            }
            if self.marks_on {
                self.prof_tags.record_draw_op(id);
            }
            if self.qstats {
                self.vk.cmd_begin_query(cb, self.qpool, 0, vk::QueryControlFlags::empty());
            }
            self.bind_cached(cb, vk::PipelineBindPoint::GRAPHICS, pipeline, layout);
            // The words as bytes, in place (little-endian host).
            let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4);
            self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, bytes);
            if bytes.len() > crate::spv_pass::quadmask::PUSH_OFFSET as usize {
                self.sync.last_quad = None;
            }
            // INVARIANT (#215): every graphics draw sees the 2x2 quad sample mask in the push
            // block's last two words (`spv_pass/quadmask.rs`), the same on the serial and parallel
            // paths (`execworker/draw.rs`). Cached per command buffer since 98.9% of draws push
            // `u64::MAX` and all title pipeline layouts share the identical `[0..256, ALL]` push range.
            let quad_on = crate::config_overlay::quad_sample_fades();
            let quad_val = crate::spv_pass::quadmask::push_value(self.rec.quad_sample_mask, quad_on);
            let quad = crate::spv_pass::quadmask::push_bytes(self.rec.quad_sample_mask, quad_on);
            if self.sync.last_quad != Some(quad_val) {
                self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, crate::spv_pass::quadmask::PUSH_OFFSET, &quad);
                self.sync.last_quad = Some(quad_val);
            }
            self.pipes.pstate.pipeline = id;
            let vrs = crate::dev::vrs::draw_rate(self.rec.shading_rate, self.rec.shading_rate_image, &self.d.vrs, crate::config_overlay::vrs_mode(), pass_vrs);
            self.rec.list_state.record(&self.vk, cb, self.pipes.pipelines.get(&id).and_then(|p| p.graphics.as_deref()), topo, call_kind_mesh, vp, sc, vrs, &mut self.pipes.pstate);
            // Before the vertex binds: a pipeline without dynamic strides in between took them (a mesh
            // draw binds no vertex buffers and counts as one).
            self.rec.list_state.set.pipeline(!call_kind_mesh && pipejob::strides_dynamic(vb_slots.len()));
            if !call_kind_mesh {
                for &s in &*vb_slots {
                    // Bound with at most its run (reads 0 past it, robustness2); a cut one is counted (spans review #7).
                    let vv = self.rec.vertex_views[s as usize];
                    let (buf, off, size, stride) = match vv.and_then(|v| self.span(v.address, u64::from(v.size), "vertex buffer past its buffer object run").map(|l| (l, v))) {
                        Some((l, v)) => {
                            let sz = u64::from(v.size).min(l.remaining);
                            self.res.pins.pin_transient(v.address, sz);
                            (l.buffer, l.offset, sz, u64::from(v.stride))
                        }
                        None => {
                            let (a, tl) = (vv.map(|v| v.address), vv.map_or(String::new(), |v| umem::timeline::hole("vertex buffer over no title memory", v.address))); self.fail("vertex buffer over memory that is not committed", || format!("slot {s} {a:x?} {tl}"));
                            match self.desc.zero_buf.as_ref() {
                                Some(z) => (z.buf, 0, z.size, 0),
                                None => continue,
                            }
                        }
                    };
                    if self.rec.list_state.set.vertex_changed(s, buf, off, size, stride) { self.vk.cmd_bind_vertex_buffers2(cb, s, &[buf], &[off], Some(&[size]), Some(&[stride])); }
                }
            }
            // Indexed draws, direct or by ExecuteIndirect, read the bound index buffer: the indirect
            // ones once ran with none bound in the command buffer (GE1 page faults at address 0,
            // port2 vk2-vk9) or with an earlier draw's.
            if matches!(call, DrawCall::Indexed { .. } | DrawCall::Indirect { kind: IndirectKind::DrawIndexed, .. }) {
                // Bound with the view's size, cut at its buffer object run (counted in `span`), as boxon-gpu-vk's
                // draw.rs:392 (`SizeInBytes: v.size`) and vkd3d-proton's command.c:9201 (vkCmdBindIndexBuffer2KHR):
                // indices past it read 0 (robustness2), not the object's next bytes (spans review #6).
                let iv = self.rec.index_view.and_then(|v| self.span(v.address, u64::from(v.size), "index buffer past its buffer object run").map(|l| (l, v)));
                match iv {
                    Some((l, v)) => {
                        self.res.pins.pin_transient(v.address, u64::from(v.size).min(l.remaining));
                        let (ty, isz) = if v.format == 57 { (vk::IndexType::UINT16, 2) } else { (vk::IndexType::UINT32, 4) };
                        let size = u64::from(v.size).min(l.remaining) / isz * isz;
                        match (self.d.m5.clone(), self.desc.zero_buf.as_ref().map(|z| z.buf)) {
                            (Some(_), _) if size > 0 => if self.rec.list_state.set.index_changed(l.buffer, l.offset, size, ty) { self.vk.cmd_bind_index_buffer2(cb, l.buffer, l.offset, size, ty) },
                            // An empty index view: zero indices, as robust reads of an empty view give.
                            (Some(_), Some(z)) => {
                                self.fail("index buffer of size 0 (zero indices)", || format!("{:#x}", v.address));
                                if self.rec.list_state.set.index_changed(z, 0, isz, ty) { self.vk.cmd_bind_index_buffer2(cb, z, 0, isz, ty); }
                            }
                            // Without maintenance5 (not on RADV): the bind reaches the object's end.
                            _ => {
                                self.note("index buffer bound without a size (no maintenance5)", || format!("{:#x}+{:#x}", v.address, v.size));
                                if self.rec.list_state.set.index_changed(l.buffer, l.offset, u64::MAX, ty) { self.vk.cmd_bind_index_buffer(cb, l.buffer, l.offset, ty); }
                            }
                        }
                    }
                    None => {
                        let a = self.rec.index_view.map(|v| v.address); let tl = a.map_or(String::new(), |a| umem::timeline::hole("index buffer over no title memory", a));
                        self.fail("index buffer over memory that is not committed", || format!("{a:x?} {tl}"));
                        if keep {
                            self.end_pass(cb);
                        } else {
                            self.vk.cmd_end_rendering(cb);
                            if self.d.has_debug_labels() {
                                self.vk.cmd_end_debug_label(cb);
                            }
                            if !pass_opt.is_empty() {
                                let (bars, n) = pass_opt.end_barriers();
                                let dep = vk::DependencyInfo::default().image_memory_barriers(&bars[..n]);
                                self.vk.cmd_pipeline_barrier2(cb, &dep);
                            }
                            if self.marks_on {
                                self.prof_tags.notify_end_pass();
                            }
                        }
                        return;
                    }
                }
            }
            match (call, rects) {
                (DrawCall::Draw { vertex_count, instance_count, start_instance, .. }, Some((offs, stride))) => {
                    if offs.is_empty() {
                        for _ in 0..(vertex_count / 3).max(1) {
                            self.vk.cmd_draw(cb, 4, instance_count, 0, start_instance);
                        }
                    } else {
                        let rb = self.pipes.rect_buf.as_ref().unwrap().buf;
                        for off in offs {
                            self.rec.list_state.set.forget_vertex(0); self.vk.cmd_bind_vertex_buffers2(cb, 0, &[rb], &[off], Some(&[4 * stride]), Some(&[stride]));
                            self.vk.cmd_draw(cb, 4, instance_count, 0, start_instance);
                        }
                    }
                }
                (call, _) => match call {
                DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
                    self.vk.cmd_draw_indexed(cb, index_count, instance_count, start_index, base_vertex, start_instance)
                }
                DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
                    self.vk.cmd_draw(cb, vertex_count, instance_count, start_vertex, start_instance)
                }
                DrawCall::Mesh { x, y, z } => self.vk.cmd_draw_mesh_tasks(cb, x, y, z),
                DrawCall::Indirect { kind: IndirectKind::Draw, buffer, offset } => self.vk.cmd_draw_indirect(cb, buffer, offset, 1, 16),
                DrawCall::Indirect { kind: IndirectKind::DrawIndexed, buffer, offset } => self.vk.cmd_draw_indexed_indirect(cb, buffer, offset, 1, 20),
                DrawCall::Indirect { buffer, offset, .. } => self.vk.cmd_draw_mesh_tasks_indirect(cb, buffer, offset, 1, 12),
                },
            }
            if self.qstats {
                self.vk.cmd_end_query(cb, self.qpool, 0);
            }
            if !keep {
                self.vk.cmd_end_rendering(cb);
                if self.d.has_debug_labels() {
                    self.vk.cmd_end_debug_label(cb);
                }
                if !pass_opt.is_empty() {
                    let (bars, n) = pass_opt.end_barriers();
                    let dep = vk::DependencyInfo::default().image_memory_barriers(&bars[..n]);
                    self.vk.cmd_pipeline_barrier2(cb, &dep);
                }
                if self.marks_on {
                    self.prof_tags.notify_end_pass();
                }
            }
        }
        self.sync.dirty = true;
        if has_root_uav {
            self.record_pro_root_uavs(Stage::Graphics, &trs);
        }
        self.draws += 1;
        let (p, t) = (self.rec.cur_pipeline, self.touched.len());
        self.pipes.prev_pipe = p;
        self.sync_op(|| format!("draw pipeline {p:#x} targets {t}"));
        // Live: only in the trace frame's per-op mode, where the draw has run by now (`sync_op`).
        let ms_listed = |me: &Self| crate::envc!("VKB_MSDEBUG").is_ok_and(|v| v == "1" || { let d = me.pipeline_desc(p); v.split(',').any(|h| !h.is_empty() && d.contains(h)) });
        if self.msdebug.is_some() && call_kind_mesh && !self.lost && !(self.live && self.sync.batch) && ms_listed(self) {
            self.msdebug_report(&format!("pipeline {p:#x}"));
        }
        if self.qstats && !self.lost {
            let mut r = [0u64; 4];
            let ok = unsafe { self.d.dev.get_query_pool_results(self.qpool, 0, &mut r, vk::QueryResultFlags::TYPE_64) };
            eprintln!("[stats] draw {p:#x} {ok:?} clip {} frag {} task {} mesh {}", r[0], r[1], r[2], r[3]);
        }
    }

    pub(crate) fn dispatch_call(&mut self, direct: Option<(u32, u32, u32)>, indirect: Option<(vk::Buffer, u64)>) {
        let t0 = crate::tick::Tick::now();
        self.dispatch_call_inner(direct, indirect);
        self.pf("rec: draw/dispatch recording (incl. pipeline build, pre_op)", t0);
    }

    pub(crate) fn dispatch_call_inner(&mut self, direct: Option<(u32, u32, u32)>, indirect: Option<(vk::Buffer, u64)>) {
        let Some(cb) = self.sync.cb else { return };
        let id = self.rec.cur_pipeline;
        if self.skip_listed(id) {
            self.note("pipeline skipped (skip list)", || format!("{id:#x}"));
            return;
        }
        if !crate::config_overlay::rt_enabled() && self.pipes.builders.contains(&id) {
            self.note("rt builder dispatch skipped (BOXON_RT=0)", || format!("{id:#x}"));
            return;
        }
        if let Err(e) = self.build_pipeline(id) {
            self.fail("compute pipeline unavailable", || e.to_string());
            return;
        }
        let built = &self.pipes.built[&id];
        let (tr, pipeline, layout) = (built.trs.clone(), built.pipeline, built.layout);
        if self.pipes.builders.contains(&id) {
            self.rt_dispatch(id, direct);
        }
        // Counted in threads: whole groups of them, and the program told how many of the last
        // one run (boxon-gpu-vk draw.rs `dispatch`, `dispatch_groups`).
        let mut direct = direct;
        if let Some(threads) = self.rec.counted_threads.take() {
            let Some(size) = tr.first().and_then(|t| t.threads) else {
                self.fail("dispatch counted in threads without the program's group size (dropped)", || format!("{id:#x}"));
                return;
            };
            direct = Some((threads[0].div_ceil(size[0].max(1)), threads[1].div_ceil(size[1].max(1)), threads[2].div_ceil(size[2].max(1))));
            self.pipes.threads_x = threads[0];
        }
        let cb = self.pre_op(cb, "op: dispatch");
        let (words_buf, words_len) = self.push_block(Stage::Compute, &tr);
        let words = &words_buf[..words_len];
        self.pipes.threads_x = 0;
        if self.watched(id) {
            self.watch_dump(id, words);
        }
        unsafe {
            self.bind_cached(cb, vk::PipelineBindPoint::COMPUTE, pipeline, layout);
            // The words as bytes, in place (little-endian host).
            let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4);
            self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, bytes);
            if bytes.len() > crate::spv_pass::quadmask::PUSH_OFFSET as usize {
                self.sync.last_quad = None;
            }
            match (direct, indirect) {
                (Some((x, y, z)), _) => self.vk.cmd_dispatch(cb, x, y, z),
                (_, Some((b, o))) => self.vk.cmd_dispatch_indirect(cb, b, o),
                _ => {}
            }
        }
        self.sync.dirty = true;
        self.record_pro_root_uavs(Stage::Compute, &tr);
        self.dispatches += 1;
        let p = self.rec.cur_pipeline;
        self.pipes.prev_pipe = p;
        self.sync_op(|| format!("dispatch pipeline {p:#x} {direct:?}"));
    }

    /// `DispatchX(x, y, z, flags)`: flag 0x20 counts threads, not groups (boxon-gpu-vk draw.rs
    /// `THREAD_DIMENSIONS`); the other flags mean nothing to the host.
    pub fn dispatch_x(&mut self, x: u32, y: u32, z: u32, flags: u32) {
        const THREAD_DIMENSIONS: u32 = 0x20;
        if flags & THREAD_DIMENSIONS != 0 {
            self.rec.counted_threads = Some([x, y, z]);
        }
        self.dispatch_call(Some((x, y, z)), None);
        self.rec.counted_threads = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MockPushEnv {
        rec: crate::listrec::ListRec,
        strides: Option<u64>,
        zero_buf: Option<u64>,
        root_vas: HashMap<u64, u64>,
        origin: Option<u64>,
        mem_base: u32,
        view_addrs: HashMap<u64, u64>,
        threads_x: u32,
        notes: Vec<&'static str>,
        fails: Vec<&'static str>,
    }

    impl Default for MockPushEnv {
        fn default() -> Self {
            Self {
                rec: crate::listrec::ListRec::new(),
                strides: Some(0xDEAD_0000_0000_1000),
                zero_buf: Some(0xDEAD_0000_0000_2000),
                root_vas: HashMap::new(),
                origin: None,
                mem_base: 0x1234_5678,
                view_addrs: HashMap::new(),
                threads_x: 192,
                notes: Vec::new(),
                fails: Vec::new(),
            }
        }
    }

    impl PushEnv for MockPushEnv {
        fn list_rec(&self) -> &crate::listrec::ListRec {
            &self.rec
        }
        fn strides_addr(&self) -> Option<u64> {
            self.strides
        }
        fn zero_buf_addr(&self) -> Option<u64> {
            self.zero_buf
        }
        fn resolve_root_va(&mut self, guest_addr: u64) -> Option<u64> {
            self.root_vas.get(&guest_addr).copied()
        }
        fn view_heap_origin(&self) -> Option<u64> {
            self.origin
        }
        fn mem_base(&self) -> u32 {
            self.mem_base
        }
        fn view_addr_raw(&mut self, addr: u64) -> u64 {
            self.view_addrs.get(&addr).copied().unwrap_or(0)
        }
        fn threads_x(&self) -> u32 {
            self.threads_x
        }
        fn push_note(&mut self, what: &'static str, detail: impl FnOnce() -> String) {
            let _ = detail();
            self.notes.push(what);
        }
        fn push_fail(&mut self, what: &'static str, detail: impl FnOnce() -> String) {
            let _ = detail();
            self.fails.push(what);
        }
    }

    #[test]
    fn build_push_block_populates_roots_origin_offsets_and_host_words() {
        let mut env = MockPushEnv::default();
        env.rec.cur_pipeline = 0x5555;
        env.rec.set_root_view(Stage::Graphics, 1, 0x1000_0000);
        env.root_vas.insert(0x1000_0000, 0xABCD_0001_0000_0040);
        env.rec.set_root_constants(Stage::Graphics, 0, 2, &[0xCAFE_BABE]);
        env.origin = Some(0x8000_0000);
        env.rec.set_root_table(Stage::Graphics, 2, 0x8000_0400);
        env.view_addrs.insert(0x8000_0400 + 8, 0x1122_3344_5566_7788);
        // RT_NULLED_VIEW_ADDR on slot 3: triggers note, not fail.
        env.rec.set_root_table(Stage::Graphics, 3, 0x8000_0800);
        env.view_addrs.insert(0x8000_0800, crate::VulkanBackend::RT_NULLED_VIEW_ADDR);
        // Explicitly set root view 0: triggers note, not fail.
        env.rec.set_root_view(Stage::Graphics, 4, 0);

        let uw = |index: u32, root: u32, slot: u32, dword: u32| crate::shader::UserWord {
            index,
            root,
            slot,
            dword,
        };
        let tr = Translated {
            stage: "vs".to_owned(),
            spirv: Vec::new(),
            roots: vec![('b', 1), ('s', 255), ('b', 9)], // root 9 unset -> zero_buf fallback + fail
            static_samplers: 0,
            samplers: Vec::new(),
            push_base: 0,
            user_dwords: 12,
            user_words: vec![
                uw(0, 0, 0, 2),       // root const -> 0xCAFE_BABE
                uw(1, 2, 2, 0),       // root table relative to origin -> 0x400
                uw(2, 2, 7, 0),       // unset table with origin -> (RAW_TWIN - 1) << 5
                uw(3, 6 + 0x100, 0, 0), // mem_base
                uw(4, 6 + 0x101, 2, 2), // view_addr lo
                uw(5, 6 + 0x102, 2, 2), // view_addr hi
                uw(6, 6 + 0x101, 3, 0), // nulled view_addr -> note + 0
                uw(7, 6 + 0x103, 0, 0), // 0
                uw(8, 6 + 0x104, 4, 0), // title bound root view 0 -> note + 0
                uw(9, 6 + 0x105, 1, 0), // root view 1 guest hi -> 0x0000_0000
                uw(10, 6 + 0x106, 0, 0), // threads_x -> 192
            ],
            threads: None,
            waves: None,
            inputs: None,
            half_views: Vec::new(),
            kept_per_lane: None,
        };

        let (w, len) = build_push_block(&mut env, Stage::Graphics, &[tr]);
        assert_eq!(len, 18);
        assert_eq!(u64::from(w[0]) | (u64::from(w[1]) << 32), 0xABCD_0001_0000_0040);
        assert_eq!(u64::from(w[2]) | (u64::from(w[3]) << 32), 0xDEAD_0000_0000_1000);
        assert_eq!(u64::from(w[4]) | (u64::from(w[5]) << 32), 0xDEAD_0000_0000_2000);
        let u = &w[6..];
        assert_eq!(u[0], 0xCAFE_BABE);
        assert_eq!(u[1], 0x400);
        assert_eq!(u[2], ((crate::RAW_TWIN - 1) << 5));
        assert_eq!(u[3], 0x1234_5678);
        assert_eq!(u[4], 0x5566_7788);
        assert_eq!(u[5], 0x1122_3344);
        assert_eq!(u[6], 0);
        assert_eq!(u[7], 0);
        assert_eq!(u[8], 0);
        assert_eq!(u[9], 0);
        assert_eq!(u[10], 192);
        assert_eq!(env.fails, vec!["root view not set"]);
        assert_eq!(
            env.notes,
            vec![
                "view address 0 from nulled structure view (BOXON_RT=0)",
                "root view address 0 bound by the title (user word 0x104)",
            ]
        );
    }
}

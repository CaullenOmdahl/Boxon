//! `frame::backend::Backend` implementation for `VulkanBackend`.
//!
//! Implements command-list recording (`begin_list`, `end_list`, `submit`), object creation and
//! destruction, barrier/sync translation, draws, dispatches, `execute_indirect`, and buffer/texture
//! copies and resolves.

use crate::*;

impl Backend for VulkanBackend {
    fn tick(&mut self, seq: u64) {
        // The Execute's own tick is the largest so far: the lists it runs were recorded earlier.
        self.cur_seq = self.cur_seq.max(seq);
    }

    fn create_object(&mut self, obj: &Object) {
        // INVARIANT (#172): Clear `gone_ids` on resource (re-)creation so recycled object IDs never hit stale fast-null shortcuts.
        self.res.gone_ids.remove(&obj.id);
        let t0 = crate::tick::Tick::now();
        let mut body = || {
        match &obj.kind {
            Kind::DescriptorHeap { kind, count, start, flags } => {
                self.register_descriptor_heap(obj.id, *kind, *count, *start, *flags, &obj.addresses);
            }
            Kind::Signature { args, .. } => {
                if let Some(t) = args.first() {
                    self.pipes.signatures.insert(obj.id, IndirectKind::from_type(*t));
                }
            }
            Kind::Pipeline(p) => {
                // Started by the warm-up for this same pipeline: what is built or being made stays.
                let warmed = self.pipes.warm_inserted.remove(&obj.id) && self.pipes.warm_infos.remove(&obj.id).is_some_and(|(k, _)| warm::key(p, &self.cfg.shaders) == Some(k));
                self.pipes.pipelines.insert(obj.id, p.clone());
                if !warmed {
                    self.pipes.built.remove(&obj.id);
                    self.pipes.making.remove(&obj.id);
                }
            }
            Kind::Resource(r) => {
                if let Some(d) = r.desc.filter(|d| !d.is_buffer()) {
                    if self.res.images.contains_key(&obj.id) {
                        return;
                    }
                    if self.live && d.flags & 7 == 0 && self.texture_place() == crate::srclife::Place::None {
                        // Made when a slot or a copy needs it and there is room (`ensure_image`).
                        self.res.let_go.1 += 1;
                        self.res.lazy.insert(obj.id, (d, frame::texture::TexKey::Object(obj.id)));
                        return;
                    }
                    match self.make_image_with_init(&d, obj.id, Some(frame::texture::TexKey::Object(obj.id)), r.initial_uav) {
                        Ok(i) => {
                            self.res.images.insert(obj.id, i);
                            self.bump_tex_epoch();
                            // Written by the GPU: what views placed at its address show (`alias_at`).
                            if d.flags & 7 != 0 {
                                self.res.target_last_used.insert(obj.id, self.present_no);
                                if let Some(a) = r.address.or(obj.addresses.first().copied()).or_else(|| r.heap.and_then(|(h, off)| self.cfg.heap_addrs.get(&h).map(|b| b + off))) {
                                    if a == 0 {
                                        self.res.at_zero.2 += 1;
                                    } else {
                                        let span = if r.size > 0 { r.size } else { img_bytes(&i) };
                                        self.res.target_va.insert(obj.id, (a, a.saturating_add(span)));
                                    }
                                    self.target_at(a, obj.id);
                                }
                            }
                            if self.live {
                                self.res.unnamed.insert(obj.id, (std::time::Instant::now(), self.res.frame_no));
                            }
                        }
                        Err(e) => self.note("image creation failed", || format!("{:#x}: {e}", obj.id)),
                    }
                } else if let Some(a) = r.address.or_else(|| r.heap.and_then(|(h, off)| self.cfg.heap_addrs.get(&h).map(|b| b + off))) {
                    self.res.buffers.insert(obj.id, (a, r.size));
                    if r.desc.is_some_and(|d| d.flags & 7 != 0) {
                        self.shadow_gpu_written(a, r.size);
                    }
                } else {
                    let known = r.heap.map(|(h, _)| self.cfg.heap_addrs.contains_key(&h));
                    self.fail("buffer resource without an address", || format!("{:#x} entry {:?} heap {:?} (heap address known {known:?}) size {} noted {:x?}", obj.id, obj.entry, r.heap, r.size, obj.addresses));
                }
            }
            _ => {}
        }
    };
        body();
        self.pf("be: create_object (incl. images)", t0);
    }

    fn destroy_object(&mut self, id: Id) {
        self.unregister_descriptor_heap(id);
        // An image goes with its views (a new image may get the same handle), once the GPU is past
        // the last batch that may use them. Descriptors written earlier may still name the views,
        // but the title no longer reads a destroyed resource through them (as on D3D12).
        let mut tex_changed = false;
        if let Some(img) = self.res.images.remove(&id) {
            let mut views = self.take_views(img.image);
            let indexed = self.res.attach_of.remove(&img.image);
            let akeys: Vec<(ViewKey, u32)> = match indexed {
                Some(k) => k,
                _ => self.res.attach_cache.keys().filter(|k| k.0.image == img.image).copied().collect(),
            };
            views.extend(akeys.iter().filter_map(|k| self.res.attach_cache.remove(k)));
            self.retire_image(img, views, "image destroyed or superseded while descriptors show it");
            tex_changed = true;
        }
        if self.res.texw.watched(id) {
            self.res.texw.remove(id);
            self.res.texw.publish();
        }
        self.res.tex_keys.remove(&id);
        self.res.fill_info.remove(&id);
        self.res.runs.plan_cache.remove(&id);
        tex_changed |= self.res.held_from.remove(&id).is_some();
        self.res.lazy.remove(&id);
        for p in PLANES {
            if let Some(t) = self.desc.twins.remove(&(id, p)) {
                // The twin goes with its depth texture, once the GPU is past them.
                let views = self.take_views(t.image);
                self.retire_image(Img { image: t.image, mem: t.mem, desc: t.desc, fmt: t.fmt, bpp: 0, layers: 1, mips: 1, depth: false, base: 0, host_transfer: false, opt_layout: false }, views, "depth twin destroyed while descriptors show it");
                tex_changed = true;
            }
        }
        self.desc.twin_slots.retain(|_, v| v.0 != id);
        self.texback_gone(id);
        // (Scanned only for an id it holds, `target_ids`; every insert goes through `target_at`.)
        if self.res.target_ids.remove(&id).is_some() {
            self.res.targets_at.retain(|_, v| *v != id);
            tex_changed = true;
        }
        self.res.target_va.remove(&id);
        self.res.target_last_used.remove(&id);
        self.res.life.target_destroyed(id);
        if tex_changed {
            self.bump_tex_epoch();
        }
        self.res.naming.remove(&id);
        crate::slotwrite::destroyed(id, self.res.frame_no);
        if self.res.gone_ids.len() >= (1 << 16) {
            self.res.gone_ids.clear();
            self.desc.view_cache.clear();
        }
        self.res.gone_ids.insert(id);
        self.res.unnamed.remove(&id);
        self.res.buffers.remove(&id);
        self.pipes.pipelines.remove(&id);
        // A pipeline being made for it is dropped when it comes (`collect_made`).
        self.pipes.making.remove(&id);
        self.pipes.pipe_failed.remove(&id);
        self.pipes.hold.gone(id);
        self.pipes.rect_refused.remove(&id);
        self.object_names.remove(&id);
    }

    fn set_name(&mut self, id: Id, name: Option<&str>) {
        // INVARIANT (#484): Debug-only label propagation. Never alters rendering, sync, or
        // caching semantics; Vulkan debug_utils calls are gated on `self.d.has_debug_labels()`.
        match name.filter(|s| !s.is_empty()) {
            Some(label) => {
                self.object_names.insert(id, Box::from(label));
                if self.d.has_debug_labels() {
                    if let Some(img) = self.res.images.get(&id) {
                        self.d.set_object_name(vk::Handle::as_raw(img.image), vk::ObjectType::IMAGE, label);
                    }
                    if let Some(pipe) = self.pipes.built.get(&id) {
                        self.d.set_object_name(vk::Handle::as_raw(pipe.pipeline), vk::ObjectType::PIPELINE, label);
                    }
                }
            }
            None => {
                self.object_names.remove(&id);
            }
        }
    }

    fn slot_read(&mut self, v: &SlotView) {
        self.slot_read_at(v.addr);
    }
    fn barrier(&mut self, b: &[frame::d3d::ResBarrier]) {
        let skip_rr = crate::sync::skip_rr_enabled();
        // INVARIANT (#313): Phase 3 has no permanent UAV demotion, so the D3D12 barrier itself has
        // to move an `opt_layout` image between the canonical `SHADER_READ_ONLY_OPTIMAL` and
        // `GENERAL`. Emitted here, at the title's own barrier point, before the epoch bookkeeping.
        if crate::optlayout::mode() == 3 {
            self.opt_layout_legacy_transitions(b);
        }
        let needed = b.iter().any(|&x| crate::sync::res_barrier_needed(x, skip_rr));
        self.sync.sync_stats.title_barriers += 1;
        if self.marks_on {
            self.prof_tags.record_barriers(b);
        }
        if needed {
            self.sync.need_barrier = true;
            self.sync.war_barrier = None;
        } else {
            self.sync.sync_stats.title_barriers_skipped += 1;
        }
    }
    fn barrier_groups(&mut self, g: &[frame::d3d::BarrierGroup]) {
        // INVARIANT (#313): Phase 3's stateless `SHADER_READ_ONLY_OPTIMAL <-> GENERAL` transitions
        // for decoded D3D12 Enhanced Barrier texture records; see `opt_layout_group_transitions`.
        if crate::optlayout::mode() == 3 {
            self.opt_layout_group_transitions(g);
        }
        if self.marks_on {
            self.prof_tags.census.barrier_groups += 1;
            self.prof_tags.record_barrier_groups(g);
        }
        let need = crate::sync::classify_ebarrier_groups(g);
        self.apply_ebarrier_need(need);
    }
    fn sync(&mut self, _a: u32, _b: u32, _c: u64, _d: u64) {
        self.sync.need_barrier = true;
        self.sync.war_barrier = None;
        self.sync.sync_stats.title_syncs += 1;
        if self.marks_on {
            self.prof_tags.census.barrier_sync += 1;
        }
    }
    fn write_view(&mut self, v: &SlotView) {
        self.write_slot(v);
    }

    fn set_heaps(&mut self, h: &[Id]) {
        self.rec.bound_heaps.clear(); self.rec.bound_heaps.extend_from_slice(h);
    }
    fn set_pipeline(&mut self, p: Id) {
        self.rec.cur_pipeline = p;
    }
    fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]) {
        self.rec.set_root_constants(stage, slot, offset, values);
    }
    fn set_root_table(&mut self, stage: Stage, slot: u32, handle: u64) {
        self.rec.set_root_table(stage, slot, handle);
    }
    fn set_root_view(&mut self, stage: Stage, slot: u32, address: u64) {
        static COVER: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        if let Some(c) = *COVER.get_or_init(|| crate::envc!("VKB_COVER").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()))
            && address <= c && c < address + (1 << 24) {
                eprintln!("[cover] root view {stage:?}{slot} = {address:#x} (<=16MiB before {c:#x}) pipeline {:#x}", self.rec.cur_pipeline);
            }
        if address != 0 {
            self.res.pins.pin_transient(address, 65536);
        }
        self.rec.set_root_view(stage, slot, address);
    }

    fn set_targets(&mut self, t: &[TargetRef], depth: Option<TargetRef>) {
        self.rec.targets.clear(); self.rec.targets.extend_from_slice(t);
        // The read-only planes of the DSV: the draws' depth writes and stencil write mask
        // (`pipestate::ListState::record`, as vkd3d-proton command.c:15350).
        let ro = depth.as_ref().and_then(|d| d.desc).map_or((false, false), |w| viewdesc::dsv_read_only(&w));
        self.rec.list_state.dsv_read_only = ro;
        if let Some(d) = &depth {
            self.depth_written(d.resource, [!ro.0, !ro.1]);
        }
        self.rec.depth_target = depth;
    }
    fn set_viewports(&mut self, v: &[frame::d3d::Viewport]) {
        self.rec.viewports.clear(); self.rec.viewports.extend_from_slice(v);
    }
    fn set_scissors(&mut self, r: &[frame::d3d::Rect]) {
        self.rec.scissors.clear(); self.rec.scissors.extend_from_slice(r);
    }
    fn set_topology(&mut self, t: u32) {
        self.rec.topology = t;
    }
    fn set_stencil_ref(&mut self, r: u32) {
        self.rec.list_state.stencil_ref = r;
    }
    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.pipes.pstate.set_bounds(min, max);
        self.rec.list_state.depth_bounds = [min, max];
    }

    fn clear_rtv(&mut self, t: TargetRef, color: [f32; 4], rects: &[frame::d3d::Rect]) {
        self.clear_color(t, color, rects);
    }
    fn clear_dsv(&mut self, t: TargetRef, flags: u32, depth: f32, stencil: u8, rects: &[frame::d3d::Rect]) {
        self.clear_depth(t, flags, depth, stencil, rects);
    }
    fn clear_uav(&mut self, uav: &frame::backend::UavRef, values: [u32; 4], float: bool, rects: &[frame::d3d::Rect]) {
        self.clear_unordered(uav, values, float, rects);
    }

    fn draw(&mut self, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) {
        self.draw_call(DrawCall::Draw { vertex_count, instance_count, start_vertex, start_instance });
    }
    fn draw_indexed(&mut self, index_count: u32, instance_count: u32, start_index: u32, base_vertex: i32, start_instance: u32) {
        self.draw_call(DrawCall::Indexed { index_count, instance_count, start_index, base_vertex, start_instance });
    }
    fn set_vertex_buffers(&mut self, first: u32, views: &[frame::d3d::VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(s) = self.rec.vertex_views.get_mut(first as usize + i) {
                *s = Some(*v);
            }
        }
    }
    fn set_index_buffer(&mut self, view: Option<frame::d3d::IndexView>) {
        self.rec.index_view = view;
    }
    fn set_blend_factor(&mut self, f: Option<[f32; 4]>) {
        self.rec.list_state.blend_constants = f.unwrap_or([1.0; 4]);
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)` as boxon-gpu-vk's list.rs takes it: `x`
    /// groups; the indirect form reads its group count from title memory.
    fn dispatch_mesh_x(&mut self, groups: u32, _flags: u64, indirect: u64, _payload: u64) {
        if indirect == 0 {
            self.dispatch_mesh(groups, 1, 1);
            return;
        }
        // INVARIANT (#170): the group count is in title memory; resolve the
        // record as one GPU range (never a CPU read) and draw it indirectly.
        let Some(loc) = self.span(indirect, 12, "indirect DispatchMeshX arguments past their buffer object run") else {
            self.fail("indirect DispatchMeshX over memory that is not committed", || format!("{indirect:#x}"));
            return;
        };
        if loc.remaining < 12 {
            return;
        }
        self.res.pins.pin_transient(indirect, 12);
        self.record_mesh_indirect(loc, indirect);
    }

    /// `RSSetShadingRate` (#214): the draws' `vkCmdSetFragmentShadingRateKHR` reads it (`draw_call`).
    fn set_shading_rate(&mut self, rate: u32, comb0: u32, comb1: u32) {
        self.rec.shading_rate = (rate, comb0, comb1);
        crate::dev::vrs::note_rate(self.rec.shading_rate);
    }

    /// `RSSetShadingRateImage` (#214): resolves the Tier-2 attachment view now (the parallel path does
    /// it in Stage 1); the next pass that differs in it restarts (`same_pass`).
    fn set_shading_rate_image(&mut self, resource: u64) {
        self.rec.shading_rate_image = resource;
        crate::dev::vrs::bump(&crate::dev::vrs::STATS.image_calls);
        self.rec.vrs_att = self.vrs_attachment(resource);
    }

    fn set_quad_sample_mask(&mut self, mask: u64) {
        self.rec.quad_sample_mask = mask;
    }

    /// `DispatchMesh(x, y, z)`: the title's mesh programs are one-dimensional and take `x` groups only,
    /// as boxon-gpu-vk's list.rs `dispatch_mesh` -> draw.rs `DispatchMesh(x, 1, 1)` (y and z counted when not 1,
    /// there warned once); the indirect records likewise (clamp.comp, shore-jar).
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        if y != 1 || z != 1 {
            self.fail("mesh dispatch with y or z groups not 1 (run as x, 1, 1)", || format!("{x} {y} {z}"));
        }
        self.draw_call(DrawCall::Mesh { x, y: 1, z: 1 });
    }

    fn execute_indirect(&mut self, sig: Id, max: u32, args: Id, args_offset: u64, count: Id, count_offset: u64) {
        let Some(cb) = self.sync.cb else { return };
        let cb = self.pre_op(cb, INDIRECT_CLASS);
        let Some(&kind) = self.pipes.signatures.get(&sig) else {
            self.fail("ExecuteIndirect with an unknown signature", || format!("{sig:#x}"));
            return;
        };
        if max != 1 {
            self.fail("ExecuteIndirect with max != 1 (first record only)", || format!("max {max}"));
        }
        // The count buffer, as boxon-gpu-vk's clamp reads it: a count of 0 runs the record empty.
        let count_range = (count != 0).then(|| self.res.buffers.get(&count).copied()).flatten();
        let count_address = if count != 0 {
            if let Some((ca, l)) = count_range.and_then(|(b, _)| {
                self.tm.as_ref().and_then(|t| t.locate(b + count_offset)).map(|l| (b + count_offset, l))
            }) {
                self.res.pins.pin_transient(ca, 4);
                l.device_address
            } else {
                self.fail("ExecuteIndirect count buffer over memory that is not committed (record runs as written)", || format!("{count:#x}+{count_offset:#x}"));
                0
            }
        } else {
            0
        };
        let Some(&(base, arg_size)) = self.res.buffers.get(&args) else {
            self.fail("indirect arguments in an unknown buffer", || format!("{args:#x}"));
            return;
        };
        // The record's own size (D3D12_DRAW_ARGUMENTS 16 B, DRAW_INDEXED 20 B, DISPATCH 12 B).
        let need = match kind {
            IndirectKind::Draw => 16,
            IndirectKind::DrawIndexed => 20,
            _ => 12,
        };
        let Some(loc) = self.span(base + args_offset, need, "indirect arguments past their buffer object run") else {
            self.fail("indirect arguments over memory that is not committed", || format!("{:#x}", base + args_offset));
            return;
        };
        self.res.pins.pin_transient(base + args_offset, need);
        // The clamp reads the record by raw device address: a record cut by its run would be read from another
        // object's bytes, so the op is not run (counted by `span` above; spans review #9).
        if loc.remaining < need {
            return;
        }
        let code = match kind {
            IndirectKind::Draw => 0u32,
            IndirectKind::DrawIndexed => 1,
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => 2,
            IndirectKind::DispatchMesh => 3,
            IndirectKind::Other(t) => {
                self.fail("indirect argument type not supported", || format!("{t}"));
                return;
            }
        };
        if crate::envc!("VKB_TRACE").is_ok() {
            let p = (base + args_offset) as *const u32;
            let w: Vec<u32> = (0..5).map(|i| unsafe { std::ptr::read_volatile(p.add(i)) }).collect();
            eprintln!("[indirect] {kind:?} args {args:#x}+{args_offset:#x} words {w:x?} pipeline {:#x}", self.rec.cur_pipeline);
        }
        let (sbuf, saddr) = {
            let s = self.pipes.scratch.as_ref().unwrap();
            (s.buf, s.addr)
        };
        let off = (self.pipes.scratch_next % SCRATCH_SLOTS) * 32;
        self.pipes.scratch_next += 1;
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&(saddr + off).to_le_bytes());
        pc[16..20].copy_from_slice(&code.to_le_bytes());
        let tag = self.pipes.clamp_tags.tag(self.pipes.scratch_next, self.rec.cur_pipeline, self.present_no);
        pc[20..24].copy_from_slice(&tag.to_le_bytes());
        pc[24..32].copy_from_slice(&count_address.to_le_bytes());
        if self.marks_on {
            self.prof_tags.record_indirect(code, count != 0);
        }
        if self.marks_on && self.prof_indirect.len() < MK_CAP as usize {
            self.prof_indirect.push((self.rec.cur_pipeline, off, code));
        }
        if self.sync.precise && !self.sync.direct {
            // Under D3D12 rules the arguments are final at the epoch's barrier: clamp them in its prologue.
            self.sync.epoch_clamps.push(pc);
        } else if self.sync.direct {
            let overlaps_uav = self.sync.clamp_pro.is_some() && self.pro_uav_overlaps(base, arg_size, count_range);
            let at_risk = overlaps_uav && !self.sync.epoch_copies.is_empty();
            if at_risk {
                let p = self.rec.cur_pipeline;
                self.note("ExecuteIndirect clamped in its epoch's prologue after shader writes in that epoch (args may be read early)", || format!("pipeline {p:#x} kind {kind:?}"));
            }
            let (pro, inline) = self.split_clamp_prologue(cb, overlaps_uav);
            self.record_clamp(pro, inline, &pc);
            self.sync.sync_stats.clamps += 1;
            if at_risk && crate::envc!("VKB_CLAMP_VERIFY").is_ok_and(|v| v == "1") && matches!(kind, IndirectKind::Dispatch | IndirectKind::DispatchSingle) {
                let body = self.sync.cb.unwrap_or(cb);
                self.verify_clamp(body, &pc);
            }
        } else {
            unsafe {
                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.clamp.0);
                self.vk.cmd_push_constants(cb, self.pipes.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, 1, 1, 1);
            }
            self.sync.bound.0 = vk::CommandBuffer::null();
        }
        self.sync.dirty = true;
        if !self.sync.batch {
            self.sync_op(|| "clamp".to_string());
            if let Some(sc) = &self.pipes.scratch {
                let w: Vec<u32> = (0..5).map(|i| unsafe { std::ptr::read_volatile((sc.ptr.add(off as usize) as *const u32).add(i)) }).collect();
                // Per-op mode (the live trace frame): the record in title memory now, every op before
                // it having run (the clamp itself runs in the epoch's prologue, later).
                let mut raw = [0u8; 20];
                let ok = crate::live::peek_small(base + args_offset, &mut raw);
                let r: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                let _ = &w;
                eprintln!("[indirect-src] {kind:?} {} {:x?} pipeline {:#x} at {base:#x}+{args_offset:#x} buffer {args:#x}", if ok { "read" } else { "unreadable" }, r, self.rec.cur_pipeline);
            }
            if self.sync.cb.is_none() {
                return;
            }
        }
        let cb = self.sync.cb.unwrap_or(cb);
        let _ = cb;
        match kind {
            IndirectKind::Dispatch | IndirectKind::DispatchSingle => self.dispatch_call(None, Some((sbuf, off))),
            k => self.draw_call(DrawCall::Indirect { kind: k, buffer: sbuf, offset: off }),
        }
        self.indirects += 1;
    }

    fn copy_buffer_region(&mut self, dst: Id, dst_offset: u64, src: Id, src_offset: u64, len: u64) {
        let Some(cb) = self.sync.cb else { return };
        let (Some(&(db, _)), Some(&(sb, _))) = (self.res.buffers.get(&dst), self.res.buffers.get(&src)) else {
            self.fail("buffer copy of an unknown buffer", || format!("{dst:#x} <- {src:#x}"));
            return;
        };
        self.copy_memory_range(cb, db + dst_offset, sb + src_offset, len);
    }

    fn resolve_queries(&mut self, _heap: Id, kind: u32, _first: u32, count: u32, buffer: Id, offset: u64) {
        self.resolve_query_data(kind, count, buffer, offset);
    }

    fn write_value(&mut self, address: u64, value: u64, bits: u8) {
        self.write_label(address, value, bits);
    }

    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, _flags: u32) {
        let Some(cb) = self.sync.cb else { return };
        self.copy_memory_range(cb, dst, src, len);
    }

    fn copy_resource(&mut self, dst: Id, src: Id) {
        self.ensure_image(dst, true);
        self.ensure_image(src, true);
        self.used_now(src);
        self.unread_named(&[dst, src]);
        self.census_copy_dst(dst);
        self.gpu_wrote(dst);
        self.twin_copy_use(dst, src);
        let Some(cb) = self.sync.cb else { return };
        let cb = self.pre_op(cb, "op: copy");
        if let (Some(&(db, dsz)), Some(&(sb, ssz))) = (self.res.buffers.get(&dst), self.res.buffers.get(&src)) {
            self.copy_memory_range(cb, db, sb, dsz.min(ssz));
            return;
        }
        if !self.res.images.contains_key(&dst) || !self.res.images.contains_key(&src) {
            self.fail("CopyResource of unknown resources", || format!("{dst:#x} <- {src:#x}"));
            return;
        }
        let ext = |i: &Img| match i.desc.dimension {
            4 => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height, depth: u32::from(i.desc.depth_or_array) },
            _ => vk::Extent3D { width: i.desc.width as u32, height: i.desc.height.max(1), depth: 1 },
        };
        let (Some(&d), Some(&s)) = (self.res.images.get(&dst), self.res.images.get(&src)) else { return };
        if d.depth != s.depth {
            // Depth with colour: each mip and layer of the depth plane through a buffer (copysub.rs).
            for n in 0..d.mips.min(s.mips) * d.layers.min(s.layers) {
                let (m, l) = (n % d.mips.min(s.mips), n / d.mips.min(s.mips));
                let e = ext(&s);
                let r = vk::ImageCopy::default().src_subresource(copysub::sub_layers(s.fmt, s.mips, s.layers, l * s.mips + m)).dst_subresource(copysub::sub_layers(d.fmt, d.mips, d.layers, l * d.mips + m)).extent(vk::Extent3D { width: (e.width >> m).max(1), height: (e.height >> m).max(1), depth: (e.depth >> m).max(1) });
                self.copy_image_region(cb, &s, &d, r);
            }
            self.sync.dirty = true;
            self.sync_op(|| format!("copy resource {dst:#x} <- {src:#x}"));
            return;
        }
        let regions: Vec<_> = (0..d.mips.min(s.mips))
            .map(|m| {
                let sub = |i: &Img| vk::ImageSubresourceLayers::default().aspect_mask(aspect_of(i.fmt, true)).mip_level(m).layer_count(i.layers.min(d.layers));
                let e = ext(&s);
                vk::ImageCopy::default().src_subresource(sub(&s)).dst_subresource(sub(&d)).extent(vk::Extent3D { width: (e.width >> m).max(1), height: (e.height >> m).max(1), depth: (e.depth >> m).max(1) })
            })
            .collect();
        // INVARIANT (#313): Transition opt_layout src/dst to TRANSFER_SRC/DST (or GENERAL for
        // self-copy) and back to canonical SHADER_READ_ONLY_OPTIMAL around cmd_copy_image.
        let plan = crate::optlayout::CopyLayouts::plan(s.image, s.opt_layout, d.image, d.opt_layout);
        unsafe {
            if !plan.pre_barriers().is_empty() {
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.pre_barriers()));
            }
            self.vk.cmd_copy_image(cb, s.image, plan.src_layout, d.image, plan.dst_layout, &regions);
            if !plan.post_barriers().is_empty() {
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.post_barriers()));
            }
        };
        self.sync.dirty = true;
        self.sync_op(|| format!("copy resource {dst:#x} <- {src:#x}"));
    }

    fn copy_texture_region(&mut self, dst: Option<TexLoc>, x: u32, y: u32, z: u32, src: Option<TexLoc>, b: Option<frame::d3d::Box3>) {
        let Some(cb) = self.sync.cb else { return };
        if let (Some(d), Some(s)) = (dst, src) {
            self.twin_copy_use(d.resource, s.resource);
            self.unread_named(&[d.resource, s.resource]);
        }
        let cb = self.pre_op(self.sync.cb.unwrap_or(cb), "op: copy");
        let (Some(dst), Some(src)) = (dst, src) else { return };
        // An empty source box copies nothing, in every direction (D3D12; vkd3d-proton
        // command.c:11151-11155 returns on `!validate_d3d12_box(src_box)`). Counted: the extents
        // below were plain subtractions of the title's words before.
        if let Some(bx) = b.filter(|bx| matches!(copysub::box_extent(bx), (0, _, _) | (_, 0, _) | (_, _, 0))) {
            self.fail("texture copy with an empty source box (nothing copied)", || format!("{bx:?}: {:#x} <- {:#x}", dst.resource, src.resource));
            return;
        }
        self.ensure_image(dst.resource, true);
        self.ensure_image(src.resource, true);
        self.used_now(src.resource);
        self.census_copy_dst(dst.resource);
        self.gpu_wrote(dst.resource);
        use frame::d3d::TexLocKind::*;
        match (dst.what, src.what) {
            (Subresource(n), Placed { offset, width, height, depth, row_pitch, format }) => {
                let (Some(_), Some(&(base, _))) = (self.res.images.get(&dst.resource), self.res.buffers.get(&src.resource)) else {
                    self.fail("texture upload of unknown resources", || format!("{:#x} <- {:#x}", dst.resource, src.resource));
                    return;
                };
                // One GPU range (`upload_source`; memory umem does not back is a rule-32 error).
                let Some((sbuf, soff)) = self.upload_source(base + offset, format, width, height, depth, row_pitch, dst.resource) else {
                    return;
                };
                let img = &self.res.images[&dst.resource];
                let sub = copysub::sub_layers(img.fmt, img.mips, img.layers, n);
                let bpp = copysub::plane_texel_bytes(img.fmt, sub.aspect_mask).or(fmt::dxgi(format, false).map(|f| f.1)).unwrap_or(img.bpp);
                // The source box: its corner is an offset into the footprint (`footprint_corner`, as
                // vkd3d-proton command.c:9551-9557 adds it; until 2026-11-28 the copy read the
                // footprint's top-left texels whatever the box named, audit A27), its extent the
                // copy's. The corner is counted in the footprint's own format, as the reference's
                // `src_format`; the image's where that format is not mapped.
                let (w, h, d) = b.map_or((width, height, depth), |b| copysub::box_extent(&b));
                let mut corner = 0;
                if let Some(b) = b {
                    if b.right > width || b.bottom > height || b.back > depth.max(1) {
                        // Not valid in D3D12, and its rows would be read past the memory
                        // `upload_source` found for the footprint.
                        self.fail("texture upload with a source box outside its footprint (not copied)", || format!("box {b:?} of {width}x{height}x{depth} into {:#x}", dst.resource));
                        return;
                    }
                    if (b.left, b.top, b.front) != (0, 0, 0) {
                        let (fbc, fbytes) = fmt::dxgi(format, false).map_or((fmt::is_bc(img.fmt), bpp), |f| (fmt::is_bc(f.0), f.1));
                        corner = copysub::footprint_corner(fbc, fbytes, row_pitch, height, (b.left, b.top, b.front));
                        self.note("texture upload with a source box whose corner is not (0, 0, 0) (offset into the footprint)", || format!("box {b:?} of {width}x{height}x{depth} pitch {row_pitch}: +{corner:#x} into {:#x}", dst.resource));
                    }
                }
                let img = &self.res.images[&dst.resource];
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(soff + corner)
                    .buffer_row_length(if fmt::is_bc(img.fmt) { row_pitch / bpp * 4 } else { row_pitch / bpp })
                    .buffer_image_height(height)
                    .image_subresource(sub)
                    .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: d.max(1) });
                let opt_layout = img.opt_layout;
                let dst_image = img.image;
                unsafe {
                    if opt_layout {
                        let to_dst = crate::optlayout::to_transfer_dst(dst_image, false);
                        self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst)));
                    }
                    self.vk.cmd_copy_buffer_to_image(cb, sbuf, dst_image, crate::optlayout::transfer_dst_layout(opt_layout), &[region]);
                    if opt_layout {
                        let to_rest = crate::optlayout::from_transfer_dst(dst_image);
                        self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_rest)));
                    }
                };
            }
            (Placed { offset, row_pitch, width, height, format, depth }, Subresource(n)) => {
                let (Some(_), Some(&(base, _))) = (self.res.images.get(&src.resource), self.res.buffers.get(&dst.resource)) else {
                    self.fail("texture readback of unknown resources", || format!("{:#x} -> {:#x}", src.resource, dst.resource));
                    return;
                };
                self.read_back(cb, src.resource, n, base + offset, (format, width, height, depth, row_pitch), (x, y, z), b);
            }
            (Subresource(dn), Subresource(sn)) => {
                let (Some(&d), Some(&s)) = (self.res.images.get(&dst.resource), self.res.images.get(&src.resource)) else {
                    self.fail("texture copy of unknown resources", || format!("{:#x} <- {:#x}", dst.resource, src.resource));
                    return;
                };
                let e = |v: u32| (v >> (sn % s.mips)).max(1);
                let (w, h, dp) = match s.desc.dimension {
                    4 => (e(s.desc.width as u32), e(s.desc.height), e(u32::from(s.desc.depth_or_array))),
                    _ => (e(s.desc.width as u32), e(s.desc.height), 1),
                };
                let (bx, by, bz) = b.map_or((0, 0, 0), |b| (b.left, b.top, b.front));
                let (bw, bh, bd) = b.map_or((w, h, dp), |b| copysub::box_extent(&b));
                let region = vk::ImageCopy::default()
                    .src_subresource(copysub::sub_layers(s.fmt, s.mips, s.layers, sn))
                    .src_offset(vk::Offset3D { x: bx as i32, y: by as i32, z: bz as i32 })
                    .dst_subresource(copysub::sub_layers(d.fmt, d.mips, d.layers, dn))
                    .dst_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                    .extent(vk::Extent3D { width: bw, height: bh, depth: bd.max(1) });
                self.copy_image_region(cb, &s, &d, region);
            }
            _ => self.fail("texture copy kind not supported", String::new),
        }
        self.sync.dirty = true;
        self.sync_op(|| format!("texture copy {:#x} <- {:#x}", dst.resource, src.resource));
    }

    /// ResolveSubresource. Arguments used: both subresources, clipped to the smaller extent
    /// (`resolve_extent`). Ignored, against the reference: `format`. vkd3d-proton picks the path
    /// from it and the resources' formats (command.c:12755-12810
    /// `d3d12_command_list_resolve_subresource` -> `select_resolve_path(.., format, mode)`), with a
    /// render-pass or compute resolve in the given typed format; here it is vkCmdResolveImage in
    /// the images' own format, and a typeless image is an integer one in vkback (fmt.rs `dxgi`),
    /// which Vulkan resolves by taking one sample, not the average: unresolved edges. Not proven
    /// that the title does this; the note below counts it (audit A28). If it fires: resolve
    /// through a pass with views in `format`.
    fn resolve(&mut self, dst: Id, dst_sub: u32, src: Id, src_sub: u32, format: u32) {
        self.gpu_wrote(dst);
        self.twin_copy_use(dst, src);
        self.unread_named(&[dst, src]);
        let Some(cb) = self.sync.cb else { return };
        let cb = self.pre_op(cb, "op: copy");
        let (Some(&d), Some(&s)) = (self.res.images.get(&dst), self.res.images.get(&src)) else {
            self.fail("resolve of unknown resources", || format!("{dst:#x} <- {src:#x}"));
            return;
        };
        // vkCmdResolveImage takes colour images of one format; others are counted, not recorded (invalid).
        if s.depth || d.depth || s.fmt != d.fmt {
            self.fail("resolve not recorded (depth, or formats differ: needs a render-pass resolve)", || format!("{dst:#x} {:?} <- {src:#x} {:?}", d.fmt, s.fmt));
            return;
        }
        if fmt::is_vk_integer(s.fmt) && !fmt::is_integer(format) {
            self.fail("resolve of an integer-mapped (typeless) image in a format that is not an integer one: one sample taken, not the average", || format!("{dst:#x} <- {src:#x} {:?} (resource format {}), resolve format {format}", s.fmt, s.desc.format));
        }
        let (ss, ds) = (copysub::sub_layers(s.fmt, s.mips, s.layers, src_sub), copysub::sub_layers(d.fmt, d.mips, d.layers, dst_sub));
        let ext = copysub::resolve_extent((s.desc.width as u32, s.desc.height), (d.desc.width as u32, d.desc.height), ss.mip_level, ds.mip_level);
        let r = vk::ImageResolve::default().src_subresource(ss).dst_subresource(ds).extent(ext);
        let plan = crate::optlayout::CopyLayouts::plan(s.image, s.opt_layout, d.image, d.opt_layout);
        unsafe {
            if !plan.pre_barriers().is_empty() {
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.pre_barriers()));
            }
            self.vk.cmd_resolve_image(cb, s.image, plan.src_layout, d.image, plan.dst_layout, &[r]);
            if !plan.post_barriers().is_empty() {
                self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(plan.post_barriers()));
            }
        };
        self.sync.dirty = true;
    }

    fn begin_list(&mut self, list: Id, _allocator: Id, pipeline: Id) {
        // A list starts from the default state, as boxon-gpu-vk's `State::reset` (draw.rs:960,
        // `*self = State::default(); self.pipeline = pipeline`) and D3D12's Reset: no heaps,
        // roots, buffers or targets, the default viewports, topology, stencil reference and
        // blend factor (D3D12_DEFAULT_BLEND_FACTOR_* = 1.0), and the list's initial pipeline (0:
        // none). An indexed draw before the list's own IASetIndexBuffer used the previous list's
        // buffer, and a dispatch before its own tables would read the previous list's.
        self.rec.reset(pipeline);
        self.sync.pro_root_uavs.clear();
        self.status.push(ListStatus { list, ..Default::default() });
        let seq = self.cur_seq;
        if self.tm.as_ref().is_some_and(|t| t.pending_until(seq)) {
            // CPU memory writes must not race batches still running on the GPU.
            self.wait_gpu();
            let t0 = crate::tick::Tick::now();
            if let Some(t) = self.tm.as_mut() {
                t.apply_until(seq);
            }
            self.pf("replay: apply CPU memory writes", t0);
        }
        // Copies of views not on 4 bytes are made afresh in each list (CPU writes between lists
        // pass no barrier the sync epochs count); covers present too, the next frame's reads come
        // in new lists.
        self.desc.exact.stale_all();
        if self.snap.is_none()
            && let Some((a, n)) = crate::envc!("VKB_DIFFBUF").ok().and_then(|v| v.split_once(',').map(|(a, n)| (a.to_owned(), n.to_owned())))
                && let (Ok(a), Ok(n)) = (u64::from_str_radix(a.trim_start_matches("0x"), 16), n.parse::<usize>())
                    && self.tm.as_ref().is_some_and(|t| t.is_committed(a, n as u64)) {
                        let mut v = vec![0u8; n];
                        for i in 0..n / 4096 {
                            unsafe { std::ptr::copy_nonoverlapping((a as usize + i * 4096) as *const u8, v.as_mut_ptr().add(i * 4096), 4096) };
                        }
                        self.snap = Some((a, v));
                    }
        // The issues per list are for vk-replay's report (`status`); live never reads them, and the
        // copy of every issue name per list was ~200 map copies a present (coordinator, perf-9).
        let issues = if self.live { BTreeMap::new() } else { self.issues.iter().map(|(k, v)| (k.clone(), v.n)).collect() };
        self.list_start = (self.dispatches, self.draws, self.indirects, issues);
        // Taped for the recording threads in live batches (tape.rs); per-op mode submits real ones itself.
        self.vk.list_taping.set(self.vk.taping(self.live && self.sync.batch && !self.qstats && self.sync.submitter.is_some()));
        let cb = self.vk.new_cb();
        self.sync.bound.0 = vk::CommandBuffer::null();
        self.sync.cb = Some(cb);
        self.ts(cb);
        self.sync.cb_gen += 1;
        if self.marks_on && self.marks.len() < MK_CAP as usize {
            self.prof_tags.list_start(list);
        }
        self.mark(cb, "other (list start, non-op commands)");
        if self.sync.direct {
            // Lists are decided serially on the renderer thread before tape replay, so `self.since`
            // and `pending` already hold the exact writes since the last barrier; mark a
            // barrier point for the first op of the list so it emits a narrow barrier (or skips if empty).
            self.sync.need_barrier = true;
            self.sync.war_barrier = None;
        }
    }
    fn end_list(&mut self, _list: Id) {
        self.twins_to_depth();
        self.textures_back();
        let (d0, w0, i0, ref is0) = self.list_start;
        if let Some(st) = self.status.last_mut() {
            st.dispatches = self.dispatches - d0;
            st.draws = self.draws - w0;
            st.indirects = self.indirects - i0;
            for (k, v) in self.issues.iter().filter(|_| !self.live) {
                let d = v.n - is0.get(k).copied().unwrap_or(0);
                if d > 0 {
                    st.issues.insert(k.clone(), d);
                }
            }
        }
        self.close_clamps();
        if let Some(cb) = self.sync.cb.take() {
            if self.sync.precise && !(self.sync.direct && self.sync.epoch_copies.is_empty() && self.sync.epoch_clamps.is_empty()) {
                self.close_epoch(cb);
            } else {
                self.end_pass(cb);
                self.mark(cb, "end");
                self.ts(cb);
                self.vk.end(cb);
                self.sync.ended.push(cb);
            }
        }
    }
    fn submit(&mut self, _queue: Id, lists: &[Id]) {
        if self.sync.ended.is_empty() || self.lost {
            return;
        }
        let mut cbs = std::mem::take(&mut self.sync.ended);
        // The setup work (image init, uploads, fills) goes first, in the same submission.
        let setup = self.take_setup();
        if let Some((first, _)) = &setup {
            cbs.splice(0..0, first.iter().copied());
        }
        let seq = self.cur_seq;
        if crate::envc!("VKB_TRACE").is_ok() {
            eprintln!("[submit] lists {:x?}", lists);
        }
        self.bump_serial();
        // INVARIANT (#203, #192): Only advance `last_draw_serial` when submissions include shader ops
        // (`draws`/`dispatches`/`indirects`); `FreshPiece` still gates on `last_draw_serial.max(b_ready)`.
        let shader_ops = (self.draws, self.dispatches, self.indirects);
        if shader_ops != self.sync.last_shader_ops {
            self.sync.last_shader_ops = shader_ops;
            self.sync.last_draw_serial = self.sync.serial;
        }
        // Taped lists go to the recording threads now; the submission waits for them (tape.rs).
        let tapes = self.vk.take(&cbs, self.sync.serial, self.timeline);
        let r = if self.sync.submitter.is_some() && self.sync.batch {
            self.vk.pending.borrow_mut().extend(tapes);
            self.sync.held.borrow_mut().0.extend_from_slice(&cbs);
            self.sync.held.borrow_mut().1 = self.sync.serial;
            self.flush_held();
            Ok(())
        } else {
            self.flush_held();
            let t0 = crate::tick::Tick::now();
            let mut real = cbs.clone();
            tape::resolve(&mut real, tapes.as_slice());
            let r = self.d.submit(&real, Some((self.timeline, self.sync.serial)), vk::Fence::null());
            self.pf("rec: vkQueueSubmit", t0);
            r
        };
        if let Err(e) = r {
            eprintln!("[submit] FAILED for lists {:x?}: {e}", lists);
            self.note("submit failed (device lost?)", || format!("{lists:x?}: {e}"));
            self.lost = true;
            // The timeline never reaches a serial that was not submitted: queue signals take the
            // last one submitted, so the title's fences still move (with nothing drawn).
            self.sync.serial -= 1;
            self.sync.last_draw_serial = self.sync.last_draw_serial.min(self.sync.serial);
            return;
        }
        self.vk.ledger.submitted(&cbs, self.sync.serial);
        self.sync.inflight.push((self.sync.serial, cbs));
        if let Some((_, temps)) = setup {
            self.sync.inflight_temps.push((crate::state::TimelineEpoch::gfx_only(self.sync.serial), temps));
            self.record_setup_gfx_serial(self.sync.serial);
        }
        self.submits += 1;
        if !self.sync.batch || crate::envc!("VKB_PEEK").is_ok() {
            self.wait_gpu();
        }
        if self.desc.stage_head > STAGE_SIZE / 2 {
            // The staging ring restarts only when nothing can still read it.
            self.wait_gpu();
            self.desc.stage_head = 0;
        }
        self.retire();
        if let Ok(p) = crate::envc!("VKB_PEEK") {
            for a in p.split(',') {
                if let Ok(a) = u64::from_str_radix(a.trim_start_matches("0x"), 16) {
                    if !self.tm.as_ref().is_some_and(|t| t.is_committed(a, 24)) {
                        eprintln!("[peek] {a:#x} not committed");
                        continue;
                    }
                    let w: Vec<u32> = (0..6).map(|i| unsafe { std::ptr::read_volatile((a as *const u32).add(i)) }).collect();
                    eprintln!("[peek] seq {seq} {a:#x}: {w:x?}");
                }
            }
        }
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.dispatch_call(Some((x, y, z)), None);
    }
}

impl VulkanBackend {
    /// Emits `mode == 3` stateless layout transitions for a decoded D3D12 Enhanced Barrier batch.
    ///
    /// INVARIANT (#313): only resources in `res.opt_images` (created `opt_layout` under mode 3) are
    /// transitioned, and only when the barrier's `layout` pair crosses `UNORDERED_ACCESS`
    /// (`optlayout::uav_transition`). Everything else keeps the canonical
    /// `SHADER_READ_ONLY_OPTIMAL`, so an image is never permanently demoted.
    pub(crate) fn opt_layout_group_transitions(&mut self, groups: &[frame::d3d::BarrierGroup]) {
        use frame::d3d::GroupBarrier;
        if self.res.opt_images.is_empty() {
            return;
        }
        for g in groups {
            for b in &g.barriers {
                let GroupBarrier::Texture { resource, layout, subresources, .. } = *b else { continue };
                let Some(opt) = self.res.opt_images.get(&resource).copied() else { continue };
                let Some(transition) = crate::optlayout::uav_transition(layout[0], layout[1]) else { continue };
                let range = crate::optlayout::d3d_subresource_range(&subresources, opt.mips, opt.layers);
                self.emit_opt_transition(opt.image, range, transition);
            }
        }
    }

    /// Emits `mode == 3` stateless transitions parsed from a raw `BarrierGroupsFull` payload.
    ///
    /// INVARIANT (#313): the live serial replay's fast path never decodes a `Vec<BarrierGroup>`
    /// when gpuprof census marks are off, so it calls this through
    /// `CmdSink::barrier_groups_transitions`; the marks-on path goes through
    /// [`Self::opt_layout_group_transitions`] instead. Both emit identical transitions.
    pub(crate) fn opt_layout_raw_transitions(&mut self, args: &[u8]) {
        if crate::optlayout::mode() != 3 || self.res.opt_images.is_empty() {
            return;
        }
        let opt_images = &self.res.opt_images;
        let mut hits: Vec<(vk::Image, vk::ImageSubresourceRange, crate::optlayout::UavTransition)> = Vec::new();
        crate::optlayout::for_each_raw_texture_barrier(args, |resource, before, after, sub| {
            let Some(opt) = opt_images.get(&resource).copied() else { return };
            let Some(transition) = crate::optlayout::uav_transition(before, after) else { return };
            hits.push((opt.image, crate::optlayout::d3d_subresource_range(sub, opt.mips, opt.layers), transition));
        });
        for (image, range, transition) in hits {
            self.emit_opt_transition(image, range, transition);
        }
    }

    /// Emits `mode == 3` stateless transitions for legacy `ResBarrier::Transition` UAV state changes.
    ///
    /// INVARIANT (#313): `flags & 1` is `BEGIN_ONLY` (the `END_ONLY` half carries the state change),
    /// so only the non-`BEGIN_ONLY` barrier transitions. `UNORDERED_ACCESS = 0x8`; a legacy
    /// subresource index is encoded as `[index, 0, 0, 0, 0, 0]` and decoded by
    /// `optlayout::d3d_subresource_range`.
    pub(crate) fn opt_layout_legacy_transitions(&mut self, barriers: &[frame::d3d::ResBarrier]) {
        use frame::d3d::ResBarrier;
        if self.res.opt_images.is_empty() {
            return;
        }
        for &b in barriers {
            let ResBarrier::Transition { resource, subresource, before, after, flags } = b else { continue };
            if flags & 1 != 0 {
                continue;
            }
            let Some(opt) = self.res.opt_images.get(&resource).copied() else { continue };
            let Some(transition) = crate::optlayout::legacy_uav_transition(before, after) else { continue };
            let range = crate::optlayout::d3d_subresource_range(&[subresource, 0, 0, 0, 0, 0], opt.mips, opt.layers);
            self.emit_opt_transition(opt.image, range, transition);
        }
    }

    /// Records one `mode == 3` image transition on the current list buffer (after `end_pass`) or,
    /// with no open command buffer, on the setup stream ahead of any Execute, and counts it.
    pub(crate) fn emit_opt_transition(
        &mut self,
        image: vk::Image,
        range: vk::ImageSubresourceRange,
        transition: crate::optlayout::UavTransition,
    ) {
        match self.sync.cb {
            Some(cb) => {
                // INVARIANT (#313): never record an image barrier inside an open dynamic render
                // pass. `end_pass` returns bound `opt_layout` targets to
                // `SHADER_READ_ONLY_OPTIMAL`, exactly the `old_layout` of a UAV entry.
                self.end_pass(cb);
                let bar = crate::optlayout::transition_barrier(image, range, transition);
                unsafe {
                    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&bar));
                    self.vk.cmd_pipeline_barrier2(cb, &dep);
                }
            }
            None => {
                // INVARIANT (#313): the transition is queued on the setup stream here, so flush any
                // earlier `UNDEFINED -> SHADER_READ_ONLY_OPTIMAL` setup transition for the same image
                // first (as `optdemote.rs` does); otherwise the setup buffer could record the new
                // layout before the image's initial one.
                if let Err(e) = self.flush_pending_img_barriers() {
                    self.note("opt_layout barrier: pending image setup flush failed", || e);
                }
                let _ = self.record_setup(crate::gpuprof::SETUP_OTHER, |d, cb| unsafe {
                    let bar = crate::optlayout::transition_barrier(image, range, transition);
                    let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&bar));
                    d.dev.cmd_pipeline_barrier2(cb, &dep);
                });
            }
        }
        use std::sync::atomic::Ordering::Relaxed;
        match transition {
            crate::optlayout::UavTransition::Enter { .. } => {
                crate::optlayout::OPT_UAV_ENTER.fetch_add(1, Relaxed);
            }
            crate::optlayout::UavTransition::Exit => {
                crate::optlayout::OPT_UAV_EXIT.fetch_add(1, Relaxed);
            }
            crate::optlayout::UavTransition::Discard => {}
        }
    }

    /// Applies a pre-classified D3D12 Enhanced Barrier batch requirement on the live replay
    /// path, eliding pure read-to-read / `SYNC_NONE` batches and narrowing WAR-only batches to
    /// an execution-only barrier unless `VKB_SYNC=title-all` is set (#227).
    pub(crate) fn apply_ebarrier_need(&mut self, need: crate::sync::EBarrierNeed) {
        self.sync.sync_stats.title_barriers += 1;
        if !crate::sync::skip_rr_enabled() {
            self.sync.need_barrier = true;
            self.sync.war_barrier = None;
            return;
        }
        match need {
            crate::sync::EBarrierNeed::None => {
                self.sync.sync_stats.title_barriers_skipped += 1;
            }
            crate::sync::EBarrierNeed::WarOnly { src, dst } => {
                if !self.sync.need_barrier {
                    crate::sync::merge_war(&mut self.sync.war_barrier, src, dst);
                }
            }
            crate::sync::EBarrierNeed::Memory => {
                self.sync.need_barrier = true;
                self.sync.war_barrier = None;
            }
        }
    }
}

impl VulkanBackend {
    /// Clamps an indirect `DispatchMeshX` record in the existing clamp prologue and draws the
    /// clamped copy from scratch (`#170`). The title's record is never read on the CPU.
    fn record_mesh_indirect(&mut self, loc: umem::GpuLocation, at: u64) {
        let Some(cb) = self.sync.cb else { return };
        let Some((sbuf, saddr)) = self.pipes.scratch.as_ref().map(|s| (s.buf, s.addr)) else {
            self.fail("indirect DispatchMeshX without a clamp scratch buffer (dropped)", || format!("{at:#x}"));
            return;
        };
        let off = (self.pipes.scratch_next % SCRATCH_SLOTS) * 32;
        self.pipes.scratch_next += 1;
        let mut pc = [0u8; 32];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..16].copy_from_slice(&(saddr + off).to_le_bytes());
        pc[16..20].copy_from_slice(&3u32.to_le_bytes());
        let tag = self.pipes.clamp_tags.tag(self.pipes.scratch_next, self.rec.cur_pipeline, self.present_no);
        pc[20..24].copy_from_slice(&tag.to_le_bytes());
        if self.marks_on {
            self.prof_tags.record_indirect(3, false);
        }
        if self.marks_on && self.prof_indirect.len() < MK_CAP as usize {
            self.prof_indirect.push((self.rec.cur_pipeline, off, 3));
        }
        if self.sync.precise && !self.sync.direct {
            self.sync.epoch_clamps.push(pc);
        } else if self.sync.direct {
            let overlaps_uav = self.sync.clamp_pro.is_some() && self.pro_uav_overlaps(at, 12, None);
            let at_risk = overlaps_uav && !self.sync.epoch_copies.is_empty();
            if at_risk {
                let p = self.rec.cur_pipeline;
                self.note("indirect DispatchMeshX clamped in its epoch's prologue after shader writes", || format!("pipeline {p:#x}"));
            }
            let (pro, inline) = self.split_clamp_prologue(cb, overlaps_uav);
            self.record_clamp(pro, inline, &pc);
            self.sync.sync_stats.clamps += 1;
        } else {
            unsafe {
                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.clamp.0);
                self.vk.cmd_push_constants(cb, self.pipes.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.vk.cmd_dispatch(cb, 1, 1, 1);
            }
            self.sync.bound.0 = vk::CommandBuffer::null();
        }
        self.sync.dirty = true;
        if !self.sync.batch {
            self.sync_op(|| "clamp".to_string());
            if self.sync.cb.is_none() {
                return;
            }
        }
        self.draw_call(crate::mesh_x_indirect(umem::GpuLocation {
            buffer: sbuf,
            offset: off,
            device_address: 0,
            remaining: 12,
        }));
        self.indirects += 1;
    }

}

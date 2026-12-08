//! Zero-allocation fast-path list call replay (`Live::run_list_inner`): decodes hot list entries
//! straight from `&c.args` into `VulkanBackend` using stack buffers, avoiding per-call `Vec`
//! allocations and large `CallRec` enum copies. Uncommon entries or oversized slices fall back
//! to `frame::decode::decode_call`.

use super::*;

impl Live {
    /// Decodes and replays `c` without heap allocations when `c.entry` is a hot list call with
    /// stack-bounded slices. Returns `false` to fall back to `decode::decode_call`.
    #[inline]
    pub(super) fn run_fast_call(
        &mut self,
        list: u64,
        c: &Rec,
        args: &[u8],
        targets: &[(u64, [u8; TargetRecord::SIZE])],
    ) -> bool {
        let Some(e) = Entry::from_u16(c.entry) else {
            return false;
        };
        let mut a = frame::rd::Rd::new(args);
        let seq = c.seq;
        match e {
            Entry::ListClose => self.be.end_list(list),
            Entry::ListReset => {
                let allocator = a.u64();
                let pipeline = a.u64();
                if pipeline != 0 {
                    self.obj(pipeline, seq);
                }
                self.be.begin_list(list, allocator, pipeline);
            }
            Entry::Draw => self.be.draw(a.u32(), a.u32(), a.u32(), a.u32()),
            Entry::DrawIndexed => self.be.draw_indexed(a.u32(), a.u32(), a.u32(), a.i32(), a.u32()),
            Entry::Dispatch => self.be.dispatch(a.u32(), a.u32(), a.u32()),
            Entry::DispatchMesh => self.be.dispatch_mesh(a.u32(), a.u32(), a.u32()),
            Entry::DispatchMeshX => self.be.dispatch_mesh_x(a.u32(), a.u64(), a.u64(), a.u64()),
            Entry::ExecuteIndirect => {
                let (sig, max, args, off, cnt, coff) = (a.u64(), a.u32(), a.u64(), a.u64(), a.u64(), a.u64());
                self.obj(sig, seq);
                self.obj(args, seq);
                self.obj(cnt, seq);
                self.be.execute_indirect(sig, max, args, off, cnt, coff);
            }
            Entry::SetPipeline => {
                let p = a.u64();
                self.obj(p, seq);
                self.be.set_pipeline(p);
            }
            Entry::GraphicsTable => self.be.set_root_table(Stage::Graphics, a.u32(), a.u64()),
            Entry::ComputeTable => self.be.set_root_table(Stage::Compute, a.u32(), a.u64()),
            Entry::GraphicsConstant => {
                let (slot, value, offset) = (a.u32(), a.u32(), a.u32());
                self.be.set_root_constants(Stage::Graphics, slot, offset, &[value]);
            }
            Entry::ComputeConstant => {
                let (slot, value, offset) = (a.u32(), a.u32(), a.u32());
                self.be.set_root_constants(Stage::Compute, slot, offset, &[value]);
            }
            Entry::GraphicsConstants | Entry::ComputeConstants => {
                let stage = if e == Entry::ComputeConstants { Stage::Compute } else { Stage::Graphics };
                let (slot, count) = (a.u32(), a.u32());
                let values = a.bytes().unwrap_or(&[]);
                let offset = a.u32();
                let n = (count as usize).min(values.len() / 4);
                if n > 64 {
                    return false;
                }
                let mut buf = [0u32; 64];
                for (dst, chunk) in buf[..n].iter_mut().zip(values.chunks_exact(4)) {
                    *dst = u32::from_le_bytes(chunk.try_into().unwrap());
                }
                self.be.set_root_constants(stage, slot, offset, &buf[..n]);
            }
            Entry::GraphicsView => self.be.set_root_view(Stage::Graphics, a.u32(), a.u64()),
            Entry::ComputeView => self.be.set_root_view(Stage::Compute, a.u32(), a.u64()),
            Entry::Topology => self.be.set_topology(a.u32()),
            Entry::StencilRef => self.be.set_stencil_ref(a.u32()),
            Entry::IndexBuffer => self.be.set_index_buffer(a.bytes().and_then(IndexView::parse)),
            Entry::VertexBuffers => {
                let (start, _count) = (a.u32(), a.u32());
                let b = a.bytes().unwrap_or(&[]);
                let n = b.len() / VertexView::SIZE;
                if n > 16 {
                    return false;
                }
                let mut buf = [VertexView { address: 0, size: 0, stride: 0 }; 16];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.chunks_exact(VertexView::SIZE)) {
                    *dst = VertexView::parse_one(chunk);
                }
                self.be.set_vertex_buffers(start, &buf[..n]);
            }
            Entry::Viewports => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                let n = b.len() / Viewport::SIZE;
                if n > 16 {
                    return false;
                }
                let mut buf = [Viewport { x: 0.0, y: 0.0, w: 0.0, h: 0.0, min_depth: 0.0, max_depth: 0.0 }; 16];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.chunks_exact(Viewport::SIZE)) {
                    *dst = Viewport::parse_one(chunk);
                }
                self.be.set_viewports(&buf[..n]);
            }
            Entry::Scissors => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                let n = b.len() / Rect::SIZE;
                if n > 16 {
                    return false;
                }
                let mut buf = [Rect { left: 0, top: 0, right: 0, bottom: 0 }; 16];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.chunks_exact(Rect::SIZE)) {
                    *dst = Rect::parse_one(chunk);
                }
                self.be.set_scissors(&buf[..n]);
            }
            Entry::Barrier => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                let n = b.len() / ResBarrier::SIZE;
                if n > 16 {
                    return false;
                }
                let mut buf = [ResBarrier::Other(0); 16];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.chunks_exact(ResBarrier::SIZE)) {
                    let x = ResBarrier::parse_one(chunk);
                    match x {
                        ResBarrier::Transition { resource, .. } | ResBarrier::Uav { resource } => {
                            self.obj(resource, seq);
                        }
                        ResBarrier::Aliasing { before, after } => {
                            self.obj(before, seq);
                            self.obj(after, seq);
                        }
                        ResBarrier::Other(_) => {}
                    }
                    *dst = x;
                }
                self.be.barrier(&buf[..n]);
            }
            Entry::Heaps => {
                let _n = a.u32();
                let b = a.bytes().unwrap_or(&[]);
                let n = b.len() / 8;
                if n > 4 {
                    return false;
                }
                let mut buf = [0u64; 4];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.chunks_exact(8)) {
                    let x = u64::from_le_bytes(chunk.try_into().unwrap());
                    self.obj(x, seq);
                    *dst = x;
                }
                self.be.set_heaps(&buf[..n]);
            }
            Entry::Targets => {
                let count = a.u32();
                let hb = a.bytes().unwrap_or(&[]);
                let single = a.i32() != 0;
                let depth = a.bytes().filter(|b| b.len() >= 8).map(|b| u64::from_le_bytes(b[..8].try_into().unwrap()));
                let hn = hb.len() / 8;
                let n = if single && hn == 0 { 0 } else if single { count as usize } else { (count as usize).min(hn) };
                if n > 8 || hn > 8 {
                    return false;
                }
                let mut rts = [TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8];
                if n > 0 {
                    if single {
                        let base = u64::from_le_bytes(hb[..8].try_into().unwrap());
                        for (i, dst) in rts[..n].iter_mut().enumerate() {
                            *dst = self.target(targets, base + i as u64 * 128, false, seq);
                        }
                    } else {
                        for (dst, chunk) in rts[..n].iter_mut().zip(hb.chunks_exact(8)) {
                            let h = u64::from_le_bytes(chunk.try_into().unwrap());
                            *dst = self.target(targets, h, false, seq);
                        }
                    }
                }
                let d = depth.map(|h| self.target(targets, h, true, seq));
                self.be.set_targets(&rts[..n], d);
            }
            Entry::BarrierGroupsFull => {
                let count = a.u32();
                let groups = a.bytes().unwrap_or(&[]);
                let n = (groups.len() / 16).min(count as usize);
                let no_present_call = crate::envc!("VKB_PRESENT_CALL").is_err();
                for i in 0..n {
                    let kind = frame::rd::u32_at(groups, i * 16);
                    let b = a.bytes().unwrap_or(&[]);
                    match kind {
                        1 => {
                            for chunk in b.chunks_exact(64) {
                                let resource = frame::rd::u64_at(chunk, 24);
                                self.obj(resource, seq);
                                if frame::rd::u32_at(chunk, 20) == 31 && no_present_call {
                                    self.present_hint = Some(resource);
                                    if !self.present_planes.contains(&resource) {
                                        self.present_planes.push(resource);
                                    }
                                }
                            }
                        }
                        2 => {
                            for chunk in b.chunks_exact(40) {
                                self.obj(frame::rd::u64_at(chunk, 16), seq);
                            }
                        }
                        _ => {}
                    }
                }
                self.be.barrier_groups(&[]);
            }
            Entry::ListResetX | Entry::CopyResourceX | Entry::CopyTextureRegionX => {}
            Entry::Sync => self.be.sync(a.u32(), a.u32(), a.u64(), a.u64()),
            Entry::DepthBounds => self.be.set_depth_bounds(a.f32(), a.f32()),
            Entry::BlendFactor => {
                let f = a.bytes().filter(|b| b.len() >= 16).map(|b| [
                    frame::rd::f32_at(b, 0),
                    frame::rd::f32_at(b, 4),
                    frame::rd::f32_at(b, 8),
                    frame::rd::f32_at(b, 12),
                ]);
                self.be.set_blend_factor(f);
            }
            Entry::CopyBufferRegion => {
                let (dst, dst_offset, src, src_offset, len) = (a.u64(), a.u64(), a.u64(), a.u64(), a.u64());
                self.obj(dst, seq);
                self.obj(src, seq);
                self.be.copy_buffer_region(dst, dst_offset, src, src_offset, len);
            }
            Entry::CopyResource => {
                let (dst, src) = (a.u64(), a.u64());
                self.obj(dst, seq);
                self.obj(src, seq);
                self.be.copy_resource(dst, src);
            }
            Entry::CopyMemory => self.be.copy_memory(a.u64(), a.u64(), a.u64(), a.u32()),
            Entry::Write32 => {
                let (address, value, _a, _b) = (a.u64(), a.u32(), a.u32(), a.u32());
                self.be.write_value(address, u64::from(value), 32);
            }
            Entry::Write64 => {
                let (address, value, _a, flags) = (a.u64(), a.u64(), a.u32(), a.u32());
                let v = match flags {
                    1 => gpu_clock(),
                    2 => system_clock(),
                    _ => value,
                };
                self.be.write_value(address, v, 64);
                if flags == 1 || flags == 2 {
                    self.be.stamps.push((address, flags as u8, 1, 8));
                }
            }
            Entry::WaitValue => self.be.wait_value(a.u64(), a.u32(), a.u64(), 32),
            Entry::WaitValue64 => self.be.wait_value(a.u64(), a.u32(), a.u64(), 64),
            Entry::QueryMark => self.be.query_mark(a.u64(), a.u32(), a.u32()),
            Entry::AllocateUpload => self.be.allocate_upload(a.u64(), a.u64(), a.u64()),
            _ => return false,
        }
        true
    }
}

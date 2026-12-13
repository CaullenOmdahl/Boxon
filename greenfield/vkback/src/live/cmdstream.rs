//! Command-stream replay & unified zero-allocation `frame::rd::Rd` wire decoder (#186).
//!
//! ## Ownership & Threading
//! - Serial replay (`Live::run_list_inner` on `vkback-live`) drives [`dispatch_wire_entry`]
//!   through [`CmdSinkAdapter`] and falls back to [`frame::decode::decode_call`] +
//!   [`replay_decoded_call`] when `self.trace` is enabled or a slice exceeds serial stack caps.
//! - Stage 2 parallel workers (`live/execworker.rs::record_one_list`) drive the exact same
//!   [`dispatch_wire_entry`] wire decoder through `WorkerVisitor`, while Stage 1 (`execpar.rs`,
//!   `liststage.rs`) reuses [`parse_targets_wire`], [`parse_dispatch_x_wire`],
//!   [`parse_copy_texture_region_wire`], [`query_result_bytes`], and `sync::scan_ebarrier_groups_raw`.
//!
//! ## Dataflow & Invariants
//! - Every slice-count cap (`GraphicsConstants`/`ComputeConstants` `n > ROOT_CONST_CAP`,
//!   `VertexBuffers` `n > 16`, `Viewports` `n > 16`, `Scissors`/`ClearRtv`/`ClearDsv`/`ClearUavUint`/`ClearUavFloat` rect counts `n > 16`,
//!   `Barrier` `n > 16`, `Heaps` `n > 4`, `Targets` `n > 8 || hn > 8`) is checked BEFORE calling
//!   any visitor method when `ALLOW_OVERSIZED_SLICES == false`, keeping serial fallback side-effect-free.
//! - `ClearUavUint`/`ClearUavFloat` (#213) carry the slot's three words in the call (`parse_clear_uav_wire`,
//!   shared with Stage 1); [`CmdSink::uav`] resolves them through the view table, so no slot read is involved.
//! - `DispatchX` encodes 4 raw little-endian `u32`s (`x, y, z, flags`) matching `boxon-gpu-vk`
//!   and `frame::decode::Call::DispatchX` (never length-prefixed `Rd::bytes`).
//! - `BarrierGroupsFull` scans texture barriers for `layout[1] == 31` (PRESENT) to update
//!   `present_hint` and `present_planes`, and `Targets` guards `n > 0` before indexing `handles[0]`
//!   when `single` is set.
//! - `ev_counts[5]` counts every replayed list call (fast path or decoded fallback), excluding
//!   records that fail `decode_call`.

use super::*;

/// Sink abstraction shared by [`run_fast_call`] and [`replay_decoded_call`] so production replay
/// (`Live`) and differential unit tests execute the exact same decoding and dispatch paths.
pub(super) trait CmdSink {
    type Be: Backend;

    /// Returns the underlying [`Backend`] for issuing taped GPU commands.
    fn be_mut(&mut self) -> &mut Self::Be;
    /// Returns `true` when single-frame `gpuprof` census collection is active (#226).
    fn marks_on(&self) -> bool {
        false
    }
    /// Handles a fast-path `BarrierGroupsFull` call without allocating `Vec<BarrierGroup>` when
    /// `gpuprof` census collection is inactive (#227).
    fn barrier_groups_classified(&mut self, need: crate::sync::EBarrierNeed) {
        let _ = need;
        self.be_mut().barrier_groups(&[]);
    }
    /// `#313` mode 3: emits stateless UAV layout transitions from the raw `BarrierGroupsFull`
    /// payload on the same fast path that avoids `Vec<BarrierGroup>` (the `marks_on` path goes
    /// through [`Self::be_mut`] -> `Backend::barrier_groups` instead).
    fn barrier_groups_transitions(&mut self, _args: &[u8]) {}
    /// Ensures object `id` is created/alive in the backend at stream sequence `seq`.
    fn obj(&mut self, id: u64, seq: u64);
    /// Resolves a render-target or depth-stencil handle against the call's captured `records`.
    fn target(
        &mut self,
        records: &[(u64, [u8; TargetRecord::SIZE])],
        handle: u64,
        depth: bool,
        seq: u64,
    ) -> TargetRef;
    /// Resolves the view of a UAV clear against the slot words the call carried.
    fn uav(&mut self, handle: u64, words: Option<[u32; 3]>, resource: u64, seq: u64) -> UavRef;
    /// Records a texture transitioned to layout 31 (`PRESENT`) for presentation tracking.
    fn record_present_hint(&mut self, resource: u64);
    /// Appends a CPU-updated GPU/system timestamp stamp for `Write64` (`flags` 1 or 2).
    fn push_stamp(&mut self, address: u64, kind: u8);
    /// Updates the backend's cached GPU clock before `ResolveQueries`.
    fn set_gpu_clock(&mut self, clock: u64);
    /// Dispatches console extended compute (`DispatchX` four-word payload).
    fn dispatch_x(&mut self, a: u32, b: u32, c: u32, d: u32);
    /// Reports a `DispatchX` record shorter than 16 bytes.
    fn note_short_dispatch_x(&mut self, len: usize);
    /// Reports a pointer-only `BarrierGroups` record reaching the live path without groups.
    fn fail_barrier_groups_without_groups(&mut self, list: u64, seq: u64, count: u32);
    /// Reports a decoded `Call` variant not handled on the live replay path.
    fn fail_unhandled_call(&mut self, list: u64, seq: u64, call: &Call<'_>);
}

impl CmdSink for Live {
    type Be = VulkanBackend;

    #[inline]
    fn be_mut(&mut self) -> &mut Self::Be {
        &mut self.be
    }

    #[inline]
    fn marks_on(&self) -> bool {
        self.be.marks_on
    }

    #[inline]
    fn barrier_groups_classified(&mut self, need: crate::sync::EBarrierNeed) {
        self.be.apply_ebarrier_need(need);
    }

    #[inline]
    fn barrier_groups_transitions(&mut self, args: &[u8]) {
        self.be.opt_layout_raw_transitions(args);
    }

    #[inline]
    fn obj(&mut self, id: u64, seq: u64) {
        Live::obj(self, id, seq);
    }

    #[inline]
    fn target(
        &mut self,
        records: &[(u64, [u8; TargetRecord::SIZE])],
        handle: u64,
        depth: bool,
        seq: u64,
    ) -> TargetRef {
        Live::target(self, records, handle, depth, seq)
    }

    #[inline]
    fn uav(&mut self, handle: u64, words: Option<[u32; 3]>, resource: u64, seq: u64) -> UavRef {
        Live::uav(self, handle, words, resource, seq)
    }

    #[inline]
    fn record_present_hint(&mut self, resource: u64) {
        self.present_hint = Some(resource);
        if !self.present_planes.contains(&resource) {
            self.present_planes.push(resource);
        }
    }

    #[inline]
    fn push_stamp(&mut self, address: u64, kind: u8) {
        self.be.stamps.push((address, kind, 1, 8));
    }

    #[inline]
    fn set_gpu_clock(&mut self, clock: u64) {
        self.be.gpu_clock = clock;
    }

    fn dispatch_x(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.be.dispatch_x(a, b, c, d);
    }

    fn note_short_dispatch_x(&mut self, len: usize) {
        self.be.note("DispatchX shorter than its four words (dropped)", || format!("{len} bytes"));
    }

    fn fail_barrier_groups_without_groups(&mut self, list: u64, seq: u64, count: u32) {
        self.be.fail("BarrierGroups record without its groups (barriers not run)", || {
            format!("list {list:#x} seq {seq} count {count}")
        });
    }

    fn fail_unhandled_call(&mut self, list: u64, seq: u64, call: &Call<'_>) {
        // A list call this match does not run (rule 32: was a silent `_ => {}`).
        self.be.fail("list call not handled by the live path (left out)", || {
            let mut d = format!("list {list:#x} seq {seq}: {call:?}");
            d.truncate(400);
            d
        });
    }
}

impl Live {
    /// Replays `cl`'s calls in `picks` order (`(call_index, replay_slot_reads)`) onto `self.be`.
    ///
    /// Uses [`run_fast_call`] when `self.trace` is `None` and falls back to
    /// [`frame::decode::decode_call`] + [`replay_decoded_call`] for trace mode, unhandled
    /// entries, or slice counts exceeding stack buffer caps.
    pub(super) fn run_list_inner(
        &mut self,
        list: u64,
        cl: &ClosedList,
        picks: impl Iterator<Item = (usize, bool)>,
    ) {
        let calls = cl.calls.as_slice();
        for (i, with_slots) in picks {
            let c = &calls[i];
            let args = cl.args(c);
            let seq = c.seq;
            if self.trace.is_none() {
                self.be.tick(seq);
                if with_slots {
                    self.slot_reads(cl.slots(c), seq);
                }
                if run_fast_call(self, list, seq, c.entry, args, cl.targets(c)) {
                    self.ev_counts[5] += 1;
                    continue;
                }
            }
            let rec = match decode::decode_call(c.entry, list, args) {
                Ok(r) => r,
                Err(e) => {
                    // A list call that does not decode is left out (rule 32: logged and counted, not silent).
                    self.be.fail("list call record does not decode (left out)", || {
                        format!(
                            "entry {:?} this {list:#x} list {list:#x} seq {}: {e:?}; args ({} bytes) {:02x?}",
                            c.entry,
                            c.seq,
                            args.len(),
                            &args[..args.len().min(64)]
                        )
                    });
                    continue;
                }
            };
            self.ev_counts[5] += 1;
            if let Some(t) = self.trace.as_mut() {
                use std::io::Write;
                let mut line = format!("{list:#x} {:?}", rec.call);
                line.truncate(400);
                if let Call::SetPipeline(p) = rec.call {
                    line.push_str(&format!(" = {}", self.be.pipeline_desc(p)));
                }
                if let Call::VertexBuffers { views, .. } = &rec.call {
                    for v in views.iter().take(1) {
                        let mut b = [0u8; 96];
                        if read_self(v.address, &mut b) {
                            let f: Vec<String> = b
                                .as_chunks::<4>().0.iter()
                                .map(|c| {
                                    let x = f32::from_le_bytes(*c);
                                    format!("{x:.3}")
                                })
                                .collect();
                            line.push_str(&format!(" data {}", f.join(" ")));
                        }
                    }
                }
                let _ = writeln!(t, "{line}");
            }
            if self.trace.is_some() {
                self.be.tick(seq);
                if with_slots {
                    self.slot_reads(cl.slots(c), seq);
                }
            }
            replay_decoded_call(self, list, seq, cl.targets(c), rec.call);
        }
    }
}

#[inline]
fn record_res_barrier<S: CmdSink>(sink: &mut S, b: ResBarrier, seq: u64) {
    match b {
        ResBarrier::Transition { resource, .. } | ResBarrier::Uav { resource } => {
            sink.obj(resource, seq);
        }
        ResBarrier::Aliasing { before, after } => {
            sink.obj(before, seq);
            sink.obj(after, seq);
        }
        ResBarrier::Other(_) => {}
    }
}

#[inline]
fn root_constants_stack<S: CmdSink>(
    sink: &mut S,
    stage: Stage,
    slot: u32,
    offset: u32,
    values: &[u8],
    n: usize,
) {
    let mut buf = [0u32; 64];
    for (dst, chunk) in buf[..n].iter_mut().zip(values.as_chunks::<4>().0.iter()) {
        *dst = u32::from_le_bytes(*chunk);
    }
    sink.be_mut().set_root_constants(stage, slot, offset, &buf[..n]);
}

#[inline]
fn resolve_targets_stack<S: CmdSink>(
    sink: &mut S,
    targets: &[(u64, [u8; TargetRecord::SIZE])],
    seq: u64,
    n: usize,
    single: bool,
    depth: Option<u64>,
    mut handle_at: impl FnMut(usize) -> u64,
) {
    let mut rts = [TargetRef { handle: 0, resource: 0, desc: None, depth: false }; 8];
    // INVARIANT: guard `n > 0` before reading handle 0 when `single` is set (empty descriptor array).
    if n > 0 {
        if single {
            let base = handle_at(0);
            for (i, dst) in rts[..n].iter_mut().enumerate() {
                *dst = sink.target(targets, base + i as u64 * 128, false, seq);
            }
        } else {
            for (i, dst) in rts[..n].iter_mut().enumerate() {
                *dst = sink.target(targets, handle_at(i), false, seq);
            }
        }
    }
    let d = depth.map(|h| sink.target(targets, h, true, seq));
    sink.be_mut().set_targets(&rts[..n], d);
}

#[inline]
fn write64<S: CmdSink>(sink: &mut S, address: u64, value: u64, flags: u32) {
    // Flag 1: the GPU timestamp (100 MHz), 2: the system timestamp (the title's
    // QPC, 10 MHz). Written now, and again by the CPU once the GPU has run the list
    // (`stamps`), as the D3D12 path writes them when the list has run.
    let v = write64_value(value, flags);
    sink.be_mut().write_value(address, v, 64);
    if flags == 1 || flags == 2 {
        sink.push_stamp(address, flags as u8);
    }
}

fn u32s_n(b: &[u8], n: u32) -> Vec<u32> {
    b.as_chunks::<4>().0.iter().take(n as usize).map(|c| u32::from_le_bytes(*c)).collect()
}

/// Zero-allocation parsed view of `Entry::Targets` wire arguments (#186).
pub(super) struct WireTargets<'a> {
    pub(super) handles_bytes: &'a [u8],
    pub(super) single: bool,
    pub(super) depth: Option<u64>,
    pub(super) hn: usize,
    pub(super) n: usize,
}

impl WireTargets<'_> {
    #[inline]
    pub(super) fn handle_at(&self, i: usize) -> u64 {
        u64::from_le_bytes(self.handles_bytes[i * 8..i * 8 + 8].try_into().unwrap())
    }

    /// Resolves render-target handle `i` (`0..self.n`), preserving `single` descriptor-stride indexing.
    #[inline]
    pub(super) fn rt_handle(&self, i: usize) -> u64 {
        if self.single { self.handle_at(0) + i as u64 * 128 } else { self.handle_at(i) }
    }
}

/// Decodes `Entry::Targets` wire bytes without heap allocation (#186).
#[inline]
pub(super) fn parse_targets_wire(args: &[u8]) -> WireTargets<'_> {
    let mut a = frame::rd::Rd::new(args);
    let count = a.u32();
    let handles_bytes = a.bytes().unwrap_or(&[]);
    let single = a.i32() != 0;
    let depth = a.bytes().filter(|b| b.len() >= 8).map(|b| u64::from_le_bytes(b[..8].try_into().unwrap()));
    let hn = handles_bytes.len() / 8;
    // INVARIANT: guard `n > 0` before reading handle 0 when `single` is set (empty descriptor array).
    let n = if single && hn == 0 {
        0
    } else if single {
        count as usize
    } else {
        (count as usize).min(hn)
    };
    WireTargets { handles_bytes, single, depth, hn, n }
}

/// Decodes `Entry::DispatchX` wire bytes (4 raw LE `u32` words: `x, y, z, flags`) (#186).
#[inline]
pub(super) fn parse_dispatch_x_wire(args: &[u8]) -> Option<(u32, u32, u32, u32)> {
    if args.len() < 16 {
        return None;
    }
    let w = |i: usize| u32::from_le_bytes(args[4 * i..4 * i + 4].try_into().unwrap());
    Some((w(0), w(1), w(2), w(3)))
}

/// Decodes `Entry::CopyTextureRegion` wire bytes (#186).
#[inline]
pub(super) fn parse_copy_texture_region_wire(
    args: &[u8],
) -> (Option<TexLoc>, u32, u32, u32, Option<TexLoc>, Option<frame::d3d::Box3>) {
    let mut a = frame::rd::Rd::new(args);
    let dst = a.bytes().and_then(TexLoc::parse);
    let (x, y, z) = (a.u32(), a.u32(), a.u32());
    let src = a.bytes().and_then(TexLoc::parse);
    let src_box = a.bytes().and_then(frame::d3d::Box3::parse);
    (dst, x, y, z, src, src_box)
}

/// Returns per-query byte stride for `Entry::ResolveQueries` query `kind` (#186).
#[inline]
pub(super) fn query_result_bytes(kind: u32) -> u64 {
    match kind {
        0..=2 => 8,
        3 => 88,
        _ => 16,
    }
}

/// Computes the 64-bit value written by `Entry::Write64` (`flags` 1 = GPU clock, 2 = system QPC) (#186).
#[inline]
pub(super) fn write64_value(value: u64, flags: u32) -> u64 {
    match flags {
        1 => gpu_clock(),
        2 => system_clock(),
        _ => value,
    }
}

/// Single visitor contract driven by [`dispatch_wire_entry`] for both serial replay
/// ([`CmdSinkAdapter`]) and parallel Stage 2 command-list workers (`execworker::WorkerVisitor`).
// INVARIANT (#186): Single zero-allocation wire-call visitor shared across serial and parallel replay.
pub(super) trait FastCmdVisitor {
    const ROOT_CONST_CAP: usize;
    const ALLOW_OVERSIZED_SLICES: bool;

    fn list_reset(&mut self, allocator: u64, pipeline: u64);
    fn list_close(&mut self);
    fn draw(&mut self, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32);
    fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    );
    fn dispatch(&mut self, x: u32, y: u32, z: u32);
    fn dispatch_x(&mut self, x: u32, y: u32, z: u32, flags: u32);
    fn dispatch_x_short(&mut self, len: usize);
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32);
    fn dispatch_mesh_x(&mut self, groups: u32, a: u64, b: u64, c: u64);
    fn set_shading_rate(&mut self, rate: u32, comb0: u32, comb1: u32);
    fn set_shading_rate_image(&mut self, resource: u64);
    fn set_quad_sample_mask(&mut self, mask: u64);
    fn execute_indirect(&mut self, sig: u64, max: u32, args: u64, off: u64, cnt: u64, coff: u64);
    fn set_pipeline(&mut self, p: u64);
    fn set_root_table(&mut self, stage: Stage, slot: u32, handle: u64);
    fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]);
    fn set_root_view(&mut self, stage: Stage, slot: u32, address: u64);
    fn set_topology(&mut self, topology: u32);
    fn set_stencil_ref(&mut self, value: u32);
    fn set_depth_bounds(&mut self, min: f32, max: f32);
    fn set_blend_factor(&mut self, factor: Option<[f32; 4]>);
    fn set_index_buffer(&mut self, view: Option<IndexView>);
    fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]);
    fn set_viewports(&mut self, viewports: &[Viewport]);
    fn set_scissors(&mut self, scissors: &[Rect]);
    fn set_heaps(&mut self, heaps: &[u64]);
    fn set_targets(&mut self, wt: WireTargets<'_>);
    fn barrier(&mut self, barriers: &[ResBarrier]);
    fn barrier_groups_ptr(&mut self, count: u32) -> bool;
    fn barrier_groups_full(&mut self, args: &[u8]);
    fn sync(&mut self, a: u32, b: u32, c: u64, d: u64);
    fn clear_rtv(&mut self, handle: u64, color: [f32; 4], rects: &[Rect]);
    fn clear_dsv(&mut self, handle: u64, flags: u32, depth: f32, stencil: u8, rects: &[Rect]);
    fn clear_uav(&mut self, float: bool, handle: u64, words: Option<[u32; 3]>, resource: u64, values: [u32; 4], rects: &[Rect]);
    fn copy_buffer_region(&mut self, dst: u64, dst_offset: u64, src: u64, src_offset: u64, len: u64);
    fn copy_resource(&mut self, dst: u64, src: u64);
    fn copy_texture_region(&mut self, args: &[u8]) -> bool;
    fn resolve(&mut self, dst: u64, dst_sub: u32, src: u64, src_sub: u32, format: u32);
    fn resolve_queries(&mut self, heap: u64, kind: u32, first: u32, count: u32, buffer: u64, offset: u64);
    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, flags: u32);
    fn write32(&mut self, address: u64, value: u32, a: u32, b: u32);
    fn write64(&mut self, address: u64, value: u64, a: u32, flags: u32);
    fn wait_value(&mut self, address: u64, op: u32, value: u64, bits: u8);
    fn query_mark(&mut self, heap: u64, a: u32, b: u32);
    fn allocate_upload(&mut self, size: u64, alignment: u64, address: u64);
}

#[inline]
fn with_rects_wire(rb: &[u8], allow_oversized: bool, f: impl FnOnce(&[Rect])) -> bool {
    let rn = rb.len() / Rect::SIZE;
    if rn > 16 {
        if !allow_oversized {
            return false;
        }
        let vec: Vec<Rect> = rb.as_chunks::<{ Rect::SIZE }>().0.iter().map(|c| Rect::parse_one(c)).collect();
        f(&vec);
    } else {
        let mut buf = [Rect { left: 0, top: 0, right: 0, bottom: 0 }; 16];
        for (dst, chunk) in buf[..rn].iter_mut().zip(rb.as_chunks::<{ Rect::SIZE }>().0.iter()) {
            *dst = Rect::parse_one(chunk);
        }
        f(&buf[..rn]);
    }
    true
}

/// A `ClearUavUint` / `ClearUavFloat` call's wire arguments (`boxon-gpu-vk` `list.rs::clear_uav`):
/// the descriptor handle, the slot's words, the resource object, the four values and the
/// rectangles' bytes.
pub(super) struct WireClearUav<'a> {
    pub(super) handle: u64,
    pub(super) words: Option<[u32; 3]>,
    pub(super) resource: u64,
    pub(super) values: [u32; 4],
    pub(super) rects: &'a [u8],
}

/// Parses a UAV clear's wire arguments; `None` when the value block is shorter than four words.
/// Shared by [`dispatch_wire_entry`] and Stage 1 (`execpar.rs`).
pub(super) fn parse_clear_uav_wire(args: &[u8]) -> Option<WireClearUav<'_>> {
    let mut a = frame::rd::Rd::new(args);
    let handle = a.u64();
    let wb = a.bytes().unwrap_or(&[]);
    let resource = a.u64();
    let vb = a.bytes().unwrap_or(&[]);
    if vb.len() < 16 {
        return None;
    }
    let words = (wb.len() >= 12).then(|| [frame::rd::u32_at(wb, 0), frame::rd::u32_at(wb, 4), frame::rd::u32_at(wb, 8)]);
    let values = [frame::rd::u32_at(vb, 0), frame::rd::u32_at(vb, 4), frame::rd::u32_at(vb, 8), frame::rd::u32_at(vb, 12)];
    let _n = a.u32();
    Some(WireClearUav { handle, words, resource, values, rects: a.bytes().unwrap_or(&[]) })
}

/// Decodes and dispatches one D3D12.X list entry from wire `args` onto `v` without heap
/// allocations for stack-bounded slices. Returns `false` if the entry or slice size requires
/// slow/fallback handling.
// INVARIANT (#186): Single zero-allocation `Rd` wire decoder shared by serial replay
// (`run_fast_call`) and parallel Stage 2 workers (`execworker::record_one_list`).
#[inline]
pub(super) fn dispatch_wire_entry<V: FastCmdVisitor>(v: &mut V, e: Entry, args: &[u8]) -> bool {
    let mut a = frame::rd::Rd::new(args);
    match e {
        Entry::ListClose => v.list_close(),
        Entry::ListReset => v.list_reset(a.u64(), a.u64()),
        Entry::Draw => v.draw(a.u32(), a.u32(), a.u32(), a.u32()),
        Entry::DrawIndexed => v.draw_indexed(a.u32(), a.u32(), a.u32(), a.i32(), a.u32()),
        Entry::Dispatch => v.dispatch(a.u32(), a.u32(), a.u32()),
        Entry::DispatchX => match parse_dispatch_x_wire(args) {
            Some((x, y, z, flags)) => v.dispatch_x(x, y, z, flags),
            None => v.dispatch_x_short(args.len()),
        },
        Entry::DispatchMesh => v.dispatch_mesh(a.u32(), a.u32(), a.u32()),
        Entry::DispatchMeshX => v.dispatch_mesh_x(a.u32(), a.u64(), a.u64(), a.u64()),
        Entry::SetShadingRate => v.set_shading_rate(a.u32(), a.u32(), a.u32()),
        Entry::SetShadingRateImage => v.set_shading_rate_image(a.u64()),
        Entry::SetQuadSampleMask => v.set_quad_sample_mask(a.u64()),
        Entry::ExecuteIndirect => {
            v.execute_indirect(a.u64(), a.u32(), a.u64(), a.u64(), a.u64(), a.u64());
        }
        Entry::SetPipeline => v.set_pipeline(a.u64()),
        Entry::GraphicsTable => v.set_root_table(Stage::Graphics, a.u32(), a.u64()),
        Entry::ComputeTable => v.set_root_table(Stage::Compute, a.u32(), a.u64()),
        Entry::GraphicsConstant => {
            let (slot, value, offset) = (a.u32(), a.u32(), a.u32());
            v.set_root_constants(Stage::Graphics, slot, offset, &[value]);
        }
        Entry::ComputeConstant => {
            let (slot, value, offset) = (a.u32(), a.u32(), a.u32());
            v.set_root_constants(Stage::Compute, slot, offset, &[value]);
        }
        Entry::GraphicsConstants | Entry::ComputeConstants => {
            let stage = if e == Entry::ComputeConstants { Stage::Compute } else { Stage::Graphics };
            let (slot, count) = (a.u32(), a.u32());
            let values = a.bytes().unwrap_or(&[]);
            let offset = a.u32();
            let n = (count as usize).min(values.len() / 4);
            if n > V::ROOT_CONST_CAP {
                return false;
            }
            let mut buf = [0u32; 128];
            for (dst, chunk) in buf[..n].iter_mut().zip(values.as_chunks::<4>().0.iter()) {
                *dst = u32::from_le_bytes(*chunk);
            }
            v.set_root_constants(stage, slot, offset, &buf[..n]);
        }
        Entry::GraphicsView => v.set_root_view(Stage::Graphics, a.u32(), a.u64()),
        Entry::ComputeView => v.set_root_view(Stage::Compute, a.u32(), a.u64()),
        Entry::Topology => v.set_topology(a.u32()),
        Entry::StencilRef => v.set_stencil_ref(a.u32()),
        Entry::DepthBounds => v.set_depth_bounds(a.f32(), a.f32()),
        Entry::BlendFactor => {
            let f = a.bytes().filter(|b| b.len() >= 16).map(|b| {
                [
                    frame::rd::f32_at(b, 0),
                    frame::rd::f32_at(b, 4),
                    frame::rd::f32_at(b, 8),
                    frame::rd::f32_at(b, 12),
                ]
            });
            v.set_blend_factor(f);
        }
        Entry::IndexBuffer => v.set_index_buffer(a.bytes().and_then(IndexView::parse)),
        Entry::VertexBuffers => {
            let (start, _count) = (a.u32(), a.u32());
            let b = a.bytes().unwrap_or(&[]);
            let n = b.len() / VertexView::SIZE;
            if n > 16 {
                if !V::ALLOW_OVERSIZED_SLICES {
                    return false;
                }
                let vec: Vec<VertexView> = b.as_chunks::<{ VertexView::SIZE }>().0.iter().map(|c| VertexView::parse_one(c)).collect();
                v.set_vertex_buffers(start, &vec);
            } else {
                let mut buf = [VertexView { address: 0, size: 0, stride: 0 }; 16];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.as_chunks::<{ VertexView::SIZE }>().0.iter()) {
                    *dst = VertexView::parse_one(chunk);
                }
                v.set_vertex_buffers(start, &buf[..n]);
            }
        }
        Entry::Viewports => {
            let _n = a.u32();
            let b = a.bytes().unwrap_or(&[]);
            let n = b.len() / Viewport::SIZE;
            if n > 16 {
                if !V::ALLOW_OVERSIZED_SLICES {
                    return false;
                }
                let vec: Vec<Viewport> = b.as_chunks::<{ Viewport::SIZE }>().0.iter().map(|c| Viewport::parse_one(c)).collect();
                v.set_viewports(&vec);
            } else {
                let mut buf = [Viewport { x: 0.0, y: 0.0, w: 0.0, h: 0.0, min_depth: 0.0, max_depth: 0.0 }; 16];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.as_chunks::<{ Viewport::SIZE }>().0.iter()) {
                    *dst = Viewport::parse_one(chunk);
                }
                v.set_viewports(&buf[..n]);
            }
        }
        Entry::Scissors => {
            let _n = a.u32();
            let rb = a.bytes().unwrap_or(&[]);
            return with_rects_wire(rb, V::ALLOW_OVERSIZED_SLICES, |rects| v.set_scissors(rects));
        }
        Entry::Heaps => {
            let _n = a.u32();
            let b = a.bytes().unwrap_or(&[]);
            let n = b.len() / 8;
            if n > 4 {
                if !V::ALLOW_OVERSIZED_SLICES {
                    return false;
                }
                let vec: Vec<u64> = b.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
                v.set_heaps(&vec);
            } else {
                let mut buf = [0u64; 4];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.as_chunks::<8>().0.iter()) {
                    *dst = u64::from_le_bytes(*chunk);
                }
                v.set_heaps(&buf[..n]);
            }
        }
        Entry::Targets => {
            let wt = parse_targets_wire(args);
            if !V::ALLOW_OVERSIZED_SLICES && (wt.n > 8 || wt.hn > 8) {
                return false;
            }
            v.set_targets(wt);
        }
        Entry::Barrier => {
            let _n = a.u32();
            let b = a.bytes().unwrap_or(&[]);
            let n = b.len() / ResBarrier::SIZE;
            if n > 16 {
                if !V::ALLOW_OVERSIZED_SLICES {
                    return false;
                }
                let vec: Vec<ResBarrier> = b.as_chunks::<{ ResBarrier::SIZE }>().0.iter().map(|c| ResBarrier::parse_one(c)).collect();
                v.barrier(&vec);
            } else {
                let mut buf = [ResBarrier::Other(0); 16];
                for (dst, chunk) in buf[..n].iter_mut().zip(b.as_chunks::<{ ResBarrier::SIZE }>().0.iter()) {
                    *dst = ResBarrier::parse_one(chunk);
                }
                v.barrier(&buf[..n]);
            }
        }
        Entry::BarrierGroups => return v.barrier_groups_ptr(a.u32()),
        Entry::BarrierGroupsFull => v.barrier_groups_full(args),
        Entry::ListResetX | Entry::CopyResourceX | Entry::CopyTextureRegionX => {}
        Entry::Sync => v.sync(a.u32(), a.u32(), a.u64(), a.u64()),
        Entry::ClearRtv => {
            let handle = a.u64();
            let cb = a.bytes().unwrap_or(&[]);
            if cb.len() < 16 {
                return false;
            }
            let color = [
                frame::rd::f32_at(cb, 0),
                frame::rd::f32_at(cb, 4),
                frame::rd::f32_at(cb, 8),
                frame::rd::f32_at(cb, 12),
            ];
            let _n = a.u32();
            let rb = a.bytes().unwrap_or(&[]);
            return with_rects_wire(rb, V::ALLOW_OVERSIZED_SLICES, |rects| v.clear_rtv(handle, color, rects));
        }
        Entry::ClearDsv => {
            let (handle, flags, depth, stencil, _n) = (a.u64(), a.u32(), a.f32(), a.u8(), a.u32());
            let rb = a.bytes().unwrap_or(&[]);
            return with_rects_wire(rb, V::ALLOW_OVERSIZED_SLICES, |rects| {
                v.clear_dsv(handle, flags, depth, stencil, rects);
            });
        }
        Entry::ClearUavUint | Entry::ClearUavFloat => {
            let Some(w) = parse_clear_uav_wire(args) else { return false };
            let float = e == Entry::ClearUavFloat;
            return with_rects_wire(w.rects, V::ALLOW_OVERSIZED_SLICES, |rects| v.clear_uav(float, w.handle, w.words, w.resource, w.values, rects));
        }
        Entry::CopyBufferRegion => v.copy_buffer_region(a.u64(), a.u64(), a.u64(), a.u64(), a.u64()),
        Entry::CopyResource => v.copy_resource(a.u64(), a.u64()),
        Entry::CopyTextureRegion => return v.copy_texture_region(args),
        Entry::Resolve => v.resolve(a.u64(), a.u32(), a.u64(), a.u32(), a.u32()),
        Entry::ResolveQueries => v.resolve_queries(a.u64(), a.u32(), a.u32(), a.u32(), a.u64(), a.u64()),
        Entry::CopyMemory => v.copy_memory(a.u64(), a.u64(), a.u64(), a.u32()),
        Entry::Write32 => v.write32(a.u64(), a.u32(), a.u32(), a.u32()),
        Entry::Write64 => v.write64(a.u64(), a.u64(), a.u32(), a.u32()),
        Entry::WaitValue => v.wait_value(a.u64(), a.u32(), a.u64(), 32),
        Entry::WaitValue64 => v.wait_value(a.u64(), a.u32(), a.u64(), 64),
        Entry::QueryMark => v.query_mark(a.u64(), a.u32(), a.u32()),
        Entry::AllocateUpload => v.allocate_upload(a.u64(), a.u64(), a.u64()),
        _ => return false,
    }
    true
}

struct CmdSinkAdapter<'a, S: CmdSink> {
    sink: &'a mut S,
    list: u64,
    seq: u64,
    targets: &'a [(u64, [u8; TargetRecord::SIZE])],
}

impl<S: CmdSink> FastCmdVisitor for CmdSinkAdapter<'_, S> {
    const ROOT_CONST_CAP: usize = 64;
    const ALLOW_OVERSIZED_SLICES: bool = false;

    #[inline]
    fn list_reset(&mut self, allocator: u64, pipeline: u64) {
        if pipeline != 0 {
            self.sink.obj(pipeline, self.seq);
        }
        self.sink.be_mut().begin_list(self.list, allocator, pipeline);
    }
    #[inline]
    fn list_close(&mut self) {
        self.sink.be_mut().end_list(self.list);
    }
    #[inline]
    fn draw(&mut self, vc: u32, ic: u32, sv: u32, si: u32) {
        self.sink.be_mut().draw(vc, ic, sv, si);
    }
    #[inline]
    fn draw_indexed(&mut self, ic: u32, inc: u32, si: u32, bv: i32, st: u32) {
        self.sink.be_mut().draw_indexed(ic, inc, si, bv, st);
    }
    #[inline]
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.sink.be_mut().dispatch(x, y, z);
    }
    #[inline]
    fn dispatch_x(&mut self, x: u32, y: u32, z: u32, flags: u32) {
        self.sink.dispatch_x(x, y, z, flags);
    }
    #[inline]
    fn dispatch_x_short(&mut self, len: usize) {
        self.sink.note_short_dispatch_x(len);
    }
    #[inline]
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.sink.be_mut().dispatch_mesh(x, y, z);
    }
    #[inline]
    fn dispatch_mesh_x(&mut self, groups: u32, a: u64, b: u64, c: u64) {
        self.sink.be_mut().dispatch_mesh_x(groups, a, b, c);
    }
    #[inline]
    fn set_shading_rate(&mut self, rate: u32, comb0: u32, comb1: u32) {
        self.sink.be_mut().set_shading_rate(rate, comb0, comb1);
    }
    #[inline]
    fn set_shading_rate_image(&mut self, resource: u64) {
        self.sink.be_mut().set_shading_rate_image(resource);
    }
    #[inline]
    fn set_quad_sample_mask(&mut self, mask: u64) {
        self.sink.be_mut().set_quad_sample_mask(mask);
    }
    #[inline]
    fn execute_indirect(&mut self, sig: u64, max: u32, args: u64, off: u64, cnt: u64, coff: u64) {
        self.sink.obj(sig, self.seq);
        self.sink.obj(args, self.seq);
        self.sink.obj(cnt, self.seq);
        self.sink.be_mut().execute_indirect(sig, max, args, off, cnt, coff);
    }
    #[inline]
    fn set_pipeline(&mut self, p: u64) {
        self.sink.obj(p, self.seq);
        self.sink.be_mut().set_pipeline(p);
    }
    #[inline]
    fn set_root_table(&mut self, stage: Stage, slot: u32, handle: u64) {
        self.sink.be_mut().set_root_table(stage, slot, handle);
    }
    #[inline]
    fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]) {
        self.sink.be_mut().set_root_constants(stage, slot, offset, values);
    }
    #[inline]
    fn set_root_view(&mut self, stage: Stage, slot: u32, address: u64) {
        self.sink.be_mut().set_root_view(stage, slot, address);
    }
    #[inline]
    fn set_topology(&mut self, topology: u32) {
        self.sink.be_mut().set_topology(topology);
    }
    #[inline]
    fn set_stencil_ref(&mut self, value: u32) {
        self.sink.be_mut().set_stencil_ref(value);
    }
    #[inline]
    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.sink.be_mut().set_depth_bounds(min, max);
    }
    #[inline]
    fn set_blend_factor(&mut self, factor: Option<[f32; 4]>) {
        self.sink.be_mut().set_blend_factor(factor);
    }
    #[inline]
    fn set_index_buffer(&mut self, view: Option<IndexView>) {
        self.sink.be_mut().set_index_buffer(view);
    }
    #[inline]
    fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        self.sink.be_mut().set_vertex_buffers(start, views);
    }
    #[inline]
    fn set_viewports(&mut self, viewports: &[Viewport]) {
        self.sink.be_mut().set_viewports(viewports);
    }
    #[inline]
    fn set_scissors(&mut self, scissors: &[Rect]) {
        self.sink.be_mut().set_scissors(scissors);
    }
    #[inline]
    fn set_heaps(&mut self, heaps: &[u64]) {
        for &h in heaps {
            self.sink.obj(h, self.seq);
        }
        self.sink.be_mut().set_heaps(heaps);
    }
    #[inline]
    fn set_targets(&mut self, wt: WireTargets<'_>) {
        resolve_targets_stack(self.sink, self.targets, self.seq, wt.n, wt.single, wt.depth, |i| {
            wt.handle_at(i)
        });
    }
    #[inline]
    fn barrier(&mut self, barriers: &[ResBarrier]) {
        for &b in barriers {
            record_res_barrier(self.sink, b, self.seq);
        }
        self.sink.be_mut().barrier(barriers);
    }
    #[inline]
    fn barrier_groups_ptr(&mut self, count: u32) -> bool {
        self.sink.fail_barrier_groups_without_groups(self.list, self.seq, count);
        true
    }
    fn barrier_groups_full(&mut self, args: &[u8]) {
        if !self.sink.marks_on() {
            // INVARIANT (#227, #186): When `marks_on` is false, scan raw wire groups zero-alloc via
            // `scan_ebarrier_groups_raw`; otherwise parse full `BarrierGroup`s for census.
            let seq = self.seq;
            let sink = &mut *self.sink;
            let (_, need) = crate::sync::scan_ebarrier_groups_raw(args, |id, is_present| {
                sink.obj(id, seq);
                if is_present {
                    sink.record_present_hint(id);
                }
            });
            sink.barrier_groups_transitions(args);
            sink.barrier_groups_classified(need);
            return;
        }
        let mut a = frame::rd::Rd::new(args);
        let count = a.u32();
        let groups = a.bytes().unwrap_or(&[]);
        let n = (groups.len() / 16).min(count as usize);
        let mut parsed = Vec::with_capacity(n);
        for i in 0..n {
            let kind = frame::rd::u32_at(groups, i * 16);
            let b = a.bytes().unwrap_or(&[]);
            let barriers = frame::d3d::GroupBarrier::parse(kind, b);
            for gb in &barriers {
                if let GroupBarrier::Texture { resource, .. } | GroupBarrier::Buffer { resource, .. } = *gb {
                    self.sink.obj(resource, self.seq);
                }
                if let GroupBarrier::Texture { resource, layout, .. } = *gb && layout[1] == 31 {
                    self.sink.record_present_hint(resource);
                }
            }
            parsed.push(frame::d3d::BarrierGroup { kind, barriers });
        }
        self.sink.be_mut().barrier_groups(&parsed);
    }
    #[inline]
    fn sync(&mut self, a: u32, b: u32, c: u64, d: u64) {
        self.sink.be_mut().sync(a, b, c, d);
    }
    #[inline]
    fn clear_rtv(&mut self, handle: u64, color: [f32; 4], rects: &[Rect]) {
        let t = self.sink.target(self.targets, handle, false, self.seq);
        self.sink.be_mut().clear_rtv(t, color, rects);
    }
    #[inline]
    fn clear_dsv(&mut self, handle: u64, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) {
        let t = self.sink.target(self.targets, handle, true, self.seq);
        self.sink.be_mut().clear_dsv(t, flags, depth, stencil, rects);
    }
    #[inline]
    fn clear_uav(&mut self, float: bool, handle: u64, words: Option<[u32; 3]>, resource: u64, values: [u32; 4], rects: &[Rect]) {
        let u = self.sink.uav(handle, words, resource, self.seq);
        self.sink.be_mut().clear_uav(&u, values, float, rects);
    }
    #[inline]
    fn copy_buffer_region(&mut self, dst: u64, dst_offset: u64, src: u64, src_offset: u64, len: u64) {
        self.sink.obj(dst, self.seq);
        self.sink.obj(src, self.seq);
        self.sink.be_mut().copy_buffer_region(dst, dst_offset, src, src_offset, len);
    }
    #[inline]
    fn copy_resource(&mut self, dst: u64, src: u64) {
        self.sink.obj(dst, self.seq);
        self.sink.obj(src, self.seq);
        self.sink.be_mut().copy_resource(dst, src);
    }
    #[inline]
    fn copy_texture_region(&mut self, args: &[u8]) -> bool {
        let (dst, x, y, z, src, src_box) = parse_copy_texture_region_wire(args);
        for l in [dst, src].into_iter().flatten() {
            self.sink.obj(l.resource, self.seq);
        }
        self.sink.be_mut().copy_texture_region(dst, x, y, z, src, src_box);
        true
    }
    #[inline]
    fn resolve(&mut self, dst: u64, dst_sub: u32, src: u64, src_sub: u32, format: u32) {
        self.sink.obj(dst, self.seq);
        self.sink.obj(src, self.seq);
        self.sink.be_mut().resolve(dst, dst_sub, src, src_sub, format);
    }
    #[inline]
    fn resolve_queries(&mut self, heap: u64, kind: u32, first: u32, count: u32, buffer: u64, offset: u64) {
        self.sink.obj(buffer, self.seq);
        self.sink.set_gpu_clock(gpu_clock());
        self.sink.be_mut().resolve_queries(heap, kind, first, count, buffer, offset);
    }
    #[inline]
    fn copy_memory(&mut self, dst: u64, src: u64, len: u64, flags: u32) {
        self.sink.be_mut().copy_memory(dst, src, len, flags);
    }
    #[inline]
    fn write32(&mut self, address: u64, value: u32, _a: u32, _b: u32) {
        self.sink.be_mut().write_value(address, u64::from(value), 32);
    }
    #[inline]
    fn write64(&mut self, address: u64, value: u64, _a: u32, flags: u32) {
        write64(self.sink, address, value, flags);
    }
    #[inline]
    fn wait_value(&mut self, address: u64, op: u32, value: u64, bits: u8) {
        self.sink.be_mut().wait_value(address, op, value, bits);
    }
    #[inline]
    fn query_mark(&mut self, heap: u64, a: u32, b: u32) {
        self.sink.be_mut().query_mark(heap, a, b);
    }
    #[inline]
    fn allocate_upload(&mut self, size: u64, alignment: u64, address: u64) {
        self.sink.be_mut().allocate_upload(size, alignment, address);
    }
}

/// Decodes and replays one call without heap allocations when `entry` is a hot list call with
/// stack-bounded slices. Returns `false` to fall back to [`frame::decode::decode_call`].
#[inline]
pub(super) fn run_fast_call<S: CmdSink>(
    sink: &mut S,
    list: u64,
    seq: u64,
    entry: u16,
    args: &[u8],
    targets: &[(u64, [u8; TargetRecord::SIZE])],
) -> bool {
    let Some(e) = Entry::from_u16(entry) else {
        return false;
    };
    let mut adapter = CmdSinkAdapter { sink, list, seq, targets };
    dispatch_wire_entry(&mut adapter, e, args)
}

/// Replays a decoded [`Call`] onto `sink` when trace mode is enabled, when [`run_fast_call`]
/// returned `false` (oversized slice or unhandled entry), or in differential parity tests.
pub(super) fn replay_decoded_call<S: CmdSink>(
    sink: &mut S,
    list: u64,
    seq: u64,
    targets: &[(u64, [u8; TargetRecord::SIZE])],
    call: Call<'_>,
) {
    use Stage::*;
    match call {
        Call::ListReset { allocator, pipeline } => {
            if pipeline != 0 {
                sink.obj(pipeline, seq);
            }
            sink.be_mut().begin_list(list, allocator, pipeline);
        }
        Call::ListClose => sink.be_mut().end_list(list),
        // Companions of the plain record next to them, which carries what a replay runs (frame
        // decode.rs `Call::DispatchX`); their extra words are not decoded yet.
        Call::ListResetX(_) | Call::CopyResourceX(_) | Call::CopyTextureRegionX(_) => {}
        Call::DispatchX(raw) => {
            let w = |i: usize| raw.get(4 * i..4 * i + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
            if raw.len() >= 16 {
                sink.dispatch_x(w(0), w(1), w(2), w(3));
            } else {
                sink.note_short_dispatch_x(raw.len());
            }
        }
        Call::Draw { vertex_count, instance_count, start_vertex, start_instance } => {
            sink.be_mut().draw(vertex_count, instance_count, start_vertex, start_instance);
        }
        Call::DrawIndexed { index_count, instance_count, start_index, base_vertex, start_instance } => {
            sink.be_mut().draw_indexed(index_count, instance_count, start_index, base_vertex, start_instance);
        }
        Call::Dispatch { x, y, z } => sink.be_mut().dispatch(x, y, z),
        Call::DispatchMesh { x, y, z } => sink.be_mut().dispatch_mesh(x, y, z),
        Call::DispatchMeshX { groups, a, b, c } => sink.be_mut().dispatch_mesh_x(groups, a, b, c),
        Call::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => {
            sink.obj(dst, seq);
            sink.obj(src, seq);
            sink.be_mut().copy_buffer_region(dst, dst_offset, src, src_offset, len);
        }
        Call::CopyTextureRegion { dst, x, y, z, src, src_box } => {
            for l in [dst, src].into_iter().flatten() {
                sink.obj(l.resource, seq);
            }
            sink.be_mut().copy_texture_region(dst, x, y, z, src, src_box);
        }
        Call::CopyResource { dst, src } => {
            sink.obj(dst, seq);
            sink.obj(src, seq);
            sink.be_mut().copy_resource(dst, src);
        }
        Call::Resolve { dst, dst_sub, src, src_sub, format } => {
            sink.obj(dst, seq);
            sink.obj(src, seq);
            sink.be_mut().resolve(dst, dst_sub, src, src_sub, format);
        }
        Call::Topology(t) => sink.be_mut().set_topology(t),
        Call::Viewports(v) => sink.be_mut().set_viewports(&v),
        Call::Scissors(r) => sink.be_mut().set_scissors(&r),
        Call::BlendFactor(f) => sink.be_mut().set_blend_factor(f),
        Call::StencilRef(r) => sink.be_mut().set_stencil_ref(r),
        Call::SetQuadSampleMask(m) => sink.be_mut().set_quad_sample_mask(m),
        Call::SetPipeline(p) => {
            sink.obj(p, seq);
            sink.be_mut().set_pipeline(p);
        }
        Call::Barrier(b) => {
            for &x in &b {
                record_res_barrier(sink, x, seq);
            }
            sink.be_mut().barrier(&b);
        }
        Call::BarrierGroupsFull { groups } => {
            for g in &groups {
                for b in &g.barriers {
                    if let GroupBarrier::Texture { resource, .. } | GroupBarrier::Buffer { resource, .. } = *b {
                        sink.obj(resource, seq);
                    }
                    if let GroupBarrier::Texture { resource, layout, .. } = *b
                        && layout[1] == 31 {
                            sink.record_present_hint(resource);
                        }
                }
            }
            sink.be_mut().barrier_groups(&groups);
        }
        // boxon-gpu-vk record.rs records every BarrierGroups call as BarrierGroupsFull; a pointer-only
        // record reaching the live path means its barriers are lost (rule 32).
        Call::BarrierGroups { count } => sink.fail_barrier_groups_without_groups(list, seq, count),
        Call::Heaps(h) => {
            for &x in &h {
                sink.obj(x, seq);
            }
            sink.be_mut().set_heaps(&h);
        }
        Call::ComputeTable { slot, handle } => sink.be_mut().set_root_table(Compute, slot, handle),
        Call::GraphicsTable { slot, handle } => sink.be_mut().set_root_table(Graphics, slot, handle),
        Call::ComputeConstant { slot, value, offset } => {
            sink.be_mut().set_root_constants(Compute, slot, offset, &[value]);
        }
        Call::GraphicsConstant { slot, value, offset } => {
            sink.be_mut().set_root_constants(Graphics, slot, offset, &[value]);
        }
        ref call @ (Call::ComputeConstants { slot, count, values, offset }
        | Call::GraphicsConstants { slot, count, values, offset }) => {
            let stage = if matches!(call, Call::ComputeConstants { .. }) { Compute } else { Graphics };
            let n = (count as usize).min(values.len() / 4);
            if n <= 64 {
                root_constants_stack(sink, stage, slot, offset, values, n);
            } else {
                sink.be_mut().set_root_constants(stage, slot, offset, &u32s_n(values, count));
            }
        }
        Call::ComputeView { slot, address } => sink.be_mut().set_root_view(Compute, slot, address),
        Call::GraphicsView { slot, address } => sink.be_mut().set_root_view(Graphics, slot, address),
        Call::IndexBuffer(v) => sink.be_mut().set_index_buffer(v),
        Call::VertexBuffers { start, views, .. } => sink.be_mut().set_vertex_buffers(start, &views),
        Call::Targets { count, handles, single, depth } => {
            let n = if single && handles.is_empty() {
                0
            } else if single {
                count as usize
            } else {
                (count as usize).min(handles.len())
            };
            if n <= 8 {
                resolve_targets_stack(sink, targets, seq, n, single, depth, |i| handles[i]);
            } else {
                let hs: Vec<u64> = if single && !handles.is_empty() {
                    (0..u64::from(count)).map(|i| handles[0] + i * 128).collect()
                } else {
                    handles.iter().copied().take(count as usize).collect()
                };
                let rts: Vec<TargetRef> = hs.iter().map(|&h| sink.target(targets, h, false, seq)).collect();
                let d = depth.map(|h| sink.target(targets, h, true, seq));
                sink.be_mut().set_targets(&rts, d);
            }
        }
        Call::ClearRtv { handle, color, rects } => {
            let t = sink.target(targets, handle, false, seq);
            sink.be_mut().clear_rtv(t, color, &rects);
        }
        Call::ClearDsv { handle, flags, depth, stencil, rects } => {
            let t = sink.target(targets, handle, true, seq);
            sink.be_mut().clear_dsv(t, flags, depth, stencil, &rects);
        }
        Call::ClearUav { float, handle, words, resource, values, rects } => {
            let u = sink.uav(handle, words, resource, seq);
            sink.be_mut().clear_uav(&u, values, float, &rects);
        }
        Call::ExecuteIndirect { signature, max, args, offset, count, count_offset } => {
            sink.obj(signature, seq);
            sink.obj(args, seq);
            sink.obj(count, seq);
            sink.be_mut().execute_indirect(signature, max, args, offset, count, count_offset);
        }
        Call::CopyMemory { dst, src, len, flags } => sink.be_mut().copy_memory(dst, src, len, flags),
        Call::DepthBounds { min, max } => sink.be_mut().set_depth_bounds(min, max),
        Call::Write32 { address, value, .. } => sink.be_mut().write_value(address, u64::from(value), 32),
        Call::Write64 { address, value, b: flags, .. } => write64(sink, address, value, flags),
        Call::WaitValue { address, op, value } => sink.be_mut().wait_value(address, op, value, 32),
        Call::WaitValue64 { address, op, value } => sink.be_mut().wait_value(address, op, value, 64),
        Call::QueryMark { heap, a, b } => sink.be_mut().query_mark(heap, a, b),
        Call::ResolveQueries { heap, kind, first, count, buffer, offset } => {
            sink.obj(buffer, seq);
            sink.set_gpu_clock(gpu_clock());
            sink.be_mut().resolve_queries(heap, kind, first, count, buffer, offset);
        }
        Call::Sync { a, b, c, d } => sink.be_mut().sync(a, b, c, d),
        Call::AllocateUpload { size, alignment, address } => sink.be_mut().allocate_upload(size, alignment, address),
        other => sink.fail_unhandled_call(list, seq, &other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum Op {
        Obj(u64, u64),
        PresentHint(u64),
        RootConstants(Stage, u32, u32, Vec<u32>),
        VertexBuffers(u32, Vec<VertexView>),
        Viewports(Vec<Viewport>),
        Scissors(Vec<Rect>),
        Barrier(Vec<ResBarrier>),
        BarrierGroupsCalled,
        Heaps(Vec<u64>),
        Targets(Vec<TargetRef>, Option<TargetRef>),
        DispatchX(u32, u32, u32, u32),
        ShortDispatchX(usize),
        ClearRtv(TargetRef, [f32; 4], Vec<Rect>),
        ClearDsv(TargetRef, u32, f32, u8, Vec<Rect>),
        ClearUav(UavRef, [u32; 4], bool, Vec<Rect>),
        CopyTextureRegion(Option<TexLoc>, u32, u32, u32, Option<TexLoc>, Option<Box3>),
        Resolve(u64, u32, u64, u32, u32),
        ResolveQueries(u64, u32, u32, u32, u64, u64),
        WriteValue(u64, u64, u8),
        PushStamp(u64, u8),
        SetGpuClock,
        DepthBounds(f32, f32),
        BlendFactor(Option<[f32; 4]>),
    }

    #[derive(Default)]
    struct MockBe {
        ops: Vec<Op>,
    }

    impl Backend for MockBe {
        fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]) {
            self.ops.push(Op::RootConstants(stage, slot, offset, values.to_vec()));
        }
        fn set_vertex_buffers(&mut self, first: u32, views: &[VertexView]) {
            self.ops.push(Op::VertexBuffers(first, views.to_vec()));
        }
        fn set_viewports(&mut self, v: &[Viewport]) {
            self.ops.push(Op::Viewports(v.to_vec()));
        }
        fn set_scissors(&mut self, r: &[Rect]) {
            self.ops.push(Op::Scissors(r.to_vec()));
        }
        fn barrier(&mut self, b: &[ResBarrier]) {
            self.ops.push(Op::Barrier(b.to_vec()));
        }
        fn barrier_groups(&mut self, _g: &[BarrierGroup]) {
            self.ops.push(Op::BarrierGroupsCalled);
        }
        fn set_heaps(&mut self, heaps: &[Id]) {
            self.ops.push(Op::Heaps(heaps.to_vec()));
        }
        fn set_targets(&mut self, targets: &[TargetRef], depth: Option<TargetRef>) {
            self.ops.push(Op::Targets(targets.to_vec(), depth));
        }
        fn set_depth_bounds(&mut self, min: f32, max: f32) {
            self.ops.push(Op::DepthBounds(min, max));
        }
        fn set_blend_factor(&mut self, f: Option<[f32; 4]>) {
            self.ops.push(Op::BlendFactor(f));
        }
        fn clear_rtv(&mut self, target: TargetRef, color: [f32; 4], rects: &[Rect]) {
            self.ops.push(Op::ClearRtv(target, color, rects.to_vec()));
        }
        fn clear_dsv(&mut self, target: TargetRef, flags: u32, depth: f32, stencil: u8, rects: &[Rect]) {
            self.ops.push(Op::ClearDsv(target, flags, depth, stencil, rects.to_vec()));
        }
        fn clear_uav(&mut self, uav: &UavRef, values: [u32; 4], float: bool, rects: &[Rect]) {
            self.ops.push(Op::ClearUav(uav.clone(), values, float, rects.to_vec()));
        }
        fn copy_texture_region(
            &mut self,
            dst: Option<TexLoc>,
            x: u32,
            y: u32,
            z: u32,
            src: Option<TexLoc>,
            b: Option<Box3>,
        ) {
            self.ops.push(Op::CopyTextureRegion(dst, x, y, z, src, b));
        }
        fn resolve(&mut self, dst: Id, dst_sub: u32, src: Id, src_sub: u32, format: u32) {
            self.ops.push(Op::Resolve(dst, dst_sub, src, src_sub, format));
        }
        fn resolve_queries(&mut self, heap: Id, kind: u32, first: u32, count: u32, buffer: Id, offset: u64) {
            self.ops.push(Op::ResolveQueries(heap, kind, first, count, buffer, offset));
        }
        fn write_value(&mut self, address: u64, value: u64, bits: u8) {
            self.ops.push(Op::WriteValue(address, value, bits));
        }
    }

    #[derive(Default)]
    struct MockSink {
        be: MockBe,
        present_hint: Option<u64>,
        present_planes: Vec<u64>,
    }

    impl CmdSink for MockSink {
        type Be = MockBe;

        fn be_mut(&mut self) -> &mut Self::Be {
            &mut self.be
        }
        fn obj(&mut self, id: u64, seq: u64) {
            self.be.ops.push(Op::Obj(id, seq));
        }
        fn target(
            &mut self,
            records: &[(u64, [u8; TargetRecord::SIZE])],
            handle: u64,
            depth: bool,
            seq: u64,
        ) -> TargetRef {
            let parsed = records.iter().find(|(h, _)| *h == handle).and_then(|(_, rec)| TargetRecord::parse(rec));
            match parsed {
                Some(r) => {
                    self.obj(r.resource, seq);
                    TargetRef { handle, resource: r.resource, desc: r.described.then_some(r.desc), depth }
                }
                None => TargetRef { handle, resource: 0, desc: None, depth },
            }
        }
        fn uav(&mut self, handle: u64, words: Option<[u32; 3]>, resource: u64, seq: u64) -> UavRef {
            self.obj(resource, seq);
            UavRef { handle, words: words.unwrap_or([0; 3]), resource, resolved: Resolved::Stale }
        }
        fn record_present_hint(&mut self, resource: u64) {
            self.present_hint = Some(resource);
            if !self.present_planes.contains(&resource) {
                self.present_planes.push(resource);
            }
            self.be.ops.push(Op::PresentHint(resource));
        }
        fn push_stamp(&mut self, address: u64, kind: u8) {
            self.be.ops.push(Op::PushStamp(address, kind));
        }
        fn set_gpu_clock(&mut self, _clock: u64) {
            self.be.ops.push(Op::SetGpuClock);
        }
        fn dispatch_x(&mut self, a: u32, b: u32, c: u32, d: u32) {
            self.be.ops.push(Op::DispatchX(a, b, c, d));
        }
        fn note_short_dispatch_x(&mut self, len: usize) {
            self.be.ops.push(Op::ShortDispatchX(len));
        }
        fn fail_barrier_groups_without_groups(&mut self, _list: u64, _seq: u64, _count: u32) {}
        fn fail_unhandled_call(&mut self, _list: u64, _seq: u64, call: &Call<'_>) {
            panic!("unexpected unhandled call in test: {call:?}");
        }
    }

    fn push_bytes(out: &mut Vec<u8>, bytes: Option<&[u8]>) {
        match bytes {
            Some(b) => {
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
            None => out.extend_from_slice(&u32::MAX.to_le_bytes()),
        }
    }

    fn target_rec(tag: u32, resource: u64) -> [u8; TargetRecord::SIZE] {
        let mut b = [0u8; TargetRecord::SIZE];
        b[0..4].copy_from_slice(&tag.to_le_bytes());
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        b[8..16].copy_from_slice(&resource.to_le_bytes());
        b
    }

    fn assert_fast_matches_decode(
        entry: Entry,
        args: &[u8],
        targets: &[(u64, [u8; TargetRecord::SIZE])],
        expect_fast: bool,
    ) -> MockSink {
        let list = 0x1000;
        let seq = 42;
        let mut fast = MockSink::default();
        let handled = run_fast_call(&mut fast, list, seq, entry as u16, args, targets);
        assert_eq!(handled, expect_fast, "fast-path eligibility mismatch for {entry:?}");

        let rec = decode::decode_call(entry as u16, list, args).expect("decode_call");
        let mut decoded = MockSink::default();
        replay_decoded_call(&mut decoded, list, seq, targets, rec.call);

        if expect_fast {
            assert_eq!(fast.be.ops, decoded.be.ops, "ops mismatch for {entry:?}");
            assert_eq!(fast.present_hint, decoded.present_hint, "present_hint mismatch for {entry:?}");
            assert_eq!(fast.present_planes, decoded.present_planes, "present_planes mismatch for {entry:?}");
        } else {
            assert!(fast.be.ops.is_empty(), "oversized/fallback {entry:?} must not emit ops before falling back");
        }
        decoded
    }

    #[test]
    fn root_constants_parity_and_stack_cap_fallback() {
        for (entry, stage) in [
            (Entry::GraphicsConstants, Stage::Graphics),
            (Entry::ComputeConstants, Stage::Compute),
        ] {
            for (count, expect_fast) in [(4u32, true), (64u32, true), (65u32, false)] {
                let mut payload = Vec::new();
                for i in 0..count {
                    payload.extend_from_slice(&(0x100 + i).to_le_bytes());
                }
                let mut args = Vec::new();
                args.extend_from_slice(&3u32.to_le_bytes()); // slot
                args.extend_from_slice(&count.to_le_bytes());
                push_bytes(&mut args, Some(&payload));
                args.extend_from_slice(&7u32.to_le_bytes()); // offset

                let sink = assert_fast_matches_decode(entry, &args, &[], expect_fast);
                let expected_vals: Vec<u32> = (0..count).map(|i| 0x100 + i).collect();
                assert_eq!(sink.be.ops, vec![Op::RootConstants(stage, 3, 7, expected_vals)]);
            }
        }
    }

    #[test]
    fn vertex_buffers_parity_and_stack_cap_fallback() {
        for (n, expect_fast) in [(2usize, true), (16, true), (17, false)] {
            let mut vb = Vec::new();
            for i in 0..n {
                vb.extend_from_slice(&(0x2000u64 + i as u64 * 64).to_le_bytes());
                vb.extend_from_slice(&256u32.to_le_bytes());
                vb.extend_from_slice(&32u32.to_le_bytes());
            }
            let mut args = Vec::new();
            args.extend_from_slice(&1u32.to_le_bytes()); // start
            args.extend_from_slice(&(n as u32).to_le_bytes());
            push_bytes(&mut args, Some(&vb));

            let sink = assert_fast_matches_decode(Entry::VertexBuffers, &args, &[], expect_fast);
            assert!(matches!(&sink.be.ops[0], Op::VertexBuffers(1, v) if v.len() == n));
        }
    }

    #[test]
    fn viewports_and_scissors_parity_and_stack_cap_fallback() {
        for (n, expect_fast) in [(2usize, true), (16, true), (17, false)] {
            let mut vp = Vec::new();
            for i in 0..n {
                for f in [i as f32, 1.0, 1280.0, 720.0, 0.0, 1.0] {
                    vp.extend_from_slice(&f.to_le_bytes());
                }
            }
            let mut vp_args = Vec::new();
            vp_args.extend_from_slice(&(n as u32).to_le_bytes());
            push_bytes(&mut vp_args, Some(&vp));
            let sink = assert_fast_matches_decode(Entry::Viewports, &vp_args, &[], expect_fast);
            assert!(matches!(&sink.be.ops[0], Op::Viewports(v) if v.len() == n));

            let mut sc = Vec::new();
            for i in 0..n {
                for v in [i as i32, 0, 1280, 720] {
                    sc.extend_from_slice(&v.to_le_bytes());
                }
            }
            let mut sc_args = Vec::new();
            sc_args.extend_from_slice(&(n as u32).to_le_bytes());
            push_bytes(&mut sc_args, Some(&sc));
            let sink = assert_fast_matches_decode(Entry::Scissors, &sc_args, &[], expect_fast);
            assert!(matches!(&sink.be.ops[0], Op::Scissors(r) if r.len() == n));
        }
    }

    #[test]
    fn barrier_parity_and_stack_cap_fallback() {
        for (n, expect_fast) in [(3usize, true), (16, true), (17, false)] {
            let mut b = Vec::new();
            for i in 0..n {
                let mut rec = [0u8; ResBarrier::SIZE];
                match i % 3 {
                    0 => {
                        rec[0..4].copy_from_slice(&0u32.to_le_bytes()); // Transition
                        rec[8..16].copy_from_slice(&(0xA000u64 + i as u64).to_le_bytes());
                    }
                    1 => {
                        rec[0..4].copy_from_slice(&1u32.to_le_bytes()); // Aliasing
                        rec[8..16].copy_from_slice(&(0xB000u64 + i as u64).to_le_bytes());
                        rec[16..24].copy_from_slice(&(0xC000u64 + i as u64).to_le_bytes());
                    }
                    _ => {
                        rec[0..4].copy_from_slice(&2u32.to_le_bytes()); // Uav
                        rec[8..16].copy_from_slice(&(0xD000u64 + i as u64).to_le_bytes());
                    }
                }
                b.extend_from_slice(&rec);
            }
            let mut args = Vec::new();
            args.extend_from_slice(&(n as u32).to_le_bytes());
            push_bytes(&mut args, Some(&b));

            let sink = assert_fast_matches_decode(Entry::Barrier, &args, &[], expect_fast);
            assert!(matches!(sink.be.ops.last(), Some(Op::Barrier(v)) if v.len() == n));
        }
    }

    #[test]
    fn barrier_groups_full_present_hint_layout_31_parity() {
        let mut groups_meta = Vec::new();
        // Group 0: kind 1 (texture), Group 1: kind 2 (buffer)
        groups_meta.extend_from_slice(&1u32.to_le_bytes());
        groups_meta.extend_from_slice(&[0u8; 12]);
        groups_meta.extend_from_slice(&2u32.to_le_bytes());
        groups_meta.extend_from_slice(&[0u8; 12]);

        let mut tex_barriers = Vec::new();
        let mut tb0 = [0u8; 64];
        tb0[20..24].copy_from_slice(&31u32.to_le_bytes()); // layout[1] == 31 (PRESENT)
        tb0[24..32].copy_from_slice(&0x5555u64.to_le_bytes());
        let mut tb1 = [0u8; 64];
        tb1[20..24].copy_from_slice(&4u32.to_le_bytes());
        tb1[24..32].copy_from_slice(&0x6666u64.to_le_bytes());
        tex_barriers.extend_from_slice(&tb0);
        tex_barriers.extend_from_slice(&tb1);

        let mut buf_barrier = [0u8; 40];
        buf_barrier[16..24].copy_from_slice(&0x7777u64.to_le_bytes());

        let mut args = Vec::new();
        args.extend_from_slice(&2u32.to_le_bytes()); // count
        push_bytes(&mut args, Some(&groups_meta));
        push_bytes(&mut args, Some(&tex_barriers));
        push_bytes(&mut args, Some(&buf_barrier));

        let sink = assert_fast_matches_decode(Entry::BarrierGroupsFull, &args, &[], true);
        assert_eq!(sink.present_hint, Some(0x5555));
        assert_eq!(sink.present_planes, vec![0x5555]);
        assert!(sink.be.ops.contains(&Op::Obj(0x5555, 42)));
        assert!(sink.be.ops.contains(&Op::Obj(0x6666, 42)));
        assert!(sink.be.ops.contains(&Op::Obj(0x7777, 42)));
    }

    #[test]
    fn heaps_parity_and_stack_cap_fallback() {
        for (n, expect_fast) in [(2usize, true), (4, true), (5, false)] {
            let mut h = Vec::new();
            for i in 0..n {
                h.extend_from_slice(&(0x9000u64 + i as u64).to_le_bytes());
            }
            let mut args = Vec::new();
            args.extend_from_slice(&(n as u32).to_le_bytes());
            push_bytes(&mut args, Some(&h));

            let sink = assert_fast_matches_decode(Entry::Heaps, &args, &[], expect_fast);
            assert!(matches!(sink.be.ops.last(), Some(Op::Heaps(v)) if v.len() == n));
        }
    }

    #[test]
    fn targets_parity_single_empty_and_oversized_fallback() {
        let rtv_tag = frame::views::RTV_TAG;
        let dsv_tag = frame::views::DSV_TAG;
        let mut records = Vec::new();
        for i in 0..10u64 {
            records.push((0x1000 + i * 128, target_rec(rtv_tag, 0xA00 + i)));
        }
        records.push((0x8000, target_rec(dsv_tag, 0xD00)));

        let build_args = |count: u32, handles: &[u64], single: bool, depth: Option<u64>| {
            let mut hb = Vec::new();
            for &h in handles {
                hb.extend_from_slice(&h.to_le_bytes());
            }
            let mut args = Vec::new();
            args.extend_from_slice(&count.to_le_bytes());
            push_bytes(&mut args, Some(&hb));
            args.extend_from_slice(&(i32::from(single)).to_le_bytes());
            let db = depth.map(|d| d.to_le_bytes());
            push_bytes(&mut args, db.as_ref().map(|b| &b[..]));
            args
        };

        // 1. single && n == 0 (both empty handle slice with non-zero count, and count == 0)
        let args_single_empty = build_args(3, &[], true, Some(0x8000));
        let sink = assert_fast_matches_decode(Entry::Targets, &args_single_empty, &records, true);
        assert!(matches!(
            sink.be.ops.last(),
            Some(Op::Targets(rts, Some(d))) if rts.is_empty() && d.resource == 0xD00
        ));

        let args_single_zero_count = build_args(0, &[0x1000], true, None);
        let sink = assert_fast_matches_decode(Entry::Targets, &args_single_zero_count, &records, true);
        assert!(matches!(sink.be.ops.last(), Some(Op::Targets(rts, None)) if rts.is_empty()));

        // 2. single contiguous descriptor range within stack cap (n = 3)
        let args_single_3 = build_args(3, &[0x1000], true, Some(0x8000));
        let sink = assert_fast_matches_decode(Entry::Targets, &args_single_3, &records, true);
        assert!(matches!(
            sink.be.ops.last(),
            Some(Op::Targets(rts, Some(d))) if rts.len() == 3 && rts[2].resource == 0xA02 && d.resource == 0xD00
        ));

        // 3. discrete handles within stack cap (n = 8)
        let h8: Vec<u64> = (0..8).map(|i| 0x1000 + i * 128).collect();
        let args_8 = build_args(8, &h8, false, None);
        let sink = assert_fast_matches_decode(Entry::Targets, &args_8, &records, true);
        assert!(matches!(sink.be.ops.last(), Some(Op::Targets(rts, None)) if rts.len() == 8));

        // 4. oversized fallback (n = 9 > 8, and hn = 9 > 8 with count = 2)
        let args_single_9 = build_args(9, &[0x1000], true, None);
        let sink = assert_fast_matches_decode(Entry::Targets, &args_single_9, &records, false);
        assert!(matches!(sink.be.ops.last(), Some(Op::Targets(rts, None)) if rts.len() == 9));

        let h9: Vec<u64> = (0..9).map(|i| 0x1000 + i * 128).collect();
        let args_hn9 = build_args(2, &h9, false, None);
        let sink = assert_fast_matches_decode(Entry::Targets, &args_hn9, &records, false);
        assert!(matches!(sink.be.ops.last(), Some(Op::Targets(rts, None)) if rts.len() == 2));
    }

    #[test]
    fn extended_entries_dispatch_x_clears_copies_queries_writes_and_bounds_parity() {
        // 1. DispatchX: 16 raw bytes + short (< 16 bytes)
        let mut dx = Vec::new();
        for w in [64u32, 2, 1, 0x20] {
            dx.extend_from_slice(&w.to_le_bytes());
        }
        let s = assert_fast_matches_decode(Entry::DispatchX, &dx, &[], true);
        assert_eq!(s.be.ops, vec![Op::DispatchX(64, 2, 1, 0x20)]);
        let s_short = assert_fast_matches_decode(Entry::DispatchX, &[1, 2, 3, 4, 5, 6, 7, 8], &[], true);
        assert_eq!(s_short.be.ops, vec![Op::ShortDispatchX(8)]);

        // 2. ClearRtv: 0 rects, 2 rects, 17 rects (fallback)
        let rtv_rec = [(0x3000, target_rec(frame::views::RTV_TAG, 0xB00))];
        let mut color = Vec::new();
        for f in [0.1f32, 0.2, 0.3, 1.0] {
            color.extend_from_slice(&f.to_le_bytes());
        }
        for (n, expect_fast) in [(0usize, true), (2, true), (17, false)] {
            let mut rects = Vec::new();
            for i in 0..n {
                for v in [i as i32, 1, 64, 64] {
                    rects.extend_from_slice(&v.to_le_bytes());
                }
            }
            let mut args = Vec::new();
            args.extend_from_slice(&0x3000u64.to_le_bytes());
            push_bytes(&mut args, Some(&color));
            args.extend_from_slice(&(n as u32).to_le_bytes());
            push_bytes(&mut args, Some(&rects));
            let sink = assert_fast_matches_decode(Entry::ClearRtv, &args, &rtv_rec, expect_fast);
            assert!(matches!(sink.be.ops.last(), Some(Op::ClearRtv(_, _, r)) if r.len() == n));
        }

        // 3. ClearDsv
        let dsv_rec = [(0x4000, target_rec(frame::views::DSV_TAG, 0xD00))];
        let mut dsv_args = Vec::new();
        dsv_args.extend_from_slice(&0x4000u64.to_le_bytes());
        dsv_args.extend_from_slice(&3u32.to_le_bytes());
        dsv_args.extend_from_slice(&1.0f32.to_le_bytes());
        dsv_args.push(7u8);
        dsv_args.extend_from_slice(&0u32.to_le_bytes());
        push_bytes(&mut dsv_args, Some(&[]));
        assert_fast_matches_decode(Entry::ClearDsv, &dsv_args, &dsv_rec, true);

        // 3b. ClearUavUint / ClearUavFloat (#213): the view's words travel in the call; 0, 2 and
        // 17 rects (the serial stack cap falls back before any op), and a call without words.
        for (entry, float) in [(Entry::ClearUavUint, false), (Entry::ClearUavFloat, true)] {
            let values = [0u32, 7, 0x3f80_0000, 9];
            let vbytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let words = [frame::views::VIEW_TAG, 5, 6];
            let wbytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
            for (n, with_words, expect_fast) in [(0usize, true, true), (2, true, true), (17, true, false), (0, false, true)] {
                let mut rects = Vec::new();
                for i in 0..n {
                    for v in [i as i32, 1, 64, 64] {
                        rects.extend_from_slice(&v.to_le_bytes());
                    }
                }
                let mut args = Vec::new();
                args.extend_from_slice(&0x7000u64.to_le_bytes());
                push_bytes(&mut args, with_words.then_some(&wbytes[..]));
                args.extend_from_slice(&0x55u64.to_le_bytes());
                push_bytes(&mut args, Some(&vbytes));
                args.extend_from_slice(&(n as u32).to_le_bytes());
                push_bytes(&mut args, (n > 0).then_some(&rects[..]));
                let sink = assert_fast_matches_decode(entry, &args, &[], expect_fast);
                let Some(Op::ClearUav(u, v, f, r)) = sink.be.ops.last() else { panic!("no UAV clear in {:?}", sink.be.ops) };
                assert_eq!((u.handle, u.resource, u.words, *v, *f, r.len()), (0x7000, 0x55, if with_words { words } else { [0; 3] }, values, float, n));
                assert!(sink.be.ops.contains(&Op::Obj(0x55, 42)), "the resource is made known");
            }
            // A value block shorter than four words is not a fast call (the decoder reads zeros).
            let mut short = Vec::new();
            short.extend_from_slice(&0x7000u64.to_le_bytes());
            push_bytes(&mut short, Some(&wbytes));
            short.extend_from_slice(&0u64.to_le_bytes());
            push_bytes(&mut short, Some(&vbytes[..8]));
            short.extend_from_slice(&0u32.to_le_bytes());
            push_bytes(&mut short, None);
            let mut sink = MockSink::default();
            assert!(!run_fast_call(&mut sink, 0x1000, 1, entry as u16, &short, &[]));
            assert!(sink.be.ops.is_empty());
        }

        // 4. CopyTextureRegion + Resolve + ResolveQueries
        let tex_loc = |res: u64, sub: u32| {
            let mut b = [0u8; 40];
            b[0..8].copy_from_slice(&res.to_le_bytes());
            b[8..12].copy_from_slice(&sub.to_le_bytes()); // Subresource
            b[12..16].copy_from_slice(&0u32.to_le_bytes()); // sub index
            b
        };
        let mut ctr = Vec::new();
        push_bytes(&mut ctr, Some(&tex_loc(0x5000, 1)));
        ctr.extend_from_slice(&1u32.to_le_bytes());
        ctr.extend_from_slice(&2u32.to_le_bytes());
        ctr.extend_from_slice(&3u32.to_le_bytes());
        push_bytes(&mut ctr, Some(&tex_loc(0x6000, 1)));
        push_bytes(&mut ctr, None);
        assert_fast_matches_decode(Entry::CopyTextureRegion, &ctr, &[], true);

        let mut res = Vec::new();
        res.extend_from_slice(&0x7000u64.to_le_bytes());
        res.extend_from_slice(&0u32.to_le_bytes());
        res.extend_from_slice(&0x8000u64.to_le_bytes());
        res.extend_from_slice(&1u32.to_le_bytes());
        res.extend_from_slice(&28u32.to_le_bytes());
        assert_fast_matches_decode(Entry::Resolve, &res, &[], true);

        let mut rq = Vec::new();
        rq.extend_from_slice(&0x9000u64.to_le_bytes());
        rq.extend_from_slice(&2u32.to_le_bytes());
        rq.extend_from_slice(&0u32.to_le_bytes());
        rq.extend_from_slice(&4u32.to_le_bytes());
        rq.extend_from_slice(&0xA000u64.to_le_bytes());
        rq.extend_from_slice(&128u64.to_le_bytes());
        let rq_sink = assert_fast_matches_decode(Entry::ResolveQueries, &rq, &[], true);
        assert!(rq_sink.be.ops.contains(&Op::SetGpuClock));

        // 5. Write32 / Write64 (flags == 0 and flags == 1) / DepthBounds / BlendFactor
        let mut w32 = Vec::new();
        w32.extend_from_slice(&0x1000u64.to_le_bytes());
        w32.extend_from_slice(&42u32.to_le_bytes());
        w32.extend_from_slice(&0u32.to_le_bytes());
        w32.extend_from_slice(&0u32.to_le_bytes());
        assert_fast_matches_decode(Entry::Write32, &w32, &[], true);

        let mut w64_0 = Vec::new();
        w64_0.extend_from_slice(&0x2000u64.to_le_bytes());
        w64_0.extend_from_slice(&0xDEAD_BEEFu64.to_le_bytes());
        w64_0.extend_from_slice(&0u32.to_le_bytes());
        w64_0.extend_from_slice(&0u32.to_le_bytes());
        assert_fast_matches_decode(Entry::Write64, &w64_0, &[], true);

        let mut w64_ts = Vec::new();
        w64_ts.extend_from_slice(&0x2008u64.to_le_bytes());
        w64_ts.extend_from_slice(&0u64.to_le_bytes());
        w64_ts.extend_from_slice(&0u32.to_le_bytes());
        w64_ts.extend_from_slice(&1u32.to_le_bytes());
        let mut ts_sink = MockSink::default();
        assert!(run_fast_call(&mut ts_sink, 0x1000, 1, Entry::Write64 as u16, &w64_ts, &[]));
        assert!(matches!(ts_sink.be.ops.as_slice(), [Op::WriteValue(0x2008, _, 64), Op::PushStamp(0x2008, 1)]));

        let mut db = Vec::new();
        db.extend_from_slice(&0.25f32.to_le_bytes());
        db.extend_from_slice(&0.75f32.to_le_bytes());
        assert_fast_matches_decode(Entry::DepthBounds, &db, &[], true);

        let mut bf_some = Vec::new();
        push_bytes(&mut bf_some, Some(&color));
        assert_fast_matches_decode(Entry::BlendFactor, &bf_some, &[], true);
        let mut bf_none = Vec::new();
        push_bytes(&mut bf_none, None);
        assert_fast_matches_decode(Entry::BlendFactor, &bf_none, &[], true);
    }

    #[derive(Default)]
    struct WorkerModeMockVisitor {
        consts_len: usize,
        vb_len: usize,
        vp_len: usize,
        sc_len: usize,
        barrier_len: usize,
        uav_rects: usize,
        shading_rate: (u32, u32, u32),
        shading_rate_image: u64,
        quad_sample_mask: u64,
    }

    impl FastCmdVisitor for WorkerModeMockVisitor {
        const ROOT_CONST_CAP: usize = 128;
        const ALLOW_OVERSIZED_SLICES: bool = true;

        fn list_reset(&mut self, _: u64, _: u64) {}
        fn list_close(&mut self) {}
        fn draw(&mut self, _: u32, _: u32, _: u32, _: u32) {}
        fn draw_indexed(&mut self, _: u32, _: u32, _: u32, _: i32, _: u32) {}
        fn dispatch(&mut self, _: u32, _: u32, _: u32) {}
        fn dispatch_x(&mut self, _: u32, _: u32, _: u32, _: u32) {}
        fn dispatch_x_short(&mut self, _: usize) {}
        fn dispatch_mesh(&mut self, _: u32, _: u32, _: u32) {}
        fn dispatch_mesh_x(&mut self, _: u32, _: u64, _: u64, _: u64) {}
        fn set_shading_rate(&mut self, rate: u32, comb0: u32, comb1: u32) {
            self.shading_rate = (rate, comb0, comb1);
        }
        fn set_shading_rate_image(&mut self, resource: u64) {
            self.shading_rate_image = resource;
        }
        fn set_quad_sample_mask(&mut self, mask: u64) {
            self.quad_sample_mask = mask;
        }
        fn execute_indirect(&mut self, _: u64, _: u32, _: u64, _: u64, _: u64, _: u64) {}
        fn set_pipeline(&mut self, _: u64) {}
        fn set_root_table(&mut self, _: Stage, _: u32, _: u64) {}
        fn set_root_constants(&mut self, _: Stage, _: u32, _: u32, values: &[u32]) {
            self.consts_len = values.len();
        }
        fn set_root_view(&mut self, _: Stage, _: u32, _: u64) {}
        fn set_topology(&mut self, _: u32) {}
        fn set_stencil_ref(&mut self, _: u32) {}
        fn set_depth_bounds(&mut self, _: f32, _: f32) {}
        fn set_blend_factor(&mut self, _: Option<[f32; 4]>) {}
        fn set_index_buffer(&mut self, _: Option<IndexView>) {}
        fn set_vertex_buffers(&mut self, _: u32, views: &[VertexView]) {
            self.vb_len = views.len();
        }
        fn set_viewports(&mut self, viewports: &[Viewport]) {
            self.vp_len = viewports.len();
        }
        fn set_scissors(&mut self, scissors: &[Rect]) {
            self.sc_len = scissors.len();
        }
        fn set_heaps(&mut self, _: &[u64]) {}
        fn set_targets(&mut self, _: WireTargets<'_>) {}
        fn barrier(&mut self, barriers: &[ResBarrier]) {
            self.barrier_len = barriers.len();
        }
        fn barrier_groups_ptr(&mut self, _: u32) -> bool {
            true
        }
        fn barrier_groups_full(&mut self, _: &[u8]) {}
        fn sync(&mut self, _: u32, _: u32, _: u64, _: u64) {}
        fn clear_rtv(&mut self, _: u64, _: [f32; 4], _: &[Rect]) {}
        fn clear_dsv(&mut self, _: u64, _: u32, _: f32, _: u8, _: &[Rect]) {}
        fn clear_uav(&mut self, _: bool, _: u64, _: Option<[u32; 3]>, _: u64, _: [u32; 4], rects: &[Rect]) {
            self.uav_rects = rects.len();
        }
        fn copy_buffer_region(&mut self, _: u64, _: u64, _: u64, _: u64, _: u64) {}
        fn copy_resource(&mut self, _: u64, _: u64) {}
        fn copy_texture_region(&mut self, _: &[u8]) -> bool {
            true
        }
        fn resolve(&mut self, _: u64, _: u32, _: u64, _: u32, _: u32) {}
        fn resolve_queries(&mut self, _: u64, _: u32, _: u32, _: u32, _: u64, _: u64) {}
        fn copy_memory(&mut self, _: u64, _: u64, _: u64, _: u32) {}
        fn write32(&mut self, _: u64, _: u32, _: u32, _: u32) {}
        fn write64(&mut self, _: u64, _: u64, _: u32, _: u32) {}
        fn wait_value(&mut self, _: u64, _: u32, _: u64, _: u8) {}
        fn query_mark(&mut self, _: u64, _: u32, _: u32) {}
        fn allocate_upload(&mut self, _: u64, _: u64, _: u64) {}
    }

    #[test]
    fn worker_mode_visitor_handles_128_constants_and_oversized_slices() {
        let mut vis = WorkerModeMockVisitor::default();

        // 128 root constants
        let mut c_payload = Vec::new();
        for i in 0..128u32 {
            c_payload.extend_from_slice(&i.to_le_bytes());
        }
        let mut c_args = Vec::new();
        c_args.extend_from_slice(&0u32.to_le_bytes());
        c_args.extend_from_slice(&128u32.to_le_bytes());
        push_bytes(&mut c_args, Some(&c_payload));
        c_args.extend_from_slice(&0u32.to_le_bytes());
        assert!(dispatch_wire_entry(&mut vis, Entry::GraphicsConstants, &c_args));
        assert_eq!(vis.consts_len, 128);

        // 17 vertex buffers, viewports, scissors, barriers
        let mut vb_args = Vec::new();
        vb_args.extend_from_slice(&0u32.to_le_bytes());
        vb_args.extend_from_slice(&17u32.to_le_bytes());
        push_bytes(&mut vb_args, Some(&vec![0u8; 17 * VertexView::SIZE]));
        assert!(dispatch_wire_entry(&mut vis, Entry::VertexBuffers, &vb_args));
        assert_eq!(vis.vb_len, 17);

        let mut vp_args = Vec::new();
        vp_args.extend_from_slice(&17u32.to_le_bytes());
        push_bytes(&mut vp_args, Some(&vec![0u8; 17 * Viewport::SIZE]));
        assert!(dispatch_wire_entry(&mut vis, Entry::Viewports, &vp_args));
        assert_eq!(vis.vp_len, 17);

        let mut sc_args = Vec::new();
        sc_args.extend_from_slice(&17u32.to_le_bytes());
        push_bytes(&mut sc_args, Some(&vec![0u8; 17 * Rect::SIZE]));
        assert!(dispatch_wire_entry(&mut vis, Entry::Scissors, &sc_args));
        assert_eq!(vis.sc_len, 17);

        let mut br_args = Vec::new();
        br_args.extend_from_slice(&17u32.to_le_bytes());
        push_bytes(&mut br_args, Some(&vec![0u8; 17 * ResBarrier::SIZE]));
        assert!(dispatch_wire_entry(&mut vis, Entry::Barrier, &br_args));
        assert_eq!(vis.barrier_len, 17);

        // A UAV clear with 17 rectangles runs in worker mode (no serial fallback, #213).
        let mut uav = Vec::new();
        uav.extend_from_slice(&0x7000u64.to_le_bytes());
        push_bytes(&mut uav, Some(&[0u8; 12]));
        uav.extend_from_slice(&0u64.to_le_bytes());
        push_bytes(&mut uav, Some(&[0u8; 16]));
        uav.extend_from_slice(&17u32.to_le_bytes());
        push_bytes(&mut uav, Some(&vec![0u8; 17 * Rect::SIZE]));
        assert!(dispatch_wire_entry(&mut vis, Entry::ClearUavUint, &uav));
        assert_eq!(vis.uav_rects, 17);
    }

    #[test]
    fn single_root_constant_preserves_slot_value_offset_order() {
        for (entry, stage) in [
            (Entry::GraphicsConstant, Stage::Graphics),
            (Entry::ComputeConstant, Stage::Compute),
        ] {
            let mut args = Vec::new();
            args.extend_from_slice(&3u32.to_le_bytes()); // slot
            args.extend_from_slice(&0x3F80_0000u32.to_le_bytes()); // value
            args.extend_from_slice(&5u32.to_le_bytes()); // offset
            let sink = assert_fast_matches_decode(entry, &args, &[], true);
            assert_eq!(sink.be.ops, vec![Op::RootConstants(stage, 3, 5, vec![0x3F80_0000])]);
        }
    }
    #[test]
    fn decodes_shading_rate_and_image_state() {
        let mut v = WorkerModeMockVisitor::default();
        let mut rate = [0u8; 12];
        rate[..4].copy_from_slice(&0x5u32.to_le_bytes());
        rate[4..8].copy_from_slice(&0x1u32.to_le_bytes());
        rate[8..].copy_from_slice(&0x2u32.to_le_bytes());
        assert!(dispatch_wire_entry(&mut v, Entry::SetShadingRate, &rate));
        assert_eq!(v.shading_rate, (0x5, 0x1, 0x2));
        let image = 0x1234u64.to_le_bytes();
        assert!(dispatch_wire_entry(&mut v, Entry::SetShadingRateImage, &image));
        assert_eq!(v.shading_rate_image, 0x1234);
    }

    /// `SetQuadSampleMask` (#215): the wire entry reaches the visitor, and the decoded `Call` (the
    /// path a cut list replays) says the same.
    #[test]
    fn decodes_quad_sample_mask_on_the_wire_and_as_a_call() {
        let mut v = WorkerModeMockVisitor::default();
        let mask = 0xffff_0000_0000_ffffu64;
        assert!(dispatch_wire_entry(&mut v, Entry::SetQuadSampleMask, &mask.to_le_bytes()));
        assert_eq!(v.quad_sample_mask, mask);
        let bytes = mask.to_le_bytes();
        let rec = frame::decode::decode_call(Entry::SetQuadSampleMask as u16, 0x10, &bytes).unwrap();
        assert_eq!(rec.call, Call::SetQuadSampleMask(mask));
    }

}

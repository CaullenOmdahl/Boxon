//! The dynamic state a command list sets for its draws, and counts of the pipeline states draws
//! use (AGENTS.md rule 5: what the title asks for is visible in the log).
//!
//! D3D12 keeps the stencil reference, the blend factor and the depth bounds per command list; a
//! list starts with 0, 1.0 and 0..1 (vkd3d-proton command.c:7149-7150 for the bounds). Every
//! graphics pipeline declares them dynamic (`pipejob::DYNAMIC`), so each draw records them;
//! `DynSet` skips a value the command buffer already holds.
use ash::vk;
use frame::gfx::GraphicsState;

/// The dynamic state last recorded into the command buffer `cb`, so a draw records only what
/// changed, as vkd3d-proton's dirty flags do (command.c:8405-8464 `update_dynamic_state`:
/// viewports and scissors only when VKD3D_DYNAMIC_STATE_VIEWPORT/SCISSOR are dirty). Why it
/// matters: RADV marks a state dirty on every vkCmdSet* call without comparing the value
/// (radv_cmd_buffer.c `radv_cmd_set_viewport`, `radv_cmd_set_stencil_reference`, ...) and then
/// writes its context registers again before the draw, so each draw rolled the hardware context
/// (RGP r1, perf-spikes.md hand-off 6; learnings gpu-2.md).
/// Reset (`cb` null) whenever the bind cache sees a new command buffer (lib.rs `bind_cached`): a
/// new command buffer starts with no dynamic state, and a freed handle can come back. Topology and
/// primitive restart are forgotten at mesh draws: a mesh pipeline has them static, and binding it
/// leaves them undefined for the next pipeline that has them dynamic.
/// (`VKB_DYN_CACHE`, the A/B of gpu-2, was answered and removed: the skip stays, cleanup 2026-11-29.)
#[derive(Clone, Debug, Default)]
pub struct DynSet {
    pub cb: vk::CommandBuffer,
    viewports: Vec<[u32; 6]>,
    scissors: Vec<[i32; 4]>,
    stencil_ref: Option<u32>,
    blend: Option<[u32; 4]>,
    bounds: Option<[u32; 2]>,
    depth_write: Option<bool>,
    stencil_mask: Option<u32>,
    input: Option<(vk::PrimitiveTopology, bool)>,
    /// The fragment shading rate last set (width, height, the two combiner ops; #214), only on a device with VRS.
    vrs: Option<[u32; 4]>,
    /// Vertex buffer per slot (buffer, offset, size, stride) and the index buffer (buffer, offset,
    /// size, type) as last bound: command buffer state that survives pipeline binds, like the
    /// dynamic states above. RADV marks them dirty at every bind without comparing
    /// (radv_cmd_buffer.c `radv_CmdBindVertexBuffers2`, `radv_CmdBindIndexBuffer2`); vkd3d-proton
    /// binds them only when the title's views changed (command.c:8547-8548
    /// `d3d12_command_list_update_dynamic_state`, `dirty_vbos`; command.c:9189-9204
    /// `d3d12_command_list_update_index_buffer`, `index_buffer.is_dirty`). gpu-3 2026-11-27.
    vbufs: Vec<Option<[u64; 4]>>,
    index: Option<[u64; 4]>,
    /// Whether the pipeline of the last draw had the binding strides as dynamic state
    /// ([`DynSet::pipeline`]); false for a command buffer without a draw yet.
    strides_dynamic: bool,
}



impl DynSet {
    /// True when `v` differs from what `slot` holds for this command buffer (and stores it).
    fn changed<T: PartialEq>(slot: &mut Option<T>, v: T) -> bool {
        if slot.as_ref() == Some(&v) {
            return false;
        }
        *slot = Some(v);
        true
    }

    /// True when vertex buffer slot `slot` must be bound again (and stores it). (`VKB_VB_CACHE`, the
    /// A/B of gpu-3, was answered and removed: the skip stays, cleanup 2026-11-29.)
    pub fn vertex_changed(&mut self, slot: u32, buf: vk::Buffer, off: u64, size: u64, stride: u64) -> bool {
        use ash::vk::Handle;
        let s = slot as usize;
        if self.vbufs.len() <= s {
            self.vbufs.resize(s + 1, None);
        }
        Self::changed(&mut self.vbufs[s], [buf.as_raw(), off, size, stride])
    }

    /// True when the index buffer must be bound again (and stores it).
    pub fn index_changed(&mut self, buf: vk::Buffer, off: u64, size: u64, ty: vk::IndexType) -> bool {
        use ash::vk::Handle;
        Self::changed(&mut self.index, [buf.as_raw(), off, size, ty.as_raw() as u64])
    }

    /// The draw's pipeline is bound; `strides_dynamic`: it has the binding strides as dynamic state
    /// (`pipejob::strides_dynamic`). Called at every draw, before its vertex buffers are bound.
    ///
    /// The stride of `vkCmdBindVertexBuffers2` is dynamic state, unlike the buffer and offset. A
    /// pipeline without it as dynamic state (no vertex inputs: full-screen passes, mesh draws)
    /// leaves it undefined for the pipelines after it (Vulkan spec, "Dynamic State"), and RADV
    /// writes its own static strides over every binding's at the bind (radv_cmd_buffer.c:1261-1264
    /// `radv_bind_dynamic_state`, `RADV_DYNAMIC_VERTEX_INPUT_BINDING_STRIDE`). So the first
    /// pipeline with dynamic strides after one without binds every slot again, as vkd3d-proton
    /// does (command.c:7683-7688 `d3d12_command_list_update_graphics_pipeline`: "If we didn't use
    /// to have dynamic vertex strides, but we then bind a pipeline with dynamic strides, we will
    /// need to rebind all VBOs", `dirty_vbos = ~0u`). The first port of `dirty_vbos` (e50ec3e4) left
    /// this guard out: a draw that found its buffer "unchanged" after a full-screen pass drew with
    /// stride 0, three times vertex 0, and nothing was rasterised. The title's exposure pass is one
    /// (exposure-pair.md): its targets kept their first value or zero, hence the black or
    /// flickering picture.
    pub fn pipeline(&mut self, strides_dynamic: bool) {
        if strides_dynamic && !self.strides_dynamic {
            self.vbufs.clear();
        }
        self.strides_dynamic = strides_dynamic;
    }

    /// Slot `slot` was bound outside `vertex_changed` (the rectangle expansion's own buffer).
    pub fn forget_vertex(&mut self, slot: u32) {
        if let Some(v) = self.vbufs.get_mut(slot as usize) {
            *v = None;
        }
    }

    fn start(&mut self, cb: vk::CommandBuffer) {
        if self.cb != cb {
            *self = DynSet { cb, ..Default::default() };
        }
    }
}

#[derive(Clone, Debug)]
pub struct ListState {
    pub stencil_ref: u32,
    pub blend_constants: [f32; 4],
    /// `OMSetDepthBounds(min, max)`.
    pub depth_bounds: [f32; 2],
    /// The read-only planes (depth, stencil) of the bound DSV (`D3D12_DSV_FLAG_READ_ONLY_*`).
    pub dsv_read_only: (bool, bool),
    /// What the current command buffer already holds (not title state; a new list starts a new
    /// command buffer, so the reset with the list state loses nothing).
    pub set: DynSet,
}

impl Default for ListState {
    fn default() -> Self {
        ListState { stencil_ref: 0, blend_constants: [1.0; 4], depth_bounds: [0.0, 1.0], dsv_read_only: (false, false), set: DynSet::default() }
    }
}

/// The Vulkan topology of a `D3D_PRIMITIVE_TOPOLOGY` (the console's rectangles and quads draw as
/// triangle lists here; the draw path expands rectangles itself).
pub fn topology(t: u32) -> vk::PrimitiveTopology {
    match t {
        1 => vk::PrimitiveTopology::POINT_LIST,
        2 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        // 4 = triangle list; 17 = the console's rectangle list (expanded by the draw path, lib.rs).
        4 | 17 => vk::PrimitiveTopology::TRIANGLE_LIST,
        _ => {
            // Adjacency, patch lists, 0 or an unknown code: drawn as a triangle list, a guess (rule 32).
            umem::loud::fail("primitive topology not mapped (drawn as a triangle list)", || format!("vkback: D3D_PRIMITIVE_TOPOLOGY {t}"));
            vk::PrimitiveTopology::TRIANGLE_LIST
        }
    }
}

/// The pipeline state as the host makes it, with what it leaves out (each noted once per kind):
/// logic ops (not applied yet), ForcedSampleCount (ignored, as vkd3d-proton), conservative rasterization
/// on a device without the extension, the depth bounds test on a device without the feature
/// (`depth_bounds_ok`; as boxon-gpu-vk pipeline/host.rs:695-708 then: the draws pass at every depth),
/// and blending on integer targets.
///
/// Integer targets: as boxon-gpu-vk pipeline/host.rs:166-188 `host_blend`. The console ignores
/// blending there and the title leaves it on (an `R8_UINT` world target, eb5061cc); Vulkan forbids
/// it (no COLOR_ATTACHMENT_BLEND), as D3D12 does. Guards carried over: only when an integer target
/// blends; one description for all targets (no IndependentBlendEnable) becomes a copy per target,
/// so the float targets keep blending. The integer test is on the Vulkan format (`fmt::is_vk_integer`,
/// a superset of host.rs:132 `integer_format`).
pub fn host_state(g: &GraphicsState, depth_bounds_ok: bool, conservative_ok: bool) -> (GraphicsState, Vec<(&'static str, String)>) {
    let mut notes = vec![];
    let count = (g.rt_count as usize).min(8);
    for i in 0..count {
        let b = if g.independent_blend { &g.blend[i] } else { &g.blend[0] };
        if b.logic_enable {
            notes.push(("logic op ignored", format!("rt {i} op {}", b.logic_op)));
        }
    }
    // ForcedSampleCount: vkd3d-proton ignores it too, with a FIXME (state.c:3753-3754); counted here.
    if g.forced_samples != 0 {
        notes.push(("ForcedSampleCount ignored (as vkd3d-proton)", format!("{} samples", g.forced_samples)));
    }
    let mut g = g.clone();
    let integer = |i: usize| crate::fmt::dxgi(g.rt_formats[i], false).is_some_and(|(f, _)| crate::fmt::is_vk_integer(f));
    let blends = |i: usize| g.blend[if g.independent_blend { i } else { 0 }].blend_enable;
    let off: Vec<usize> = (0..count).filter(|&i| integer(i) && blends(i)).collect();
    if !off.is_empty() {
        notes.push(("blending off on an integer render target (boxon-gpu-vk host_blend)", format!("rt {off:?} formats {:?}", &g.rt_formats[..count])));
        if !g.independent_blend {
            g.independent_blend = true;
            g.blend = [g.blend[0]; 8];
        }
        for i in off {
            g.blend[i].blend_enable = false;
        }
    }
    if g.conservative != 0 && !conservative_ok {
        notes.push(("conservative rasterization without VK_EXT_conservative_rasterization (drawn without)", format!("mode {}", g.conservative)));
        g.conservative = 0;
    }
    if g.depth_bounds && !depth_bounds_ok {
        notes.push(("depth bounds test without the depthBounds feature (draws pass at every depth)", String::new()));
        g.depth_bounds = false;
    }
    (g, notes)
}

/// Whether a draw restarts strips at the cut index: as vkd3d-proton command.c:8542-8546 (dynamic
/// `PRIMITIVE_RESTART_ENABLE` = strip cut value set and a topology that can restart, state.c:4383
/// `vkd3d_topology_can_restart`). Vulkan always cuts at the index type's all-ones value, which is
/// what D3D12's two cut values are (0xFFFF, 0xFFFFFFFF).
pub fn restart(g: Option<&GraphicsState>, topo: vk::PrimitiveTopology) -> bool {
    g.is_some_and(|g| g.strip_cut != 0) && matches!(topo, vk::PrimitiveTopology::LINE_STRIP | vk::PrimitiveTopology::TRIANGLE_STRIP)
}

/// Whether the pipeline's sample mask leaves out samples it draws (bits past the sample count
/// mean nothing).
pub fn masks_samples(g: &GraphicsState) -> bool {
    let all = if g.samples >= 32 { u32::MAX } else { (1u32 << g.samples.max(1)) - 1 };
    g.sample_mask & all != all
}

/// Vertex input translation result: bindings, attributes, `vb_floats` mask and diagnostic notes.
type VertexInputState = (Vec<vk::VertexInputBindingDescription>, Vec<vk::VertexInputAttributeDescription>, u32, Vec<(&'static str, String)>);

/// Translates `g`'s input elements against a vertex shader input signature `(name, semantic_index, reg, system_value)`.
/// Returns `(bindings, attributes, vb_floats_mask, diagnostic_notes)`.
pub fn vertex_input_from(
    g: &GraphicsState,
    sig: Option<&[(String, u32, u32, u32)]>,
) -> VertexInputState {
    let (mut binds, mut attrs, mut fails) = (vec![], vec![], vec![]);
    let mut vb_floats = 0u32;
    if g.inputs.is_empty() {
        return (binds, attrs, vb_floats, fails);
    }
    let Some(sig) = sig else {
        fails.push(("vertex inputs without a vertex shader signature", format!("{} elements", g.inputs.len())));
        return (binds, attrs, vb_floats, fails);
    };
    let mut next_offset = [0u32; 16];
    for e in &g.inputs {
        let slot = e.slot.min(15);
        if e.slot > 15 {
            // D3D12 has 32 input slots; our bindings stop at 16, so this element reads slot 15's buffer (rule 32).
            fails.push(("vertex input slot over 15 (reads slot 15's buffer)", format!("slot {} format {} semantic index {:?}", e.slot, e.format, e)));
        }
        let Some((f, bpp)) = crate::fmt::dxgi(e.format, false) else {
            fails.push(("vertex input format unmapped", format!("{} {}", e.name, e.format)));
            continue;
        };
        let offset = if e.offset == u32::MAX {
            next_offset[slot as usize].checked_next_multiple_of(bpp.clamp(1, 4)).unwrap_or(u32::MAX)
        } else {
            e.offset
        };
        next_offset[slot as usize] = offset.saturating_add(bpp);
        let Some(&(_, _, reg, _)) = sig.iter().find(|(n, i, _, sv)| n.eq_ignore_ascii_case(&e.name) && *i == e.semantic_index && *sv == 0) else {
            continue; // not read by the shader
        };
        if !binds.iter().any(|b: &vk::VertexInputBindingDescription| b.binding == slot) {
            if e.class == 1 && e.step_rate > 1 {
                fails.push(("instance step rate > 1 ignored", format!("{}", e.step_rate)));
            }
            binds.push(vk::VertexInputBindingDescription::default().binding(slot).stride(0).input_rate(if e.class == 1 { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX }));
        }
        attrs.push(vk::VertexInputAttributeDescription::default().location(reg).binding(slot).format(f).offset(offset));
        if slot == 0 && matches!(e.format, 2 | 6 | 16 | 41) {
            for w in offset / 4..(offset + bpp) / 4 {
                if w < 32 {
                    vb_floats |= 1 << w;
                }
            }
        }
    }
    (binds, attrs, vb_floats, fails)
}

/// Destination for dynamic pipeline-state commands (`Tape` or worker-local `TapeData`).
// reason: each method has the Vulkan valid-usage contract of the identically named `vkCmdSet*` call.
#[allow(clippy::missing_safety_doc)]
pub trait DynSink {
    unsafe fn viewports(&mut self, cb: vk::CommandBuffer, vp: &[vk::Viewport]);
    unsafe fn scissors(&mut self, cb: vk::CommandBuffer, sc: &[vk::Rect2D]);
    unsafe fn stencil_ref(&mut self, cb: vk::CommandBuffer, face: vk::StencilFaceFlags, r: u32);
    unsafe fn blend_constants(&mut self, cb: vk::CommandBuffer, c: &[f32; 4]);
    unsafe fn depth_bounds(&mut self, cb: vk::CommandBuffer, min: f32, max: f32);
    unsafe fn depth_write_enable(&mut self, cb: vk::CommandBuffer, on: bool);
    unsafe fn stencil_write_mask(&mut self, cb: vk::CommandBuffer, face: vk::StencilFaceFlags, m: u32);
    unsafe fn primitive_topology(&mut self, cb: vk::CommandBuffer, topo: vk::PrimitiveTopology);
    unsafe fn primitive_restart_enable(&mut self, cb: vk::CommandBuffer, on: bool);
    /// `vkCmdSetFragmentShadingRateKHR(size, [primitive op, attachment op])` (#214).
    unsafe fn fragment_shading_rate(&mut self, cb: vk::CommandBuffer, size: vk::Extent2D, ops: [vk::FragmentShadingRateCombinerOpKHR; 2]);
}

impl DynSink for &crate::tape::Tape {
    #[inline]
    unsafe fn viewports(&mut self, cb: vk::CommandBuffer, vp: &[vk::Viewport]) { unsafe { self.cmd_set_viewport_with_count(cb, vp) }; }
    #[inline]
    unsafe fn scissors(&mut self, cb: vk::CommandBuffer, sc: &[vk::Rect2D]) { unsafe { self.cmd_set_scissor_with_count(cb, sc) }; }
    #[inline]
    unsafe fn stencil_ref(&mut self, cb: vk::CommandBuffer, face: vk::StencilFaceFlags, r: u32) { unsafe { self.cmd_set_stencil_reference(cb, face, r) }; }
    #[inline]
    unsafe fn blend_constants(&mut self, cb: vk::CommandBuffer, c: &[f32; 4]) { unsafe { self.cmd_set_blend_constants(cb, c) }; }
    #[inline]
    unsafe fn depth_bounds(&mut self, cb: vk::CommandBuffer, min: f32, max: f32) { unsafe { self.cmd_set_depth_bounds(cb, min, max) }; }
    #[inline]
    unsafe fn depth_write_enable(&mut self, cb: vk::CommandBuffer, on: bool) { unsafe { self.cmd_set_depth_write_enable(cb, on) }; }
    #[inline]
    unsafe fn stencil_write_mask(&mut self, cb: vk::CommandBuffer, face: vk::StencilFaceFlags, m: u32) { unsafe { self.cmd_set_stencil_write_mask(cb, face, m) }; }
    #[inline]
    unsafe fn primitive_topology(&mut self, cb: vk::CommandBuffer, topo: vk::PrimitiveTopology) { unsafe { self.cmd_set_primitive_topology(cb, topo) }; }
    #[inline]
    unsafe fn primitive_restart_enable(&mut self, cb: vk::CommandBuffer, on: bool) { unsafe { self.cmd_set_primitive_restart_enable(cb, on) }; }
    #[inline]
    unsafe fn fragment_shading_rate(&mut self, cb: vk::CommandBuffer, size: vk::Extent2D, ops: [vk::FragmentShadingRateCombinerOpKHR; 2]) { unsafe { self.cmd_set_fragment_shading_rate(cb, size, ops) }; }
}

impl DynSink for &mut crate::tape::TapeData {
    #[inline]
    unsafe fn viewports(&mut self, _cb: vk::CommandBuffer, vp: &[vk::Viewport]) {
        match vp {
            [one] => self.push(crate::tape::Op::Viewport(*one)),
            _ => self.push(crate::tape::Op::Viewports(vp.to_vec())),
        }
    }
    #[inline]
    unsafe fn scissors(&mut self, _cb: vk::CommandBuffer, sc: &[vk::Rect2D]) {
        match sc {
            [one] => self.push(crate::tape::Op::Scissor(*one)),
            _ => self.push(crate::tape::Op::Scissors(sc.to_vec())),
        }
    }
    #[inline]
    unsafe fn stencil_ref(&mut self, _cb: vk::CommandBuffer, face: vk::StencilFaceFlags, r: u32) { self.push(crate::tape::Op::StencilReference(face, r)); }
    #[inline]
    unsafe fn blend_constants(&mut self, _cb: vk::CommandBuffer, c: &[f32; 4]) { self.push(crate::tape::Op::BlendConstants(*c)); }
    #[inline]
    unsafe fn depth_bounds(&mut self, _cb: vk::CommandBuffer, min: f32, max: f32) { self.push(crate::tape::Op::DepthBounds(min, max)); }
    #[inline]
    unsafe fn depth_write_enable(&mut self, _cb: vk::CommandBuffer, on: bool) { self.push(crate::tape::Op::DepthWriteEnable(on)); }
    #[inline]
    unsafe fn stencil_write_mask(&mut self, _cb: vk::CommandBuffer, face: vk::StencilFaceFlags, m: u32) { self.push(crate::tape::Op::StencilWriteMask(face, m)); }
    #[inline]
    unsafe fn primitive_topology(&mut self, _cb: vk::CommandBuffer, topo: vk::PrimitiveTopology) { self.push(crate::tape::Op::PrimitiveTopology(topo)); }
    #[inline]
    unsafe fn primitive_restart_enable(&mut self, _cb: vk::CommandBuffer, on: bool) { self.push(crate::tape::Op::PrimitiveRestartEnable(on)); }
    #[inline]
    unsafe fn fragment_shading_rate(&mut self, _cb: vk::CommandBuffer, size: vk::Extent2D, ops: [vk::FragmentShadingRateCombinerOpKHR; 2]) { self.push(crate::tape::Op::FragmentShadingRate(size, ops)); }
}

impl ListState {
    /// Records the state for a draw with pipeline state `g`: the dynamic state of
    /// `pipejob::DYNAMIC`, and of `DYNAMIC_INPUT` unless it is a mesh draw. Bounds outside 0..1
    /// are clamped and counted: the device has no VK_EXT_depth_range_unrestricted enabled, and
    /// D3D12 requires 0 <= min <= max <= 1 as well.
    ///
    /// # Safety
    /// `cb` is recording, inside the draw's rendering pass, with its graphics pipeline bound.
    // reason: the dynamic-state record mirrors the pieces of one draw; no natural grouping.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record(&mut self, mut dev: impl DynSink, cb: vk::CommandBuffer, g: Option<&GraphicsState>, topo: vk::PrimitiveTopology, mesh: bool, vp: &[vk::Viewport], sc: &[vk::Rect2D], vrs: Option<crate::dev::vrs::Resolved>, counts: &mut Counts) {
        let set = &mut self.set;
        set.start(cb);
        unsafe {
            let vp_same = set.viewports.len() == vp.len()
                && set.viewports.iter().zip(vp).all(|(&cur, v)| cur == [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits));
            if !vp_same {
                dev.viewports(cb, vp);
                set.viewports.clear();
                set.viewports.extend(vp.iter().map(|v| [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits)));
            }
            let sc_same = set.scissors.len() == sc.len()
                && set.scissors.iter().zip(sc).all(|(&cur, r)| cur == [r.offset.x, r.offset.y, r.extent.width as i32, r.extent.height as i32]);
            if !sc_same {
                dev.scissors(cb, sc);
                set.scissors.clear();
                set.scissors.extend(sc.iter().map(|r| [r.offset.x, r.offset.y, r.extent.width as i32, r.extent.height as i32]));
            }
            if DynSet::changed(&mut set.stencil_ref, self.stencil_ref) {
                dev.stencil_ref(cb, vk::StencilFaceFlags::FRONT_AND_BACK, self.stencil_ref);
            }
            if DynSet::changed(&mut set.blend, self.blend_constants.map(f32::to_bits)) {
                dev.blend_constants(cb, &self.blend_constants);
            }
            let [min, max] = self.depth_bounds.map(|v| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) });
            if [min, max] != self.depth_bounds {
                counts.bounds_clamped += 1;
            }
            if DynSet::changed(&mut set.bounds, [min.to_bits(), max.to_bits()]) {
                dev.depth_bounds(cb, min, max);
            }
            // Depth writes and the stencil write mask, as vkd3d-proton: the pipeline's
            // (depthWriteEnable only with the depth test, state.c:3925-3930), off for a read-only plane of
            // the bound DSV (dsv_plane_write_enable, command.c:15350 and 8481-8493). boxon-gpu-vk leaves this
            // to vkd3d and puts such a texture in DEPTH_READ (draw.rs:4322 `depth_state`). A graphics pipeline
            // always has its state (make_gfx needs it), so `None` does not reach a draw.
            let (ro_depth, ro_stencil) = self.dsv_read_only;
            let depth_write = g.is_some_and(|g| g.depth_enable && g.depth_write_mask != 0) && !ro_depth;
            let stencil_mask = if ro_stencil { 0 } else { g.map_or(0, |g| u32::from(g.stencil_write_mask)) };
            if DynSet::changed(&mut set.depth_write, depth_write) {
                dev.depth_write_enable(cb, depth_write);
            }
            if DynSet::changed(&mut set.stencil_mask, stencil_mask) {
                dev.stencil_write_mask(cb, vk::StencilFaceFlags::FRONT_AND_BACK, stencil_mask);
            }
            if ro_depth || ro_stencil {
                counts.read_only_dsv += 1;
            }
            // The fragment shading rate (#214): `Some` exactly on a device with VRS (`pipejob::VRS_DYNAMIC`), where
            // every graphics pipeline has it dynamic. This is the one place both the serial recorder and the
            // parallel workers (`DynSink` for the tape and for `TapeData`) record it: the same decision, no serial
            // bailout (rule 7).
            if let Some(r) = vrs {
                let key = [r.extent.width, r.extent.height, r.ops[0].as_raw() as u32, r.ops[1].as_raw() as u32];
                if DynSet::changed(&mut set.vrs, key) {
                    dev.fragment_shading_rate(cb, r.extent, r.ops);
                    crate::dev::vrs::bump(&crate::dev::vrs::STATS.set_cmds);
                    if (r.extent.width, r.extent.height) != (1, 1) {
                        crate::dev::vrs::bump(&crate::dev::vrs::STATS.set_coarse);
                    }
                }
            }
            let restart = !mesh && restart(g, topo);
            if mesh {
                set.input = None;
            } else if DynSet::changed(&mut set.input, (topo, restart)) {
                dev.primitive_topology(cb, topo);
                dev.primitive_restart_enable(cb, restart);
            }
            counts.draw(g, restart);
        }
    }
}

/// Counts since the last log line (`live`'s five-second line): draws and distinct pipelines with
/// the depth bounds test, alpha to coverage, a sample mask that leaves samples out, and strips cut
/// at the restart index; `OMSetDepthBounds` calls and those away from 0..1.
#[derive(Default)]
pub struct Counts {
    pub draws: [u64; 4],
    pub pipes: [std::collections::HashSet<u64>; 4],
    pub bounds_calls: u64,
    pub bounds_narrow: u64,
    pub bounds_clamped: u64,
    /// Draws with a read-only plane in the bound DSV (writes to it turned off).
    pub read_only_dsv: u64,
    /// The pipeline the next `draw` counts for.
    pub pipeline: u64,
}

impl Counts {
    fn draw(&mut self, g: Option<&GraphicsState>, restart: bool) {
        let Some(g) = g else { return };
        for (i, on) in [g.depth_bounds, g.alpha_to_coverage, masks_samples(g), restart].into_iter().enumerate() {
            if on {
                self.draws[i] += 1;
                self.pipes[i].insert(self.pipeline);
            }
        }
    }

    pub fn set_bounds(&mut self, min: f32, max: f32) {
        self.bounds_calls += 1;
        if (min, max) != (0.0, 1.0) {
            self.bounds_narrow += 1;
        }
    }

    pub fn merge(&mut self, other: &mut Counts) {
        for i in 0..4 {
            self.draws[i] += other.draws[i];
            self.pipes[i].extend(other.pipes[i].drain());
        }
        self.bounds_calls += other.bounds_calls;
        self.bounds_narrow += other.bounds_narrow;
        self.bounds_clamped += other.bounds_clamped;
        self.read_only_dsv += other.read_only_dsv;
        if other.pipeline != 0 {
            self.pipeline = other.pipeline;
        }
        other.draws = [0; 4];
        other.bounds_calls = 0;
        other.bounds_narrow = 0;
        other.bounds_clamped = 0;
        other.read_only_dsv = 0;
        other.pipeline = 0;
    }

    /// The log line's text; starts the next window.
    pub fn report(&mut self) -> String {
        let p = |i: usize| self.pipes[i].len();
        let s = format!(
            "draws (pipelines) with depth bounds {} ({}), alpha to coverage {} ({}), a sample mask {} ({}), strip restart {} ({}); depth bounds set {} (away from 0..1 {}, clamped draws {}); draws with a read-only DSV plane {}; pipelines made with interlock {}, with conservative rasterization {} (alpha to coverage off: the pixel shader writes the sample mask {}); compute stages with 32 lanes {}, with 64 for lack of wave sizes in the cache {}; required subgroup sizes clamped to the device's range {}, left to the driver {}; dual-source pipelines {} (second target moved to source 1 {}, with outputs past target 1 left {}); pipelines made with level-1 buffer robustness {}; {}",
            self.draws[0], p(0), self.draws[1], p(1), self.draws[2], p(2), self.draws[3], p(3),
            self.bounds_calls, self.bounds_narrow, self.bounds_clamped, self.read_only_dsv,
            crate::pipejob::INTERLOCK_PIPES.load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::CONSERVATIVE_PIPES.load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::A2C_OFF_PIPES.load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::WAVE32_STAGES.load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::WAVES_UNKNOWN.load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::SUBGROUP_CLAMPED.load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::SUBGROUP_DROPPED.load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::DUAL_SOURCE_PIPES[0].load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::DUAL_SOURCE_PIPES[1].load(std::sync::atomic::Ordering::Relaxed),
            crate::pipejob::DUAL_SOURCE_PIPES[2].load(std::sync::atomic::Ordering::Relaxed),
            crate::dev::robust::PIPES.load(std::sync::atomic::Ordering::Relaxed),
            crate::spv_pass::quadmask::report(),
        );
        let pipeline = self.pipeline;
        *self = Counts { pipeline, ..Default::default() };
        s
    }
}

/// What a SPIR-V module uses that the pipeline state depends on: fragment shader interlock
/// (rasterizer ordered views, boxon-vkshader 389db9ef), and an output decorated `BuiltIn
/// SampleMask` (SV_Coverage written: vkd3d-proton turns alpha to coverage off then, state.c:5092).
#[derive(Default, Debug, PartialEq, Eq)]
pub struct SpirvUses {
    pub interlock: bool,
    pub writes_sample_mask: bool,
    /// Subgroup operations (the GroupNonUniform capabilities vkd3d-proton counts as
    /// `VKD3D_SHADER_META_FLAG_USES_SUBGROUP_OPERATIONS`, vkd3d_shader_main.c:849-857).
    pub subgroups: bool,
}

pub fn spirv_uses(words: &[u32]) -> SpirvUses {
    const OP_CAPABILITY: u32 = 17;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const DECORATION_BUILTIN: u32 = 11;
    const BUILTIN_SAMPLE_MASK: u32 = 20;
    const STORAGE_OUTPUT: u32 = 3;
    // FragmentShaderSampleInterlockEXT, FragmentShaderShadingRateInterlockEXT, FragmentShaderPixelInterlockEXT.
    const INTERLOCK: [u32; 3] = [5363, 5372, 5378];
    // GroupNonUniform, ..Vote, ..Arithmetic, ..Ballot, ..Shuffle, ..ShuffleRelative, ..Clustered, ..Quad.
    const SUBGROUP: [u32; 8] = [61, 62, 63, 64, 65, 66, 67, 68];
    let mut u = SpirvUses::default();
    let (mut masks, mut outputs) = (vec![], vec![]);
    let mut i = 5;
    while i < words.len() {
        let (op, n) = (words[i] & 0xffff, (words[i] >> 16) as usize);
        if n == 0 || i + n > words.len() {
            break;
        }
        let w = &words[i..i + n];
        match op {
            OP_CAPABILITY if n >= 2 && INTERLOCK.contains(&w[1]) => u.interlock = true,
            OP_CAPABILITY if n >= 2 && SUBGROUP.contains(&w[1]) => u.subgroups = true,
            OP_DECORATE if n >= 4 && w[2] == DECORATION_BUILTIN && w[3] == BUILTIN_SAMPLE_MASK => masks.push(w[1]),
            OP_VARIABLE if n >= 4 && w[3] == STORAGE_OUTPUT => outputs.push(w[2]),
            _ => {}
        }
        i += n;
    }
    u.writes_sample_mask = masks.iter().any(|m| outputs.contains(m));
    u
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_scan_finds_interlock_and_sample_mask_output() {
        // Header, OpCapability PixelInterlock, OpDecorate %7 BuiltIn SampleMask,
        // OpVariable %ptr %7 Output, OpDecorate %9 BuiltIn SampleMask, OpVariable %ptr %9 Input.
        let w = [0x0723_0203, 0x10600, 0, 20, 0, (2 << 16) | 17, 5378, (4 << 16) | 71, 7, 11, 20, (4 << 16) | 59, 6, 7, 3, (4 << 16) | 71, 9, 11, 20, (4 << 16) | 59, 6, 9, 1];
        assert_eq!(spirv_uses(&w), SpirvUses { interlock: true, writes_sample_mask: true, subgroups: false });
        // Only the input sample mask (SV_Coverage read).
        let w2: Vec<u32> = w[..5].iter().chain(&w[15..]).copied().collect();
        assert_eq!(spirv_uses(&w2), SpirvUses::default());
    }

    #[test]
    fn vertex_and_index_binds_only_when_changed() {
        use ash::vk::Handle;
        let (a, b) = (vk::Buffer::from_raw(1), vk::Buffer::from_raw(2));
        let mut d = DynSet::default();
        d.start(vk::CommandBuffer::from_raw(7));
        assert!(d.vertex_changed(3, a, 0, 64, 16));
        assert!(!d.vertex_changed(3, a, 0, 64, 16));
        assert!(d.vertex_changed(3, a, 16, 64, 16), "another offset");
        assert!(d.vertex_changed(0, b, 0, 64, 16), "another slot");
        d.forget_vertex(0);
        assert!(d.vertex_changed(0, b, 0, 64, 16), "bound elsewhere in between");
        assert!(d.index_changed(a, 0, 128, vk::IndexType::UINT16));
        assert!(!d.index_changed(a, 0, 128, vk::IndexType::UINT16));
        assert!(d.index_changed(a, 0, 128, vk::IndexType::UINT32), "another type");
        d.start(vk::CommandBuffer::from_raw(8));
        assert!(d.vertex_changed(3, a, 16, 64, 16), "a new command buffer holds none");
        assert!(d.index_changed(a, 0, 128, vk::IndexType::UINT32));
    }

    /// A pipeline without dynamic strides between two draws from one buffer: the strides are the
    /// pipeline's from then on, so the next pipeline with dynamic strides binds every slot again
    /// (vkd3d-proton command.c:7683-7688). The index buffer is no dynamic state: it stays.
    #[test]
    fn a_pipeline_without_dynamic_strides_unbinds_the_vertex_slots() {
        use ash::vk::Handle;
        let (a, b) = (vk::Buffer::from_raw(1), vk::Buffer::from_raw(2));
        let mut d = DynSet::default();
        d.start(vk::CommandBuffer::from_raw(7));
        d.pipeline(true);
        assert!(d.vertex_changed(0, a, 0, 56, 8));
        assert!(d.vertex_changed(1, b, 0, 64, 16));
        assert!(d.index_changed(a, 0, 128, vk::IndexType::UINT16));
        // Another pipeline with dynamic strides: nothing to bind again.
        d.pipeline(true);
        assert!(!d.vertex_changed(0, a, 0, 56, 8));
        // A full-screen pass without vertex inputs (or a mesh draw), then the first buffer again.
        d.pipeline(false);
        d.pipeline(true);
        assert!(d.vertex_changed(0, a, 0, 56, 8), "the stride was the other pipeline's");
        assert!(d.vertex_changed(1, b, 0, 64, 16), "every slot, not only the first");
        assert!(!d.vertex_changed(0, a, 0, 56, 8));
        assert!(!d.index_changed(a, 0, 128, vk::IndexType::UINT16));
        // A new command buffer starts without a pipeline.
        d.start(vk::CommandBuffer::from_raw(8));
        d.pipeline(true);
        assert!(d.vertex_changed(0, a, 0, 56, 8));
    }

    /// The fragment shading rate (#214) is recorded by `ListState::record` for the serial `Tape` sink and
    /// the parallel `TapeData` sink alike, so one decision serves both paths (rule 7): a rate emits one op,
    /// the same rate again none, a change one more, and `None` (no VRS on the device) never any.
    #[test]
    fn the_fragment_shading_rate_records_once_per_change_with_no_serial_only_path() {
        use crate::dev::vrs::Resolved;
        use crate::tape::{Op, TapeData};
        let rate = |w, h| Resolved { extent: vk::Extent2D { width: w, height: h }, ops: [vk::FragmentShadingRateCombinerOpKHR::KEEP; 2], attach: false };
        let cb = vk::CommandBuffer::null();
        let (vp, sc) = ([vk::Viewport::default()], [vk::Rect2D::default()]);
        let run = |steps: &[Option<Resolved>]| {
            let (mut ls, mut td, mut counts) = (ListState::default(), TapeData::default(), Counts::default());
            for &v in steps {
                unsafe { ls.record(&mut td, cb, None, vk::PrimitiveTopology::TRIANGLE_LIST, false, &vp, &sc, v, &mut counts) };
            }
            td.ops.iter().filter_map(|o| if let Op::FragmentShadingRate(e, _) = o { Some((e.width, e.height)) } else { None }).collect::<Vec<_>>()
        };
        assert_eq!(run(&[Some(rate(2, 2)), Some(rate(2, 2)), Some(rate(1, 1)), Some(rate(1, 1))]), vec![(2, 2), (1, 1)]);
        assert!(run(&[None, None]).is_empty(), "a device without VRS records no command");
    }

    #[test]
    fn restart_only_on_strips_with_a_cut_value() {
        let mut g = GraphicsState::parse(&blob()).unwrap();
        assert!(g.depth_bounds, "the flag at the blob's end");
        let old = blob();
        assert!(!GraphicsState::parse(&old[..old.len() - 4]).unwrap().depth_bounds, "recordings from before the flag");
        assert!(!restart(Some(&g), vk::PrimitiveTopology::TRIANGLE_STRIP));
        g.strip_cut = 2;
        assert!(restart(Some(&g), vk::PrimitiveTopology::TRIANGLE_STRIP));
        assert!(!restart(Some(&g), vk::PrimitiveTopology::TRIANGLE_LIST));
        assert!(!restart(None, vk::PrimitiveTopology::TRIANGLE_STRIP));
        g.samples = 1;
        g.sample_mask = u32::MAX;
        assert!(!masks_samples(&g));
        g.sample_mask = 0xFFFF_FFFE;
        assert!(masks_samples(&g));
        g.samples = 4;
        g.sample_mask = 0xF;
        assert!(!masks_samples(&g));
    }

    #[test]
    fn integer_targets_do_not_blend() {
        let mut g = GraphicsState::parse(&blob()).unwrap();
        g.rt_count = 3;
        g.rt_formats[..3].copy_from_slice(&[28, 62, 10]); // RGBA8 UNORM, R8_UINT, RGBA16F
        g.blend[0].blend_enable = true;
        let (h, notes) = host_state(&g, true, true);
        assert!(h.independent_blend, "one description became a copy per target");
        assert_eq!(h.blend.map(|b| b.blend_enable)[..3], [true, false, true]);
        assert_eq!(h.blend[2], g.blend[0], "the float targets keep the title's blend");
        assert_eq!(notes.len(), 1);
        // Per-target descriptions: only the integer one changes.
        g.independent_blend = true;
        g.blend[1].blend_enable = true;
        let (h, _) = host_state(&g, true, true);
        assert_eq!(h.blend.map(|b| b.blend_enable)[..3], [true, false, false]);
        // No integer target blends: unchanged, no note.
        g.blend[1].blend_enable = false;
        let (h, notes) = host_state(&g, true, true);
        assert_eq!(h, g);
        assert!(notes.is_empty());
    }

    #[test]
    fn vertex_input_from_maps_semantics_and_auto_offsets() {
        use frame::gfx::InputElement;
        let mut g = GraphicsState::parse(&blob()).unwrap();
        assert_eq!(vertex_input_from(&g, None).0.len(), 0);
        g.inputs = vec![
            InputElement { name: "POSITION".into(), semantic_index: 0, format: 6, slot: 0, offset: u32::MAX, class: 0, step_rate: 0 },
            InputElement { name: "UNUSED".into(), semantic_index: 0, format: 16, slot: 0, offset: u32::MAX, class: 0, step_rate: 0 },
            InputElement { name: "INSTANCE".into(), semantic_index: 1, format: 2, slot: 1, offset: 4, class: 1, step_rate: 2 },
        ];
        // Missing signature flags a diagnostic.
        assert_eq!(vertex_input_from(&g, None).3.len(), 1);
        let sig = vec![
            ("position".into(), 0, 2, 0),
            ("instance".into(), 1, 5, 0),
            ("sv_vertexid".into(), 0, 9, 1),
        ];
        let (binds, attrs, vb_floats, fails) = vertex_input_from(&g, Some(&sig));
        assert_eq!(binds.len(), 2);
        assert_eq!(binds[0].binding, 0);
        assert_eq!(binds[0].input_rate, vk::VertexInputRate::VERTEX);
        assert_eq!(binds[1].binding, 1);
        assert_eq!(binds[1].input_rate, vk::VertexInputRate::INSTANCE);
        assert_eq!(attrs.len(), 2);
        assert_eq!((attrs[0].location, attrs[0].offset), (2, 0));
        assert_eq!((attrs[1].location, attrs[1].offset), (5, 4));
        assert_eq!(vb_floats, 0b111); // POSITION is 3 floats at offset 0
        assert_eq!(fails.len(), 1); // instance step_rate > 1 note

        // D3D12_APPEND_ALIGNED_ELEMENT aligns 4-byte+ attributes after 1/2-byte attributes.
        g.inputs = vec![
            InputElement { name: "POSITION".into(), semantic_index: 0, format: 49, slot: 0, offset: u32::MAX, class: 0, step_rate: 0 }, // R8G8_UNORM (2B) -> 0
            InputElement { name: "INSTANCE".into(), semantic_index: 1, format: 16, slot: 0, offset: u32::MAX, class: 0, step_rate: 0 }, // R32G32_FLOAT (8B) -> aligned to 4
        ];
        let (_binds, attrs, _vb_floats, fails) = vertex_input_from(&g, Some(&sig));
        assert!(fails.is_empty());
        assert_eq!((attrs[0].offset, attrs[1].offset), (0, 4));
    }

    /// A graphics-state blob with no input elements, in the PE side's layout.
    pub fn blob() -> Vec<u8> {
        let mut b = vec![0u8; 328 + 4 + 44 + 52];
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&[0u8; 4 + 4 + 36 + 4 + 8]);
        b.extend_from_slice(&1u32.to_le_bytes());
        b
    }
}

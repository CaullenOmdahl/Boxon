//! Pipeline graphics state and descriptor-read metadata for title pipelines.
//!
//! Uses pure-Rust `#[repr(C)]` ABI mirrors of D3D12 subobject descriptors
//! (`GraphicsState::to_bytes` matches `frame::gfx::GraphicsState::parse`),
//! without any host D3D12 runtime or Direct3D12 crate types.

use std::ffi::{CStr, CString};
use std::mem::{offset_of, size_of};
use std::sync::Arc;

use super::{Shader, Translated};

const D3D12_APPEND_ALIGNED_ELEMENT: u32 = 0xffff_ffff;
#[cfg(test)]
const D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA: i32 = 0;
const D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA: i32 = 1;

const D3D12_BLEND_ZERO: i32 = 1;
const D3D12_BLEND_ONE: i32 = 2;
const D3D12_BLEND_OP_ADD: i32 = 1;
const D3D12_LOGIC_OP_NOOP: i32 = 4;
const D3D12_COLOR_WRITE_ENABLE_ALL: u8 = 0xf;

const D3D12_FILL_MODE_SOLID: i32 = 3;
const D3D12_CULL_MODE_BACK: i32 = 3;

const D3D12_DEPTH_WRITE_MASK_ALL: i32 = 1;
const D3D12_COMPARISON_FUNC_LESS: i32 = 2;
const D3D12_COMPARISON_FUNC_ALWAYS: i32 = 8;
const D3D12_STENCIL_OP_KEEP: i32 = 1;

const DXGI_FORMAT_UNKNOWN: u32 = 0;

/// `D3D12_RENDER_TARGET_BLEND_DESC` (40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RenderTargetBlendDesc {
    blend_enable: i32,
    logic_op_enable: i32,
    src_blend: i32,
    dest_blend: i32,
    blend_op: i32,
    src_blend_alpha: i32,
    dest_blend_alpha: i32,
    blend_op_alpha: i32,
    logic_op: i32,
    render_target_write_mask: u8,
}

/// `D3D12_BLEND_DESC` (328 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BlendDesc {
    alpha_to_coverage_enable: i32,
    independent_blend_enable: i32,
    render_target: [RenderTargetBlendDesc; 8],
}

/// `D3D12_RASTERIZER_DESC` (44 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RasterizerDesc {
    fill_mode: i32,
    cull_mode: i32,
    front_counter_clockwise: i32,
    depth_bias: i32,
    depth_bias_clamp: f32,
    slope_scaled_depth_bias: f32,
    depth_clip_enable: i32,
    multisample_enable: i32,
    antialiased_line_enable: i32,
    forced_sample_count: u32,
    conservative_raster: i32,
}

/// `D3D12_DEPTH_STENCILOP_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DepthStencilOpDesc {
    stencil_fail_op: i32,
    stencil_depth_fail_op: i32,
    stencil_pass_op: i32,
    stencil_func: i32,
}

/// `D3D12_DEPTH_STENCIL_DESC` (52 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DepthStencilDesc {
    depth_enable: i32,
    depth_write_mask: i32,
    depth_func: i32,
    stencil_enable: i32,
    stencil_read_mask: u8,
    stencil_write_mask: u8,
    front_face: DepthStencilOpDesc,
    back_face: DepthStencilOpDesc,
}

/// `D3D12_DEPTH_STENCIL_DESC1` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct DepthStencilDesc1 {
    depth_enable: i32,
    depth_write_mask: i32,
    depth_func: i32,
    stencil_enable: i32,
    stencil_read_mask: u8,
    stencil_write_mask: u8,
    front_face: DepthStencilOpDesc,
    back_face: DepthStencilOpDesc,
    depth_bounds_test_enable: i32,
}

/// `D3D12_INPUT_ELEMENT_DESC` (32 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct InputElementDesc {
    semantic_name: *const u8,
    semantic_index: u32,
    format: u32,
    input_slot: u32,
    aligned_byte_offset: u32,
    input_slot_class: i32,
    instance_data_step_rate: u32,
}

// SAFETY: `semantic_name` points into `GraphicsState::names` (immutable CStrings) or is null.
unsafe impl Send for InputElementDesc {}
// SAFETY: as for `Send` above: the pointee is immutable.
unsafe impl Sync for InputElementDesc {}

/// `D3D12_INPUT_LAYOUT_DESC` (16 bytes on 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
struct InputLayoutDesc {
    elements: *const InputElementDesc,
    num_elements: u32,
}

/// `D3D12_RT_FORMAT_ARRAY` (36 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RtFormatArray {
    pub(crate) rt_formats: [u32; 8],
    pub(crate) num_render_targets: u32,
}

/// `DXGI_SAMPLE_DESC` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SampleDesc {
    count: u32,
    quality: u32,
}

const _: () = {
    assert!(size_of::<RenderTargetBlendDesc>() == 40);
    assert!(size_of::<BlendDesc>() == 328);
    assert!(size_of::<RasterizerDesc>() == 44);
    assert!(size_of::<DepthStencilOpDesc>() == 16);
    assert!(size_of::<DepthStencilDesc>() == 52);
    assert!(size_of::<DepthStencilDesc1>() == 56);
    assert!(size_of::<InputElementDesc>() == 32);
    assert!(offset_of!(InputElementDesc, semantic_index) == 8);
    assert!(offset_of!(InputElementDesc, aligned_byte_offset) == 20);
    assert!(size_of::<InputLayoutDesc>() == 16);
    assert!(size_of::<RtFormatArray>() == 36);
    assert!(size_of::<SampleDesc>() == 8);
    // #281: the structs `to_bytes` copies whole carry no padding (their fields add up to their size),
    // so only `RenderTargetBlendDesc` (3 bytes after the write mask) and `DepthStencilDesc` (2 bytes
    // after the stencil masks) need `put_blend` / `put_depth` to write their padding as zero.
    assert!(size_of::<RasterizerDesc>() == 11 * 4);
    assert!(size_of::<DepthStencilOpDesc>() == 4 * 4);
    assert!(size_of::<InputElementDesc>() == 8 + 6 * 4);
    assert!(size_of::<RtFormatArray>() == 9 * 4);
    assert!(size_of::<SampleDesc>() == 2 * 4);
    assert!(offset_of!(RenderTargetBlendDesc, render_target_write_mask) == 9 * 4);
    assert!(offset_of!(DepthStencilDesc, stencil_write_mask) == 4 * 4 + 1);
    assert!(offset_of!(DepthStencilDesc, front_face) == 5 * 4);
};

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    pub(super) blend: BlendDesc,
    pub(super) sample_mask: u32,
    pub(super) rasterizer: RasterizerDesc,
    pub(super) depth: DepthStencilDesc,
    pub(super) depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    pub(super) inputs: Vec<InputElementDesc>,
    pub(super) names: Vec<CString>,
    pub(super) strip_cut: i32,
    pub(crate) topology: i32,
    pub(crate) targets: RtFormatArray,
    pub(super) depth_format: u32,
    pub(super) samples: SampleDesc,
    /// The title's own target and depth formats, before `pc_format` and `target_format`:
    /// vkback makes its images in these, so its pipelines take them (`to_bytes`, `frame::gfx`).
    pub(super) title_targets: RtFormatArray,
    pub(super) title_depth_format: u32,
}

/// A plain `#[repr(C)]` value's bytes (the recorder's pipeline events).
#[cfg(feature = "vklive")]
fn put_pod<T: Copy>(out: &mut Vec<u8>, value: &T) {
    // SAFETY: a plain value's own bytes.
    out.extend_from_slice(unsafe {
        std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>())
    });
}

/// A `D3D12_BLEND_DESC` as its 328 wire bytes, field by field. The three bytes after each target's
/// write mask are the guest struct's padding (uninitialised memory), so they are written as zero:
/// two states that differ only there must serialize, and hash, alike (#281).
#[cfg(feature = "vklive")]
fn put_blend(out: &mut Vec<u8>, b: &BlendDesc) {
    let start = out.len();
    put_pod(out, &b.alpha_to_coverage_enable);
    put_pod(out, &b.independent_blend_enable);
    for t in &b.render_target {
        for v in [
            t.blend_enable, t.logic_op_enable, t.src_blend, t.dest_blend, t.blend_op,
            t.src_blend_alpha, t.dest_blend_alpha, t.blend_op_alpha, t.logic_op,
        ] {
            put_pod(out, &v);
        }
        out.push(t.render_target_write_mask);
        out.extend_from_slice(&[0; size_of::<RenderTargetBlendDesc>() - offset_of!(RenderTargetBlendDesc, render_target_write_mask) - 1]);
    }
    debug_assert_eq!(out.len() - start, size_of::<BlendDesc>());
}

/// A `D3D12_DEPTH_STENCIL_DESC` as its 52 wire bytes, field by field; the two bytes after the stencil
/// masks (guest padding) are written as zero (#281).
#[cfg(feature = "vklive")]
fn put_depth(out: &mut Vec<u8>, d: &DepthStencilDesc) {
    let start = out.len();
    for v in [d.depth_enable, d.depth_write_mask, d.depth_func, d.stencil_enable] {
        put_pod(out, &v);
    }
    out.push(d.stencil_read_mask);
    out.push(d.stencil_write_mask);
    out.extend_from_slice(&[0; offset_of!(DepthStencilDesc, front_face) - offset_of!(DepthStencilDesc, stencil_write_mask) - 1]);
    put_pod(out, &d.front_face);
    put_pod(out, &d.back_face);
    debug_assert_eq!(out.len() - start, size_of::<DepthStencilDesc>());
}

#[cfg(feature = "vklive")]
impl GraphicsState {
    /// The state as bytes (`crate::record`'s CreatePipeline, read by vkback's
    /// `frame::gfx`): input element names as text, `depth_bounds` as a u32, then the title's own
    /// target and depth formats (`title_targets`, `title_depth_format`) at the end. Struct padding is
    /// always written as zero (`put_blend`, `put_depth`, #281), so equal states have equal bytes.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        put_blend(&mut out, &self.blend);
        put_pod(&mut out, &self.sample_mask);
        put_pod(&mut out, &self.rasterizer);
        put_depth(&mut out, &self.depth);
        put_pod(&mut out, &(self.inputs.len() as u32));
        for input in &self.inputs {
            // SAFETY: the name points into `names`, which this state holds.
            let name = unsafe { CStr::from_ptr(input.semantic_name.cast()) }.to_bytes();
            put_pod(&mut out, &(name.len() as u32));
            out.extend_from_slice(name);
            let mut plain = *input;
            plain.semantic_name = std::ptr::null();
            put_pod(&mut out, &plain);
        }
        put_pod(&mut out, &self.strip_cut);
        put_pod(&mut out, &self.topology);
        put_pod(&mut out, &self.targets);
        put_pod(&mut out, &self.depth_format);
        put_pod(&mut out, &self.samples);
        put_pod(&mut out, &u32::from(self.depth_bounds));
        put_pod(&mut out, &self.title_targets);
        put_pod(&mut out, &self.title_depth_format);
        out
    }
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = RenderTargetBlendDesc {
            src_blend: D3D12_BLEND_ONE,
            dest_blend: D3D12_BLEND_ZERO,
            blend_op: D3D12_BLEND_OP_ADD,
            src_blend_alpha: D3D12_BLEND_ONE,
            dest_blend_alpha: D3D12_BLEND_ZERO,
            blend_op_alpha: D3D12_BLEND_OP_ADD,
            logic_op: D3D12_LOGIC_OP_NOOP,
            render_target_write_mask: D3D12_COLOR_WRITE_ENABLE_ALL,
            ..Default::default()
        };
        let keep = DepthStencilOpDesc {
            stencil_fail_op: D3D12_STENCIL_OP_KEEP,
            stencil_depth_fail_op: D3D12_STENCIL_OP_KEEP,
            stencil_pass_op: D3D12_STENCIL_OP_KEEP,
            stencil_func: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: BlendDesc {
                render_target: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc {
                fill_mode: D3D12_FILL_MODE_SOLID,
                cull_mode: D3D12_CULL_MODE_BACK,
                depth_clip_enable: 1,
                ..Default::default()
            },
            depth: DepthStencilDesc {
                depth_enable: 1,
                depth_write_mask: D3D12_DEPTH_WRITE_MASK_ALL,
                depth_func: D3D12_COMPARISON_FUNC_LESS,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0xff,
                front_face: keep,
                back_face: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: 0,
            topology: 0,
            targets: RtFormatArray::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: SampleDesc {
                count: 1,
                quality: 0,
            },
            title_targets: RtFormatArray::default(),
            title_depth_format: DXGI_FORMAT_UNKNOWN,
        }
    }
}

impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<BlendDesc>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<RasterizerDesc>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<DepthStencilDesc>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<DepthStencilDesc1>().read_unaligned();
                    self.depth_bounds = d.depth_bounds_test_enable != 0;
                    self.depth = DepthStencilDesc {
                        depth_enable: d.depth_enable,
                        depth_write_mask: d.depth_write_mask,
                        depth_func: d.depth_func,
                        stencil_enable: d.stencil_enable,
                        stencil_read_mask: d.stencil_read_mask,
                        stencil_write_mask: d.stencil_write_mask,
                        front_face: d.front_face,
                        back_face: d.back_face,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<InputLayoutDesc>().read_unaligned();
                    if layout.elements.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.elements,
                        layout.num_elements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.semantic_name.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| InputElementDesc {
                            semantic_name: name.as_ptr().cast(),
                            format: crate::resource::pc_format(e.format),
                            ..*e
                        })
                        .collect();
                }
                13 => self.strip_cut = data.cast::<i32>().read_unaligned(),
                14 => self.topology = data.cast::<i32>().read_unaligned(),
                15 => {
                    self.targets = data.cast::<RtFormatArray>().read_unaligned();
                    self.title_targets = self.targets;
                    for f in &mut self.targets.rt_formats {
                        *f = crate::resource::pc_format(*f);
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.title_depth_format = f;
                    self.depth_format = crate::resource::pc_format(f);
                }
                17 => self.samples = data.cast::<SampleDesc>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.semantic_index,
                    e.format,
                    e.input_slot,
                    e.aligned_byte_offset,
                    e.input_slot_class,
                    e.instance_data_step_rate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut,
            self.topology,
            self.targets,
            self.depth_format,
            self.samples
        )
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.input_slot.min(31) as usize;
                let bytes = crate::resource::element(e.format).map_or(0, |(b, _)| b as u32);
                // An appended element starts at the next multiple of min(4, its size)
                // after the previous one, matching D3D12's element packing.
                let offset = if e.aligned_byte_offset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                        .checked_next_multiple_of(bytes.clamp(1, 4))
                        .unwrap_or(u32::MAX)
                } else {
                    e.aligned_byte_offset
                };
                next[slot] = offset.saturating_add(bytes);
                Input {
                    #[cfg(test)]
                    offset,
                    per_instance: e.input_slot_class
                        == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: whether it steps per instance (and, in tests, its aligned byte offset).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    #[cfg(test)]
    pub(crate) offset: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;

/// One stage of a pipeline: the shader, translated.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("pipelines are made from translated shaders")
    }
}

/// What the PE side keeps of a title pipeline for vkback: its translated stages, from which a
/// draw's descriptor slot reads follow (`draw::State::reads`), and what decides whether a draw
/// reads them (its kind, the rectangle stage). Nothing is made on a host device: vkback makes
/// the pipelines.
pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`boxon_vkshader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// The pipeline of vertex (or mesh) and pixel shaders with the graphics state `g`, or of
    /// one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages: Vec<&Arc<Shader>> = if let Some(cs) = compute {
            vec![cs]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => ms,
                (None, Some(vs)) => vs,
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel"));
            stages
        };
        for s in &stages {
            s.translated()?;
        }
        let bound: Vec<Stage> = stages
            .iter()
            .map(|&s| Stage { shader: s.clone() })
            .collect();
        if compute.is_some() || mesh.is_some() {
            return Some(HostPipeline {
                compute: compute.is_some(),
                mesh: mesh.is_some(),
                stages: bound,
                inputs: Vec::new(),
                rects: false,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let mut rects = false;
        if g.topology == RECTANGLES {
            // INVARIANT (#471): Validate rectangle-list GS eligibility directly from console
            // container `OSG1`/`ISG1` signatures without running full DXIL codegen on the PE side.
            let vs = &stages[0].container;
            let ps = stages.get(1).map(|s| &s.container[..]);
            match boxon_vkshader::emit::can_rect_list_gs(vs, ps) {
                Ok(()) => rects = true,
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        Some(HostPipeline {
            compute: false,
            mesh: false,
            stages: bound,
            inputs: g.elements(),
            rects,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
    const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
    const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
    const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    const DXGI_FORMAT_R32_FLOAT: u32 = 41;
    const DXGI_FORMAT_R8G8_UNORM: u32 = 49;
    const DXGI_FORMAT_R16_FLOAT: u32 = 54;
    const DXGI_FORMAT_R8_UNORM: u32 = 61;

    fn element(format: u32, offset: u32) -> InputElementDesc {
        InputElementDesc {
            semantic_name: c"TEXCOORD".as_ptr().cast(),
            semantic_index: 0,
            format,
            input_slot: 0,
            aligned_byte_offset: offset,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        }
    }

    fn offsets(inputs: &[InputElementDesc]) -> Vec<u32> {
        let state = GraphicsState {
            inputs: inputs.to_vec(),
            ..GraphicsState::default()
        };
        state.elements().iter().map(|e| e.offset).collect()
    }

    /// An appended element after one of 1 or 2 bytes started right after
    /// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
    /// read its vertices from the wrong bytes.
    #[test]
    fn appended_elements_are_aligned() {
        const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
        // RG8 (2 bytes) then RG32 float: 4, not 2.
        let a = [
            element(DXGI_FORMAT_R8G8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&a), [0, 4]);
        // R8 then R16 float: 2, not 1; then R8 packs right after it.
        let b = [
            element(DXGI_FORMAT_R8_UNORM, 0),
            element(DXGI_FORMAT_R16_FLOAT, APPEND),
            element(DXGI_FORMAT_R8_UNORM, APPEND),
        ];
        assert_eq!(offsets(&b), [0, 2, 4]);
        // Already aligned layouts are unchanged.
        let c = [
            element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
            element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
        ];
        assert_eq!(offsets(&c), [0, 4, 12]);
    }

    /// An explicit offset near 4 GiB overflowed the next appended offset
    /// (a panic in debug builds).
    #[test]
    fn a_huge_explicit_offset_does_not_overflow() {
        let inputs = [
            element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
            element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
        ];
        let _ = offsets(&inputs);
    }

    /// A guest subobject image: its kind, then `body`.
    #[cfg(feature = "vklive")]
    fn subobject(kind: u32, body: &[u8]) -> Vec<u8> {
        let mut v = kind.to_ne_bytes().to_vec();
        v.extend_from_slice(body);
        v
    }

    #[cfg(feature = "vklive")]
    fn bytes_of_state(depth11: Option<&[u8]>, blend8: Option<&[u8]>, depth21: Option<&[u8]>) -> Vec<u8> {
        let mut g = GraphicsState::default();
        // SAFETY: each image is a whole subobject of its kind.
        unsafe {
            if let Some(b) = blend8 {
                g.read(8, subobject(8, b).as_ptr());
            }
            if let Some(d) = depth11 {
                g.read(11, subobject(11, d).as_ptr());
            }
            if let Some(d) = depth21 {
                g.read(21, subobject(21, d).as_ptr());
            }
        }
        g.to_bytes()
    }

    /// #281: two guest depth-stencil structs that differ only in the padding after the stencil masks
    /// (`0B 05` against `00 00`) serialize to identical bytes, hence hash alike (one pipeline, not two);
    /// a difference in a real field still shows.
    #[test]
    #[cfg(feature = "vklive")]
    fn depth_stencil_padding_does_not_reach_the_state_bytes_281() {
        use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
        let mut d = vec![0u8; size_of::<DepthStencilDesc>()];
        d[0] = 1;
        d[16] = 0xff;
        d[17] = 0xfe;
        let mut dirty = d.clone();
        dirty[18] = 0x0b;
        dirty[19] = 0x05;
        let a = bytes_of_state(Some(&d), None, None);
        let b = bytes_of_state(Some(&dirty), None, None);
        assert_eq!(a, b);
        let h = BuildHasherDefault::<DefaultHasher>::default();
        assert_eq!(h.hash_one(&a), h.hash_one(&b));
        let mut real = d.clone();
        real[17] = 0x01;
        assert_ne!(bytes_of_state(Some(&real), None, None), a);
        // The wire layout `frame::gfx::GraphicsState::parse` reads is unchanged: masks at +16/+17.
        let at = 8 + 8 * 40 + 4 + 44;
        assert_eq!(a.len(), 8 + 8 * 40 + 4 + 44 + 52 + 4 + 4 + 4 + 36 + 4 + 8 + 4 + 36 + 4);
        assert_eq!((a[at + 16], a[at + 17], a[at + 18], a[at + 19]), (0xff, 0xfe, 0, 0));
        // `D3D12_DEPTH_STENCIL_DESC1` is read field by field, so its padding never leaked.
        let mut d1 = vec![0u8; size_of::<DepthStencilDesc1>()];
        d1[16] = 0xff;
        let mut d1_dirty = d1.clone();
        d1_dirty[18] = 0x7f;
        d1_dirty[19] = 0x7f;
        assert_eq!(bytes_of_state(None, None, Some(&d1)), bytes_of_state(None, None, Some(&d1_dirty)));
    }

    /// #281 (sibling audit): the three bytes after each render target's write mask are guest padding
    /// too, and are zeroed the same way.
    #[test]
    #[cfg(feature = "vklive")]
    fn blend_target_padding_does_not_reach_the_state_bytes_281() {
        let mut b = vec![0u8; size_of::<BlendDesc>()];
        for i in 0..8 {
            b[8 + 40 * i + 36] = 0xf;
        }
        let mut dirty = b.clone();
        for i in 0..8 {
            dirty[8 + 40 * i + 37..8 + 40 * i + 40].copy_from_slice(&[0xaa, 0xbb, 0xcc]);
        }
        let a = bytes_of_state(None, Some(&b), None);
        assert_eq!(a, bytes_of_state(None, Some(&dirty), None));
        let mut real = b.clone();
        real[8 + 36] = 0x3;
        assert_ne!(bytes_of_state(None, Some(&real), None), a);
        assert_eq!(&a[8 + 36..8 + 40], &[0xf, 0, 0, 0]);
    }
}

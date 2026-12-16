//! Command tapes: an Execute's command buffers recorded into Vulkan on worker threads
//! (`VKB_REC_THREADS`, rec-par; design in the learnings `perf-spikes.md` hand-off 10 and 11).
//!
//! The serial recording (`Live::run_list` and everything it calls) stays the one source of truth:
//! it decides every command, in order, as before. What changes is where the vkCmd* calls land.
//! A list's command buffer may be *virtual* (`new_cb` while taping): a handle that names a tape
//! here, not a Vulkan object. Every vkCmd* the backend records goes through [`Tape`]'s methods,
//! which call Vulkan straight away for a real command buffer and append the command, with its
//! arguments copied, to the tape for a virtual one. At the Execute's submit ([`Tape::take`]) the
//! tapes go to the worker threads, each with its own command pool, which allocate a real command
//! buffer per tape, replay the commands in order and end it. The submission thread waits for them
//! and puts the real handles in place of the virtual ones before vkQueueSubmit ([`resolve`]); so
//! the renderer never waits for the replay, and a list's driver work (RADV's command emission,
//! ~15 % of `run_list` in perf-9's p1 profile) leaves the renderer thread.
//!
//! Same commands, same command buffers, same submission order: only the thread that calls the
//! driver and the pool the buffer comes from differ. That keeps every sync, barrier and descriptor
//! decision as it is (they are made while the tape is written).
//!
//! Reference (rule 9): vkd3d-proton records each D3D12 list on its caller's thread into the
//! allocator's own VkCommandPool (libs/vkd3d/command.c:3139 `d3d12_command_allocator_init`, pool at
//! 3191); boxon-gpu-vk records each title list on the title's thread (host.rs:280 `HostList`). vkback
//! replays the title's calls at Execute, so its lists are recorded here instead: in order on the
//! renderer (decisions), then into Vulkan on a pool of threads (emission). Objects a tape names stay
//! alive until the timeline passes the serial of its submission, which comes after its replay (the
//! same rule that holds command buffers waiting on the submission thread: `bump_serial`,
//! `retire`), so a replay never sees a destroyed handle.
use crate::fx::HashMap;
use ash::vk;
use ash::vk::Handle;
use std::cell::{Cell, RefCell, UnsafeCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use umem::switches::{Kind, Switch};

/// `VKB_REC_THREADS` (rec-par, tune/ab): threads that record lists into Vulkan; 1 = the old path,
/// every command straight into Vulkan on the renderer (no tapes). Read at every list start
/// ([`Tape::new_cb`]), so changing it mid-run is safe: a command buffer is virtual or real from its
/// start to its end, and an Execute may mix both. Removal: once an ABBA shows a gain, the value 1
/// stays as the fallback for debugging (per-op mode needs real command buffers anyway).
pub static REC_THREADS: Switch = Switch::new("VKB_REC_THREADS", Kind::Num, 8);
const MAX_THREADS: usize = 12;

/// Virtual command buffers: this tag in the top 16 bits (no user-space pointer has it), the tape id
/// below. A virtual handle that reached Vulkan would fault at once rather than record silently.
const TAG: u64 = 0xF1A7_0000_0000_0000;
const TAG_MASK: u64 = 0xFFFF_0000_0000_0000;

pub fn is_virtual(cb: vk::CommandBuffer) -> bool {
    cb.as_raw() & TAG_MASK == TAG
}

fn virt(id: u64) -> vk::CommandBuffer {
    vk::CommandBuffer::from_raw(TAG | id)
}

/// The command buffers of `cbs` that are Vulkan objects (for freeing into the renderer's pool).
pub fn real(cbs: &[vk::CommandBuffer]) -> Vec<vk::CommandBuffer> {
    cbs.iter().copied().filter(|c| !is_virtual(*c)).collect()
}

/// Queue family targeted by a recorded command buffer or [`Batch`] (`#264`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueueFamilyKind {
    #[default]
    Graphics,
    Compute,
}

/// Returns `true` when `op` is legal to record into a `COMPUTE | TRANSFER`-only command pool
/// (`#264`). Any graphics-only command (render passes, draws, graphics pipeline/descriptor binds,
/// dynamic raster state, depth clears, resolves) returns `false`.
pub fn is_compute_safe_op(op: &Op) -> bool {
    match op {
        Op::MemBarrier(..)
        | Op::Barrier(..)
        | Op::MemBarrier2(..)
        | Op::Barrier2(..)
        | Op::CopyBuffer(..)
        | Op::CopyBufferToImage(..)
        | Op::CopyImageToBuffer(..)
        | Op::CopyImage(..)
        | Op::ClearColor(..)
        | Op::Push { .. }
        | Op::UpdateBuffer { .. }
        | Op::Dispatch(..)
        | Op::DispatchIndirect(..)
        | Op::FillBuffer(..)
        | Op::Timestamp2(..)
        | Op::ResetQueryPool(..)
        | Op::BeginQuery(..)
        | Op::EndQuery(..)
        | Op::BeginLabel { .. }
        | Op::EndLabel => true,
        Op::BindPipeline(bp, _)
        | Op::BindDescriptors(bp, _, _)
        | Op::BindEmbeddedSamplers(bp, _) => *bp == vk::PipelineBindPoint::COMPUTE,
        Op::ResolveImage(..)
        | Op::ClearDepth(..)
        | Op::ClearAttachments(..)
        | Op::BeginRendering(..)
        | Op::EndRendering
        | Op::BindVertexBuffer { .. }
        | Op::BindVertexBuffers(..)
        | Op::BindIndexBuffer(..)
        | Op::BindIndexBuffer2(..)
        | Op::Draw(..)
        | Op::DrawIndexed(..)
        | Op::DrawIndirect(..)
        | Op::DrawIndexedIndirect(..)
        | Op::DrawMesh(..)
        | Op::DrawMeshIndirect(..)
        | Op::ExecuteDgc(..)
        | Op::Viewport(..)
        | Op::Viewports(..)
        | Op::Scissor(..)
        | Op::Scissors(..)
        | Op::StencilReference(..)
        | Op::StencilWriteMask(..)
        | Op::BlendConstants(..)
        | Op::DepthBounds(..)
        | Op::DepthWriteEnable(..)
        | Op::PrimitiveTopology(..)
        | Op::PrimitiveRestartEnable(..)
        | Op::FragmentShadingRate(..) => false,
    }
}

/// Sanitizes `op` for replay onto a `COMPUTE`-only command pool (`#264`).
/// Returns `None` if `op` is illegal on a compute queue (`!is_compute_safe_op(op)`).
pub fn sanitize_op_for_compute(op: &Op) -> Option<Op> {
    if !is_compute_safe_op(op) {
        return None;
    }
    Some(match op {
        Op::MemBarrier2(m) => Op::MemBarrier2(crate::sync::sanitize_compute_memory_barrier2(*m)),
        Op::Barrier2(b) => {
            let mut out = (**b).clone();
            for m in &mut out.mem {
                *m = crate::sync::sanitize_compute_memory_barrier2(*m);
            }
            for buf in &mut out.buf {
                *buf = crate::sync::sanitize_compute_buffer_barrier2(*buf);
            }
            for img in &mut out.img {
                *img = crate::sync::sanitize_compute_image_barrier2(*img);
            }
            Op::Barrier2(Box::new(out))
        }
        Op::MemBarrier(s, d, dep, m) => {
            let ss = crate::sync::sanitize_compute_stage_legacy(*s);
            let ds = crate::sync::sanitize_compute_stage_legacy(*d);
            let mut mm = *m;
            mm.src_access_mask = crate::sync::sanitize_compute_access_legacy(mm.src_access_mask, ss);
            mm.dst_access_mask = crate::sync::sanitize_compute_access_legacy(mm.dst_access_mask, ds);
            Op::MemBarrier(ss, ds, *dep, mm)
        }
        Op::Barrier(b) => {
            let mut out = (**b).clone();
            out.src = crate::sync::sanitize_compute_stage_legacy(out.src);
            out.dst = crate::sync::sanitize_compute_stage_legacy(out.dst);
            for m in &mut out.mem {
                m.src_access_mask = crate::sync::sanitize_compute_access_legacy(m.src_access_mask, out.src);
                m.dst_access_mask = crate::sync::sanitize_compute_access_legacy(m.dst_access_mask, out.dst);
            }
            for buf in &mut out.buf {
                buf.src_access_mask = crate::sync::sanitize_compute_access_legacy(buf.src_access_mask, out.src);
                buf.dst_access_mask = crate::sync::sanitize_compute_access_legacy(buf.dst_access_mask, out.dst);
            }
            for img in &mut out.img {
                img.src_access_mask = crate::sync::sanitize_compute_access_legacy(img.src_access_mask, out.src);
                img.dst_access_mask = crate::sync::sanitize_compute_access_legacy(img.dst_access_mask, out.dst);
            }
            Op::Barrier(Box::new(out))
        }
        Op::Timestamp2(s, p, q) => Op::Timestamp2(crate::sync::sanitize_compute_stage2(*s), *p, *q),
        Op::Push { layout, stages, offset, at, len } => {
            let cleaned = *stages & vk::ShaderStageFlags::COMPUTE;
            let stages = if cleaned.is_empty() { vk::ShaderStageFlags::COMPUTE } else { cleaned };
            Op::Push { layout: *layout, stages, offset: *offset, at: *at, len: *len }
        }
        other => other.clone(),
    })
}

/// The device functions a replay calls (shared with the workers).
#[derive(Clone)]
pub struct Fns {
    pub dev: ash::Device,
    pub m5: Option<ash::khr::maintenance5::Device>,
    pub mesh: ash::ext::mesh_shader::Device,
    pub dbx: ash::ext::descriptor_buffer::Device,
    pub debug_utils: Option<ash::ext::debug_utils::Device>,
    /// `vkCmdSetFragmentShadingRateKHR` when the device has `VK_KHR_fragment_shading_rate` (#214).
    pub fsr: Option<ash::khr::fragment_shading_rate::Device>,
    /// `vkCmdExecuteGeneratedCommandsEXT` dispatch when `VK_EXT_device_generated_commands` is enabled (#468).
    pub dgc: Option<Arc<crate::dgc::DgcDevice>>,
}

pub use crate::dev::vrs::VrsPass;

/// A begin_rendering's info with its attachments owned.
#[derive(Clone)]
pub struct Rendering {
    pub vrs: Option<VrsPass>,
    pub flags: vk::RenderingFlags,
    pub area: vk::Rect2D,
    pub layers: u32,
    pub view_mask: u32,
    pub colors: Vec<vk::RenderingAttachmentInfo<'static>>,
    pub depth: Option<vk::RenderingAttachmentInfo<'static>>,
    pub stencil: Option<vk::RenderingAttachmentInfo<'static>>,
}

/// Out-of-line storage for multi-element or buffer/image pipeline barriers so [`Op`] stays compact.
#[derive(Clone)]
pub struct BarrierOps {
    pub src: vk::PipelineStageFlags,
    pub dst: vk::PipelineStageFlags,
    pub dep: vk::DependencyFlags,
    pub mem: Vec<vk::MemoryBarrier<'static>>,
    pub buf: Vec<vk::BufferMemoryBarrier<'static>>,
    pub img: Vec<vk::ImageMemoryBarrier<'static>>,
}

/// Out-of-line storage for multi-element `DependencyInfo` barriers so [`Op`] stays compact.
#[derive(Clone)]
pub struct Barrier2Ops {
    pub flags: vk::DependencyFlags,
    pub mem: Vec<vk::MemoryBarrier2<'static>>,
    pub buf: Vec<vk::BufferMemoryBarrier2<'static>>,
    pub img: Vec<vk::ImageMemoryBarrier2<'static>>,
}

/// Out-of-line storage for multi-binding vertex buffer state so [`Op`] stays compact.
#[derive(Clone)]
pub struct VertexBuffersOps {
    pub first: u32,
    pub bufs: Vec<vk::Buffer>,
    pub offsets: Vec<u64>,
    pub sizes: Option<Vec<u64>>,
    pub strides: Option<Vec<u64>>,
}

/// One recorded command, its arguments owned. Push constants and buffer updates keep their bytes
/// in the tape's byte store (`at`, `len`), and single memory barriers / single viewports / single
/// scissors store inline so common draws need zero extra heap allocations (`size_of::<Op>() <= 64`).
#[derive(Clone)]
pub enum Op {
    MemBarrier(vk::PipelineStageFlags, vk::PipelineStageFlags, vk::DependencyFlags, vk::MemoryBarrier<'static>),
    Barrier(Box<BarrierOps>),
    MemBarrier2(vk::MemoryBarrier2<'static>),
    Barrier2(Box<Barrier2Ops>),
    CopyBuffer(vk::Buffer, vk::Buffer, Vec<vk::BufferCopy>),
    CopyBufferToImage(vk::Buffer, vk::Image, vk::ImageLayout, Vec<vk::BufferImageCopy>),
    CopyImageToBuffer(vk::Image, vk::ImageLayout, vk::Buffer, Vec<vk::BufferImageCopy>),
    CopyImage(vk::Image, vk::ImageLayout, vk::Image, vk::ImageLayout, Vec<vk::ImageCopy>),
    ResolveImage(vk::Image, vk::ImageLayout, vk::Image, vk::ImageLayout, Vec<vk::ImageResolve>),
    ClearColor(vk::Image, vk::ImageLayout, vk::ClearColorValue, Vec<vk::ImageSubresourceRange>),
    ClearDepth(vk::Image, vk::ImageLayout, vk::ClearDepthStencilValue, Vec<vk::ImageSubresourceRange>),
    ClearAttachments(Vec<vk::ClearAttachment>, Vec<vk::ClearRect>),
    BeginRendering(Box<Rendering>),
    EndRendering,
    Push { layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, at: u32, len: u32 },
    UpdateBuffer { buf: vk::Buffer, offset: u64, at: u32, len: u32 },
    BindPipeline(vk::PipelineBindPoint, vk::Pipeline),
    /// vkback's two descriptor buffers, their offsets for sets 0 and 1 and the embedded samplers of set 2 (`bind_descriptors`).
    BindDescriptors(vk::PipelineBindPoint, vk::PipelineLayout, [vk::DeviceAddress; 2]),
    /// Updates only set 2's embedded immutable samplers when sets 0 & 1 and descriptor buffer bases
    /// are already bound for this bind point in the current command buffer.
    BindEmbeddedSamplers(vk::PipelineBindPoint, vk::PipelineLayout),
    BindVertexBuffer { first: u32, buf: vk::Buffer, offset: u64, size: Option<u64>, stride: Option<u64> },
    BindVertexBuffers(Box<VertexBuffersOps>),
    BindIndexBuffer(vk::Buffer, u64, vk::IndexType),
    BindIndexBuffer2(vk::Buffer, u64, u64, vk::IndexType),
    Draw(u32, u32, u32, u32),
    DrawIndexed(u32, u32, u32, i32, u32),
    DrawIndirect(vk::Buffer, u64, u32, u32),
    DrawIndexedIndirect(vk::Buffer, u64, u32, u32),
    DrawMesh(u32, u32, u32),
    DrawMeshIndirect(vk::Buffer, u64, u32, u32),
    /// `vkCmdExecuteGeneratedCommandsEXT` (`#468`, implicit preprocess, boxed so `size_of::<Op>() <= 64`).
    ExecuteDgc(Box<crate::dgc::DgcOp>),
    Dispatch(u32, u32, u32),
    DispatchIndirect(vk::Buffer, u64),
    FillBuffer(vk::Buffer, u64, u64, u32),
    Timestamp2(vk::PipelineStageFlags2, vk::QueryPool, u32),
    ResetQueryPool(vk::QueryPool, u32, u32),
    BeginQuery(vk::QueryPool, u32, vk::QueryControlFlags),
    EndQuery(vk::QueryPool, u32),
    Viewport(vk::Viewport),
    Viewports(Vec<vk::Viewport>),
    Scissor(vk::Rect2D),
    Scissors(Vec<vk::Rect2D>),
    StencilReference(vk::StencilFaceFlags, u32),
    StencilWriteMask(vk::StencilFaceFlags, u32),
    BlendConstants([f32; 4]),
    DepthBounds(f32, f32),
    DepthWriteEnable(bool),
    PrimitiveTopology(vk::PrimitiveTopology),
    PrimitiveRestartEnable(bool),
    /// `vkCmdSetFragmentShadingRateKHR` (#214): only taped on a device with the extension.
    FragmentShadingRate(vk::Extent2D, [vk::FragmentShadingRateCombinerOpKHR; 2]),
    BeginLabel { at: u32, len: u32, color: [f32; 4] },
    EndLabel,
}

const _: () = assert!(std::mem::size_of::<Op>() <= 64);

/// A command buffer's recorded commands.
#[derive(Default)]
pub struct TapeData {
    pub ops: Vec<Op>,
    pub bytes: Vec<u8>,
}

// SAFETY: the only pointers in an `Op` are the Vulkan structs' `p_next` (checked null when
// recorded, `own`) and handles; nothing points into renderer memory.
unsafe impl Send for TapeData {}

/// Copies a Vulkan struct whose only borrow is its `p_next` chain into a `'static` one.
macro_rules! own {
    ($t:ident, $x:expr) => {{
        let x = $x;
        assert!(x.p_next.is_null(), concat!("tape: ", stringify!($t), " with a p_next chain"));
        // SAFETY: the lifetime only bounds `p_next`, which is null.
        unsafe { std::mem::transmute::<vk::$t<'_>, vk::$t<'static>>(*x) }
    }};
}

/// Copies a slice of such structs (see `own!`).
macro_rules! own_all {
    ($t:ident, $s:expr) => {
        $s.iter().map(|x| own!($t, x)).collect::<Vec<_>>()
    };
}

impl TapeData {
    #[inline]
    pub fn push(&mut self, op: Op) {
        self.ops.push(op);
    }

    #[inline]
    pub fn push_bytes(&mut self, bytes: &[u8], op: impl FnOnce(u32, u32) -> Op) {
        let at = self.bytes.len() as u32;
        self.bytes.extend_from_slice(bytes);
        self.ops.push(op(at, bytes.len() as u32));
    }

    #[inline]
    pub fn mem_barrier2(&mut self, m: vk::MemoryBarrier2<'_>) {
        self.ops.push(Op::MemBarrier2(own!(MemoryBarrier2, &m)));
    }
    /// Records one or more `VkImageMemoryBarrier2` layout transitions (`#313`).
    pub fn img_barriers2(&mut self, img: &[vk::ImageMemoryBarrier2<'static>]) {
        if !img.is_empty() {
            self.ops.push(Op::Barrier2(Box::new(Barrier2Ops {
                flags: vk::DependencyFlags::empty(),
                mem: Vec::new(),
                buf: Vec::new(),
                img: img.to_vec(),
            })));
        }
    }

    pub fn begin_rendering(&mut self, ri: &vk::RenderingInfo<'_>) {
        self.begin_rendering_vrs(ri, None);
    }

    /// `begin_rendering` with the pass's shading-rate attachment (#214).
    pub fn begin_rendering_vrs(&mut self, ri: &vk::RenderingInfo<'_>, vrs: Option<VrsPass>) {
        assert!(ri.p_next.is_null(), "tape: RenderingInfo with a p_next chain");
        let colors: &[vk::RenderingAttachmentInfo] = if ri.color_attachment_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(ri.p_color_attachments, ri.color_attachment_count as usize) }
        };
        let one = |p: *const vk::RenderingAttachmentInfo| unsafe { p.as_ref() }.map(|x| own!(RenderingAttachmentInfo, x));
        self.ops.push(Op::BeginRendering(Box::new(Rendering {
            vrs,
            flags: ri.flags,
            area: ri.render_area,
            layers: ri.layer_count,
            view_mask: ri.view_mask,
            colors: own_all!(RenderingAttachmentInfo, colors),
            depth: one(ri.p_depth_attachment),
            stencil: one(ri.p_stencil_attachment),
        })));
    }
}

/// The tapes of the command buffers not handed over yet (no Vulkan: unit-testable).
#[derive(Default)]
pub struct Store {
    next: Cell<u64>,
    tapes: RefCell<HashMap<u64, TapeData>>,
    /// Since the last report: command buffers taped, commands, commands for a tape that was gone
    /// (dropped: a bug, counted).
    pub stats: Cell<[u64; 3]>,
}

impl Store {
    fn count(&self, i: usize, n: u64) {
        let mut s = self.stats.get();
        s[i] += n;
        self.stats.set(s);
    }

    /// A new virtual command buffer with an empty tape.
    pub fn open(&self) -> vk::CommandBuffer {
        let id = self.next.get() + 1;
        self.next.set(id);
        self.tapes.borrow_mut().insert(id, TapeData::default());
        self.count(0, 1);
        virt(id)
    }

    /// Adopts an already-recorded `TapeData` as a new virtual command buffer.
    pub fn adopt(&self, data: TapeData) -> vk::CommandBuffer {
        let id = self.next.get() + 1;
        self.next.set(id);
        let n_ops = data.ops.len() as u64;
        self.tapes.borrow_mut().insert(id, data);
        self.count(0, 1);
        self.count(1, n_ops);
        virt(id)
    }

    /// Synthetic virtual handle for worker-local dynamic-state tracking before `adopt`.
    #[inline]
    pub fn local_virt(local_id: u64) -> vk::CommandBuffer {
        virt(local_id)
    }

    #[inline]
    pub fn push(&self, cb: vk::CommandBuffer, op: Op) {
        match self.tapes.borrow_mut().get_mut(&(cb.as_raw() & !TAG_MASK)) {
            Some(t) => t.ops.push(op),
            None => self.count(2, 1),
        }
        self.count(1, 1);
    }

    pub fn push_bytes(&self, cb: vk::CommandBuffer, bytes: &[u8], op: impl FnOnce(u32, u32) -> Op) {
        match self.tapes.borrow_mut().get_mut(&(cb.as_raw() & !TAG_MASK)) {
            Some(t) => {
                let at = t.bytes.len() as u32;
                t.bytes.extend_from_slice(bytes);
                t.ops.push(op(at, bytes.len() as u32));
            }
            None => self.count(2, 1),
        }
        self.count(1, 1);
    }

    /// The tapes of the virtual command buffers in `cbs` as one batch for submission `serial`; None
    /// when `cbs` has none.
    pub fn batch(&self, cbs: &[vk::CommandBuffer], serial: u64) -> Option<Batch> {
        self.batch_for(cbs, serial, vk::Semaphore::null(), QueueFamilyKind::Graphics)
    }

    /// Like [`Self::batch`], tagging the batch with its target [`QueueFamilyKind`] and retirement
    /// `timeline` (`#264`).
    pub fn batch_for(
        &self,
        cbs: &[vk::CommandBuffer],
        serial: u64,
        timeline: vk::Semaphore,
        kind: QueueFamilyKind,
    ) -> Option<Batch> {
        let mut ids = vec![];
        let mut data = vec![];
        let mut t = self.tapes.borrow_mut();
        for &cb in cbs.iter().filter(|c| is_virtual(**c)) {
            let id = cb.as_raw() & !TAG_MASK;
            // A tape that is gone was counted at its commands; its command buffer is left out (`resolve`).
            data.push(UnsafeCell::new(t.remove(&id)));
            ids.push(id);
        }
        if ids.is_empty() {
            return None;
        }
        let n = ids.len();
        let mut order: Vec<(u64, usize)> = ids.iter().copied().zip(0..).collect();
        order.sort_unstable();
        Some(Batch {
            order,
            tapes: data,
            out: (0..n).map(|_| AtomicU64::new(0)).collect(),
            next: AtomicUsize::new(0),
            rem: AtomicUsize::new(n),
            waiters: AtomicUsize::new(0),
            left: Mutex::new(()),
            cv: Condvar::new(),
            serial,
            timeline,
            kind,
        })
    }

    /// Returns `true` when every command buffer in `cbs` is virtual and every recorded [`Op`] in
    /// its tape satisfies [`is_compute_safe_op`] (`#264`).
    pub fn all_compute_safe(&self, cbs: &[vk::CommandBuffer]) -> bool {
        if cbs.is_empty() || !cbs.iter().all(|c| is_virtual(*c)) {
            return false;
        }
        let t = self.tapes.borrow();
        cbs.iter().all(|c| {
            let id = c.as_raw() & !TAG_MASK;
            t.get(&id).is_some_and(|td| td.ops.iter().all(is_compute_safe_op))
        })
    }

    pub fn clear(&self) {
        self.tapes.borrow_mut().clear();
    }

    #[cfg(test)]
    pub fn ops_of(&self, cb: vk::CommandBuffer) -> Vec<Op> {
        self.tapes.borrow().get(&(cb.as_raw() & !TAG_MASK)).map(|t| t.ops.clone()).unwrap_or_default()
    }
}

#[derive(Default)]
struct QueueInner {
    batches: VecDeque<(Arc<Batch>, usize)>,
    waiting: usize,
    closed: bool,
}

/// Shared work-stealing dispatch queue across all `vkback-rec` workers (#199).
#[derive(Default)]
struct TapeQueue {
    inner: Mutex<QueueInner>,
    cv: Condvar,
}

impl TapeQueue {
    /// Pushes `batch` (carrying `n` tapes) and wakes at most `n.min(waiting)` idle workers.
    fn push(&self, batch: Arc<Batch>, n: usize) {
        let (wake_all, wake_n) = {
            let mut g = umem::lockwait::lock(&self.inner).unwrap_or_else(|p| p.into_inner());
            g.batches.push_back((batch, 0));
            let need = n.min(g.waiting);
            (need >= g.waiting && need > 1, need)
        };
        if wake_all {
            self.cv.notify_all();
        } else {
            for _ in 0..wake_n {
                self.cv.notify_one();
            }
        }
    }

    /// Blocks until either an exclusive `(batch, index)` pair is available or the queue is closed.
    fn pop(&self) -> Option<(Arc<Batch>, usize)> {
        let mut g = umem::lockwait::lock(&self.inner).unwrap_or_else(|p| p.into_inner());
        while g.batches.is_empty() && !g.closed {
            g.waiting += 1;
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
            g.waiting -= 1;
        }
        let front = g.batches.front_mut()?;
        let i = front.1;
        front.1 += 1;
        if front.1 >= front.0.tapes.len() {
            Some((g.batches.pop_front().unwrap().0, i))
        } else {
            Some((front.0.clone(), i))
        }
    }

    /// Signals all workers to drain remaining batches and exit.
    fn close(&self) {
        let mut g = umem::lockwait::lock(&self.inner).unwrap_or_else(|p| p.into_inner());
        g.closed = true;
        drop(g);
        self.cv.notify_all();
    }
}

/// The renderer's side: virtual command buffers, their tapes, the workers.
pub struct Tape {
    pub f: Arc<Fns>,
    /// The renderer's command pool (real graphics command buffers).
    pool: vk::CommandPool,
    family: u32,
    /// Optional renderer command pool + queue family for title async compute lists (`#264`).
    compute_pool: Option<vk::CommandPool>,
    compute_family: Option<u32>,
    pub store: Store,
    /// Whether the current list's command buffers are virtual (set at its start, `taping`).
    pub list_taping: Cell<bool>,
    queue: Arc<TapeQueue>,
    workers: RefCell<Vec<std::thread::JoinHandle<()>>>,
    /// Replays on the renderer when no worker thread could be started (deliberate fallback).
    fallback: RefCell<Option<WorkerState>>,
    /// Compute-family fallback pool when no worker thread could be started (`#264`).
    fallback_comp: RefCell<Option<WorkerState>>,
    /// Batches handed to the workers whose command buffers are not submitted yet (`flush_held`).
    pub pending: RefCell<Vec<Arc<Batch>>>,
    /// Command buffers whose replay failed (submitted without them), since the last ask.
    failed: Arc<AtomicU64>,
    /// The life of every real command buffer of the renderer's graphics pool (`cbpool.rs`).
    pub ledger: crate::cbpool::Ledger,
    /// The life of every real command buffer of the renderer's compute pool (`#264`).
    /// Kept separate from `ledger` so graphics and compute command buffers can never cross-recycle.
    pub compute_ledger: crate::cbpool::Ledger,
    /// Which bind points of the command buffer being recorded have descriptor buffers bound
    /// (desccheck.rs; `VulkanBackend::bind_cached` checks its cache against it).
    pub desc: crate::desccheck::Bound,
}

impl Tape {
    pub fn new(
        f: Fns,
        pool: vk::CommandPool,
        family: u32,
        compute: Option<(vk::CommandPool, u32)>,
    ) -> Tape {
        let (compute_pool, compute_family) = match compute {
            Some((p, fam)) => (Some(p), Some(fam)),
            None => (None, None),
        };
        Tape {
            f: Arc::new(f),
            pool,
            family,
            compute_pool,
            compute_family,
            store: Store::default(),
            list_taping: Cell::new(false),
            queue: Arc::new(TapeQueue::default()),
            workers: Default::default(),
            fallback: Default::default(),
            fallback_comp: Default::default(),
            pending: Default::default(),
            failed: Default::default(),
            ledger: Default::default(),
            compute_ledger: Default::default(),
            desc: Default::default(),
        }
    }

    fn push(&self, cb: vk::CommandBuffer, op: Op) {
        self.store.push(cb, op);
    }

    /// A command buffer for a list (or one of its epochs or prologues), recording: virtual when the
    /// list is taped (`list_taping`), else allocated from the renderer's pool and begun.
    pub fn new_cb(&self) -> vk::CommandBuffer {
        self.new_cb_for(QueueFamilyKind::Graphics)
    }

    /// Like [`Self::new_cb`], targeting `kind` (`Graphics` or `Compute`, `#264`).
    pub fn new_cb_for(&self, kind: QueueFamilyKind) -> vk::CommandBuffer {
        let cb = if self.list_taping.get() {
            self.store.open()
        } else {
            match (kind, self.compute_pool) {
                (QueueFamilyKind::Compute, Some(cpool)) => self.compute_ledger.alloc(&self.f.dev, cpool).unwrap(),
                _ => self.ledger.alloc(&self.f.dev, self.pool).unwrap(),
            }
        };
        self.desc.fresh(cb);
        cb
    }

    /// A real command buffer from the renderer's pool, begun (`cbpool::Ledger::alloc`: kept for reuse
    /// once the GPU is done with it).
    pub fn alloc_real(&self) -> Result<vk::CommandBuffer, String> {
        let cb = self.ledger.alloc(&self.f.dev, self.pool).map_err(|e| e.to_string())?;
        self.desc.fresh(cb);
        Ok(cb)
    }

    /// The renderer's pool (frees go through `ledger`).
    pub fn pool(&self) -> vk::CommandPool {
        self.pool
    }

    /// Whether lists started now are taped: `VKB_REC_THREADS` above 1 and the caller's conditions.
    pub fn taping(&self, allowed: bool) -> bool {
        allowed && REC_THREADS.get() > 1
    }

    /// Ends a command buffer (a virtual one ends at its replay).
    pub fn end(&self, cb: vk::CommandBuffer) {
        if !is_virtual(cb) {
            unsafe { self.f.dev.end_command_buffer(cb).unwrap() };
        }
    }

    /// Returns `true` when every command buffer in `cbs` is virtual and contains only
    /// compute-family-safe operations (`#264`).
    pub fn all_compute_safe(&self, cbs: &[vk::CommandBuffer]) -> bool {
        self.store.all_compute_safe(cbs)
    }

    /// At an Execute's submit (after `bump_serial`): hands the tapes of the virtual command buffers in
    /// `cbs` to the shared work-stealing worker pool, to be in Vulkan once `wait` returns.
    pub fn take(&self, cbs: &[vk::CommandBuffer], serial: u64, timeline: vk::Semaphore) -> Option<Arc<Batch>> {
        self.take_for(cbs, serial, timeline, QueueFamilyKind::Graphics)
    }

    /// Like [`Self::take`], recording virtual command buffers onto the pool for `kind` (`#264`).
    pub fn take_for(
        &self,
        cbs: &[vk::CommandBuffer],
        serial: u64,
        timeline: vk::Semaphore,
        kind: QueueFamilyKind,
    ) -> Option<Arc<Batch>> {
        let eff_kind = match (kind, self.compute_family) {
            (QueueFamilyKind::Compute, Some(_)) => QueueFamilyKind::Compute,
            _ => QueueFamilyKind::Graphics,
        };
        let b = Arc::new(self.store.batch_for(cbs, serial, timeline, eff_kind)?);
        let n = b.tapes.len();
        let want = (REC_THREADS.get() as usize).clamp(1, MAX_THREADS);
        let mut w = self.workers.borrow_mut();
        while w.len() < want {
            let (f, family, comp_fam, q, failed) = (
                self.f.clone(),
                self.family,
                self.compute_family,
                self.queue.clone(),
                self.failed.clone(),
            );
            let k = w.len();
            match std::thread::Builder::new()
                .name(format!("vkback-rec{k}"))
                .spawn(move || worker(&f, family, comp_fam, timeline, &q, &failed))
            {
                Ok(h) => w.push(h),
                Err(_) => break,
            }
        }
        // INVARIANT (#199): Shared work-stealing TapeQueue prevents 1..7-tape batches from pinning to
        // worker 0 while idle workers sleep, and exact wakeup counts avoid thundering-herd futex churn.
        if w.is_empty() {
            let (fb_cell, fam) = match eff_kind {
                QueueFamilyKind::Compute => (&self.fallback_comp, self.compute_family.unwrap_or(self.family)),
                QueueFamilyKind::Graphics => (&self.fallback, self.family),
            };
            let mut fb = fb_cell.borrow_mut();
            let st = fb.get_or_insert_with(|| WorkerState { pool: make_pool(&self.f.dev, fam), free: vec![], inflight: Default::default() });
            st.retire(&self.f, timeline);
            st.run(&b, &self.failed, |t, st| st.record(&self.f, timeline, eff_kind, t));
        } else {
            self.queue.push(b.clone(), n);
        }
        Some(b)
    }

    /// The profile line's part since the last one: what was taped and on how many threads.
    pub fn report(&self) -> String {
        let [cbs, ops, dropped] = self.store.stats.replace([0; 3]);
        let failed = self.failed.swap(0, Ordering::Relaxed);
        format!("taped {cbs} command buffers, {ops} commands, on {} recording threads (commands without a tape {dropped}, replays failed {failed})", self.workers.borrow().len())
    }

    /// Ends the workers (each destroys its pool); the device must be idle.
    pub fn shutdown(&self) {
        self.queue.close();
        for h in self.workers.borrow_mut().drain(..) {
            let _ = h.join();
        }
        if let Some(st) = self.fallback.borrow_mut().take() {
            unsafe { self.f.dev.destroy_command_pool(st.pool, None) };
        }
        if let Some(st) = self.fallback_comp.borrow_mut().take() {
            unsafe { self.f.dev.destroy_command_pool(st.pool, None) };
        }
    }
}

/// One Execute's tapes on their way into Vulkan.
pub struct Batch {
    /// (tape id, index) sorted by id, for `resolve`.
    order: Vec<(u64, usize)>,
    /// Each slot is exclusively claimed at most once via `TapeQueue` or `next`.
    tapes: Vec<UnsafeCell<Option<TapeData>>>,
    out: Vec<AtomicU64>,
    next: AtomicUsize,
    rem: AtomicUsize,
    waiters: AtomicUsize,
    left: Mutex<()>,
    cv: Condvar,
    serial: u64,
    timeline: vk::Semaphore,
    kind: QueueFamilyKind,
}

// SAFETY: Every `tapes[i]` slot is claimed at most once by a single thread; completion is
// published through `out[i]` (`Release`) and `rem` (`SeqCst`).
unsafe impl Sync for Batch {}

impl Batch {
    /// Claims and takes ownership of tape `i`.
    ///
    /// # Safety
    /// Caller must hold the exclusive claim on `i` for this batch.
    unsafe fn take_tape(&self, i: usize) -> Option<TapeData> {
        unsafe { (*self.tapes[i].get()).take() }
    }

    /// Publishes the replayed command buffer for slot `i` and wakes waiters only when `waiters > 0`.
    fn finish_one(&self, i: usize, cb: Option<vk::CommandBuffer>) {
        self.out[i].store(cb.map_or(0, |c| c.as_raw()), Ordering::Release);
        if self.rem.fetch_sub(1, Ordering::SeqCst) == 1 && self.waiters.load(Ordering::SeqCst) > 0 {
            let _l = umem::lockwait::lock(&self.left).unwrap_or_else(|p| p.into_inner());
            self.cv.notify_all();
        }
    }

    /// Waits until every tape is recorded into a real command buffer.
    pub fn wait(&self) {
        if self.rem.load(Ordering::Acquire) == 0 {
            return;
        }
        for _ in 0..64 {
            std::hint::spin_loop();
            if self.rem.load(Ordering::Acquire) == 0 {
                return;
            }
        }
        let mut l = umem::lockwait::lock(&self.left).unwrap_or_else(|p| p.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        while self.rem.load(Ordering::SeqCst) > 0 {
            l = self.cv.wait(l).unwrap_or_else(|p| p.into_inner());
        }
        self.waiters.fetch_sub(1, Ordering::Relaxed);
    }

    /// The real command buffer of a virtual one of this batch (after `wait`); None if it is not
    /// this batch's, Some(null) if its replay failed.
    fn real_of(&self, cb: vk::CommandBuffer) -> Option<vk::CommandBuffer> {
        let id = cb.as_raw() & !TAG_MASK;
        let i = self.order.binary_search_by_key(&id, |x| x.0).ok()?;
        Some(vk::CommandBuffer::from_raw(self.out[self.order[i].1].load(Ordering::Acquire)))
    }
}

/// Puts the real command buffers in place of the virtual ones of `batches` (waiting for each), in
/// order. A command buffer whose tape or replay failed is left out (counted in `Tape::stats` or
/// `take_failed`): its list is not drawn, the rest is submitted.
pub fn resolve(cbs: &mut Vec<vk::CommandBuffer>, batches: &[Arc<Batch>]) {
    if !cbs.iter().any(|c| is_virtual(*c)) {
        return;
    }
    for b in batches {
        b.wait();
    }
    cbs.retain_mut(|c| {
        if !is_virtual(*c) {
            return true;
        }
        match batches.iter().find_map(|b| b.real_of(*c)) {
            Some(r) if r != vk::CommandBuffer::null() => {
                *c = r;
                true
            }
            _ => false,
        }
    });
}

fn make_pool(dev: &ash::Device, family: u32) -> vk::CommandPool {
    let ci = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER | vk::CommandPoolCreateFlags::TRANSIENT);
    unsafe { dev.create_command_pool(&ci, None) }.unwrap_or(vk::CommandPool::null())
}

struct WorkerState {
    pool: vk::CommandPool,
    /// Command buffers whose submission has finished: begun again for the next tape (the pool
    /// resets them at begin).
    free: Vec<vk::CommandBuffer>,
    inflight: std::collections::VecDeque<(u64, vk::CommandBuffer)>,
}

impl WorkerState {
    fn alloc_cbs(&mut self, dev: &ash::Device, count: u32) {
        if self.pool == vk::CommandPool::null() || count == 0 {
            return;
        }
        if let Ok(cbs) = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(count)) } {
            self.free.extend(cbs);
        } else if count > 1
            && let Ok(cbs) = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)) } {
                self.free.extend(cbs);
            }
    }

    /// Replays one exclusively claimed tape `i` of `b` and signals completion before dropping `TapeData`.
    fn run_one(&mut self, b: &Batch, i: usize, failed: &AtomicU64, mut rec: impl FnMut(&TapeData, &mut Self) -> Option<vk::CommandBuffer>) {
        // SAFETY: Index `i` was exclusively claimed by this worker via `TapeQueue` or `b.next`.
        let t = unsafe { b.take_tape(i) };
        let cb = t.as_ref().and_then(|t| rec(t, self));
        if cb.is_none() {
            failed.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(cb) = cb {
            self.inflight.push_back((b.serial, cb));
        }
        // INVARIANT (#199): Publish `finish_one` (`rem` / `cv`) before dropping `TapeData` so heap
        // deallocation stays off `vkback-submit`'s wake path.
        b.finish_one(i, cb);
        drop(t);
    }

    /// Drains all remaining tapes of `b` via `b.next` (fallback/unit-test path), each via `rec`.
    fn run(&mut self, b: &Batch, failed: &AtomicU64, mut rec: impl FnMut(&TapeData, &mut Self) -> Option<vk::CommandBuffer>) {
        loop {
            let i = b.next.fetch_add(1, Ordering::Relaxed);
            if i >= b.tapes.len() {
                return;
            }
            self.run_one(b, i, failed, &mut rec);
        }
    }

    fn record(&mut self, f: &Fns, timeline: vk::Semaphore, kind: QueueFamilyKind, t: &TapeData) -> Option<vk::CommandBuffer> {
        unsafe {
            if self.free.is_empty() {
                self.retire(f, timeline);
            }
            if self.free.is_empty() {
                self.alloc_cbs(&f.dev, 8);
            }
            let cb = self.free.pop()?;
            if f.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).is_err() {
                self.free.push(cb);
                return None;
            }
            for op in &t.ops {
                match kind {
                    QueueFamilyKind::Graphics => replay(f, cb, op, &t.bytes),
                    QueueFamilyKind::Compute => {
                        let Some(sanitized) = sanitize_op_for_compute(op) else {
                            let _ = f.dev.end_command_buffer(cb);
                            self.free.push(cb);
                            return None;
                        };
                        replay(f, cb, &sanitized, &t.bytes);
                    }
                }
            }
            if f.dev.end_command_buffer(cb).is_err() {
                self.free.push(cb);
                return None;
            }
            Some(cb)
        }
    }

    /// Command buffers of submissions the GPU has finished go back to `free`.
    fn retire(&mut self, f: &Fns, timeline: vk::Semaphore) {
        if (!self.free.is_empty() && self.inflight.len() < 16) || timeline == vk::Semaphore::null() {
            return;
        }
        let done = unsafe { f.dev.get_semaphore_counter_value(timeline) }.unwrap_or(0);
        while self.inflight.front().is_some_and(|x| x.0 <= done) {
            let (_, cb) = self.inflight.pop_front().unwrap();
            self.free.push(cb);
        }
    }
}

fn worker(
    f: &Fns,
    family: u32,
    compute_family: Option<u32>,
    default_timeline: vk::Semaphore,
    q: &TapeQueue,
    failed: &AtomicU64,
) {
    ccd::pin(ccd::Group::Renderer);
    crate::submit::boost_thread_priority();
    let mut gfx = WorkerState { pool: make_pool(&f.dev, family), free: vec![], inflight: Default::default() };
    if gfx.pool != vk::CommandPool::null() {
        gfx.alloc_cbs(&f.dev, 16);
    }
    let mut comp: Option<WorkerState> = None;
    while let Some((b, i)) = q.pop() {
        let tl = if b.timeline != vk::Semaphore::null() { b.timeline } else { default_timeline };
        match (b.kind, compute_family) {
            (QueueFamilyKind::Compute, Some(cfam)) => {
                let st = comp.get_or_insert_with(|| {
                    let mut s = WorkerState { pool: make_pool(&f.dev, cfam), free: vec![], inflight: Default::default() };
                    if s.pool != vk::CommandPool::null() {
                        s.alloc_cbs(&f.dev, 8);
                    }
                    s
                });
                if st.pool == vk::CommandPool::null() {
                    st.pool = make_pool(&f.dev, cfam);
                    if st.pool != vk::CommandPool::null() {
                        st.alloc_cbs(&f.dev, 8);
                    }
                }
                if st.inflight.len() >= 64 {
                    st.retire(f, tl);
                }
                st.run_one(&b, i, failed, |t, st| st.record(f, tl, QueueFamilyKind::Compute, t));
            }
            _ => {
                if gfx.pool == vk::CommandPool::null() {
                    // No pool: every tape of the batch fails (counted), so the batch still completes.
                    gfx.pool = make_pool(&f.dev, family);
                    if gfx.pool != vk::CommandPool::null() {
                        gfx.alloc_cbs(&f.dev, 16);
                    }
                }
                if gfx.inflight.len() >= 64 {
                    gfx.retire(f, tl);
                }
                gfx.run_one(&b, i, failed, |t, st| st.record(f, tl, QueueFamilyKind::Graphics, t));
            }
        }
    }
    // The backend is going (device idle): the pools and their command buffers with them.
    if gfx.pool != vk::CommandPool::null() {
        unsafe { f.dev.destroy_command_pool(gfx.pool, None) };
    }
    if let Some(st) = comp
        && st.pool != vk::CommandPool::null()
    {
        unsafe { f.dev.destroy_command_pool(st.pool, None) };
    }
}

/// The pass's `VkRenderingFragmentShadingRateAttachmentInfoKHR`: `GENERAL` is a valid layout for it
/// (VUID-VkRenderingFragmentShadingRateAttachmentInfoKHR-imageView-06147) and the one every image of the
/// backend stays in, so no `FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR` transition is needed.
pub fn vrs_attachment_info(v: VrsPass) -> vk::RenderingFragmentShadingRateAttachmentInfoKHR<'static> {
    vk::RenderingFragmentShadingRateAttachmentInfoKHR::default().image_view(v.view).image_layout(vk::ImageLayout::GENERAL).shading_rate_attachment_texel_size(v.texel)
}

/// Records one command into a real command buffer.
///
/// # Safety
/// `cb` is recording, from a pool this thread owns; the op's handles are alive.
pub unsafe fn replay(f: &Fns, cb: vk::CommandBuffer, op: &Op, bytes: &[u8]) {
    let d = &f.dev;
    unsafe {
        match op {
            Op::MemBarrier(s, t, dep, m) => d.cmd_pipeline_barrier(cb, *s, *t, *dep, std::slice::from_ref(m), &[], &[]),
            Op::Barrier(b) => d.cmd_pipeline_barrier(cb, b.src, b.dst, b.dep, &b.mem, &b.buf, &b.img),
            Op::MemBarrier2(m) => d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(m))),
            Op::Barrier2(b) => d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().dependency_flags(b.flags).memory_barriers(&b.mem).buffer_memory_barriers(&b.buf).image_memory_barriers(&b.img)),
            Op::CopyBuffer(s, t, r) => d.cmd_copy_buffer(cb, *s, *t, r),
            Op::CopyBufferToImage(s, i, l, r) => d.cmd_copy_buffer_to_image(cb, *s, *i, *l, r),
            Op::CopyImageToBuffer(i, l, s, r) => d.cmd_copy_image_to_buffer(cb, *i, *l, *s, r),
            Op::CopyImage(s, sl, t, tl, r) => d.cmd_copy_image(cb, *s, *sl, *t, *tl, r),
            Op::ResolveImage(s, sl, t, tl, r) => d.cmd_resolve_image(cb, *s, *sl, *t, *tl, r),
            Op::ClearColor(i, l, c, r) => d.cmd_clear_color_image(cb, *i, *l, c, r),
            Op::ClearDepth(i, l, c, r) => d.cmd_clear_depth_stencil_image(cb, *i, *l, c, r),
            Op::ClearAttachments(a, r) => d.cmd_clear_attachments(cb, a, r),
            Op::BeginRendering(r) => {
                let mut ri = vk::RenderingInfo::default().flags(r.flags).render_area(r.area).layer_count(r.layers).view_mask(r.view_mask).color_attachments(&r.colors);
                if let Some(x) = r.depth.as_ref() {
                    ri = ri.depth_attachment(x);
                }
                if let Some(x) = r.stencil.as_ref() {
                    ri = ri.stencil_attachment(x);
                }
                let mut fsr = r.vrs.map(vrs_attachment_info);
                if let Some(x) = fsr.as_mut() {
                    ri = ri.push_next(x);
                }
                d.cmd_begin_rendering(cb, &ri)
            }
            Op::EndRendering => d.cmd_end_rendering(cb),
            Op::Push { layout, stages, offset, at, len } => d.cmd_push_constants(cb, *layout, *stages, *offset, &bytes[*at as usize..(*at + *len) as usize]),
            Op::UpdateBuffer { buf, offset, at, len } => d.cmd_update_buffer(cb, *buf, *offset, &bytes[*at as usize..(*at + *len) as usize]),
            Op::BindPipeline(bp, p) => d.cmd_bind_pipeline(cb, *bp, *p),
            Op::BindDescriptors(bp, layout, a) => {
                crate::desccheck::check_bind(*a);
                let infos = [
                    vk::DescriptorBufferBindingInfoEXT::default().address(a[0]).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
                    vk::DescriptorBufferBindingInfoEXT::default().address(a[1]).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
                ];
                f.dbx.cmd_bind_descriptor_buffers(cb, &infos);
                f.dbx.cmd_set_descriptor_buffer_offsets(cb, *bp, *layout, 0, &[0, 1], &[0, 0]);
                f.dbx.cmd_bind_descriptor_buffer_embedded_samplers(cb, *bp, *layout, 2);
            }
            Op::BindEmbeddedSamplers(bp, layout) => {
                f.dbx.cmd_bind_descriptor_buffer_embedded_samplers(cb, *bp, *layout, 2);
            }
            Op::BindVertexBuffer { first, buf, offset, size, stride } => d.cmd_bind_vertex_buffers2(cb, *first, &[*buf], &[*offset], size.as_ref().map(std::slice::from_ref), stride.as_ref().map(std::slice::from_ref)),
            Op::BindVertexBuffers(v) => d.cmd_bind_vertex_buffers2(cb, v.first, &v.bufs, &v.offsets, v.sizes.as_deref(), v.strides.as_deref()),
            Op::BindIndexBuffer(b, o, t) => d.cmd_bind_index_buffer(cb, *b, *o, *t),
            Op::BindIndexBuffer2(b, o, s, t) => match f.m5.as_ref() {
                Some(m5) => m5.cmd_bind_index_buffer2(cb, *b, *o, *s, *t),
                None => d.cmd_bind_index_buffer(cb, *b, *o, *t),
            },
            Op::Draw(a, b, c, e) => d.cmd_draw(cb, *a, *b, *c, *e),
            Op::DrawIndexed(a, b, c, v, e) => d.cmd_draw_indexed(cb, *a, *b, *c, *v, *e),
            Op::DrawIndirect(b, o, n, s) => d.cmd_draw_indirect(cb, *b, *o, *n, *s),
            Op::DrawIndexedIndirect(b, o, n, s) => d.cmd_draw_indexed_indirect(cb, *b, *o, *n, *s),
            Op::DrawMesh(x, y, z) => f.mesh.cmd_draw_mesh_tasks(cb, *x, *y, *z),
            Op::DrawMeshIndirect(b, o, n, s) => f.mesh.cmd_draw_mesh_tasks_indirect(cb, *b, *o, *n, *s),
            Op::ExecuteDgc(op) => {
                if let Some(dgc) = &f.dgc {
                    dgc.cmd_execute(cb, op);
                }
            }
            Op::Dispatch(x, y, z) => d.cmd_dispatch(cb, *x, *y, *z),
            Op::DispatchIndirect(b, o) => d.cmd_dispatch_indirect(cb, *b, *o),
            Op::FillBuffer(b, o, s, v) => d.cmd_fill_buffer(cb, *b, *o, *s, *v),
            Op::Timestamp2(s, p, q) => d.cmd_write_timestamp2(cb, *s, *p, *q),
            Op::ResetQueryPool(p, a, n) => d.cmd_reset_query_pool(cb, *p, *a, *n),
            Op::BeginQuery(p, q, fl) => d.cmd_begin_query(cb, *p, *q, *fl),
            Op::EndQuery(p, q) => d.cmd_end_query(cb, *p, *q),
            Op::Viewport(v) => d.cmd_set_viewport_with_count(cb, std::slice::from_ref(v)),
            Op::Viewports(v) => d.cmd_set_viewport_with_count(cb, v),
            Op::Scissor(s) => d.cmd_set_scissor_with_count(cb, std::slice::from_ref(s)),
            Op::Scissors(s) => d.cmd_set_scissor_with_count(cb, s),
            Op::StencilReference(fm, r) => d.cmd_set_stencil_reference(cb, *fm, *r),
            Op::StencilWriteMask(fm, m) => d.cmd_set_stencil_write_mask(cb, *fm, *m),
            Op::BlendConstants(c) => d.cmd_set_blend_constants(cb, c),
            Op::DepthBounds(a, b) => d.cmd_set_depth_bounds(cb, *a, *b),
            Op::DepthWriteEnable(e) => d.cmd_set_depth_write_enable(cb, *e),
            Op::PrimitiveTopology(t) => d.cmd_set_primitive_topology(cb, *t),
            Op::PrimitiveRestartEnable(e) => d.cmd_set_primitive_restart_enable(cb, *e),
            // Only taped where the device has the extension (`pipejob::VRS_DYNAMIC` gates the recorder).
            Op::FragmentShadingRate(size, ops) => {
                if let Some(fsr) = &f.fsr {
                    (fsr.fp().cmd_set_fragment_shading_rate_khr)(cb, size, ops)
                }
            }
            Op::BeginLabel { at, len, color } => {
                if let Some(du) = &f.debug_utils
                    && let Ok(name) = std::ffi::CStr::from_bytes_with_nul(&bytes[*at as usize..(*at + *len) as usize]) {
                        let info = vk::DebugUtilsLabelEXT::default().label_name(name).color(*color);
                        du.cmd_begin_debug_utils_label(cb, &info);
                    }
            }
            Op::EndLabel => {
                if let Some(du) = &f.debug_utils {
                    du.cmd_end_debug_utils_label(cb);
                }
            }
        }
    }
}

/// The recording calls: the same names and arguments as ash's, so the call sites read as before.
/// A real command buffer gets the call now (the old path), a virtual one the op on its tape: one
/// place decides both, so they cannot differ in what reaches the driver.
macro_rules! direct_or_tape {
    ($self:ident, $cb:ident, $direct:expr, $op:expr) => {
        if is_virtual($cb) {
            $self.push($cb, $op)
        } else {
            unsafe { $direct }
        }
    };
}

#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
impl Tape {
    pub unsafe fn cmd_pipeline_barrier(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags, t: vk::PipelineStageFlags, dep: vk::DependencyFlags, m: &[vk::MemoryBarrier<'_>], b: &[vk::BufferMemoryBarrier<'_>], i: &[vk::ImageMemoryBarrier<'_>]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_pipeline_barrier(cb, s, t, dep, m, b, i), match m {
            [one] if b.is_empty() && i.is_empty() => Op::MemBarrier(s, t, dep, own!(MemoryBarrier, one)),
            _ => Op::Barrier(Box::new(BarrierOps { src: s, dst: t, dep, mem: own_all!(MemoryBarrier, m), buf: own_all!(BufferMemoryBarrier, b), img: own_all!(ImageMemoryBarrier, i) })),
        })
    }
    pub unsafe fn cmd_pipeline_barrier2(&self, cb: vk::CommandBuffer, di: &vk::DependencyInfo<'_>) {
        direct_or_tape!(self, cb, self.f.dev.cmd_pipeline_barrier2(cb, di), {
            assert!(di.p_next.is_null(), "tape: DependencyInfo with a p_next chain");
            if di.dependency_flags.is_empty() && di.memory_barrier_count == 1 && di.buffer_memory_barrier_count == 0 && di.image_memory_barrier_count == 0 {
                // SAFETY: caller built `DependencyInfo` from a valid 1-element memory barrier slice.
                let m = unsafe { *di.p_memory_barriers };
                assert!(m.p_next.is_null(), "tape: MemoryBarrier2 with a p_next chain");
                let m: vk::MemoryBarrier2<'static> = unsafe { std::mem::transmute(m) };
                Op::MemBarrier2(m)
            } else {
                // SAFETY: the counts and pointers of a DependencyInfo the caller built from slices.
                let m: &[vk::MemoryBarrier2] = if di.memory_barrier_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(di.p_memory_barriers, di.memory_barrier_count as usize) } };
                let b: &[vk::BufferMemoryBarrier2] = if di.buffer_memory_barrier_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(di.p_buffer_memory_barriers, di.buffer_memory_barrier_count as usize) } };
                let i: &[vk::ImageMemoryBarrier2] = if di.image_memory_barrier_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(di.p_image_memory_barriers, di.image_memory_barrier_count as usize) } };
                Op::Barrier2(Box::new(Barrier2Ops { flags: di.dependency_flags, mem: own_all!(MemoryBarrier2, m), buf: own_all!(BufferMemoryBarrier2, b), img: own_all!(ImageMemoryBarrier2, i) }))
            }
        })
    }
    pub unsafe fn cmd_copy_buffer(&self, cb: vk::CommandBuffer, s: vk::Buffer, t: vk::Buffer, r: &[vk::BufferCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_buffer(cb, s, t, r), Op::CopyBuffer(s, t, r.to_vec()))
    }
    pub unsafe fn cmd_copy_buffer_to_image(&self, cb: vk::CommandBuffer, s: vk::Buffer, i: vk::Image, l: vk::ImageLayout, r: &[vk::BufferImageCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_buffer_to_image(cb, s, i, l, r), Op::CopyBufferToImage(s, i, l, r.to_vec()))
    }
    pub unsafe fn cmd_copy_image_to_buffer(&self, cb: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, s: vk::Buffer, r: &[vk::BufferImageCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_image_to_buffer(cb, i, l, s, r), Op::CopyImageToBuffer(i, l, s, r.to_vec()))
    }
    pub unsafe fn cmd_copy_image(&self, cb: vk::CommandBuffer, s: vk::Image, sl: vk::ImageLayout, t: vk::Image, tl: vk::ImageLayout, r: &[vk::ImageCopy]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_copy_image(cb, s, sl, t, tl, r), Op::CopyImage(s, sl, t, tl, r.to_vec()))
    }
    pub unsafe fn cmd_resolve_image(&self, cb: vk::CommandBuffer, s: vk::Image, sl: vk::ImageLayout, t: vk::Image, tl: vk::ImageLayout, r: &[vk::ImageResolve]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_resolve_image(cb, s, sl, t, tl, r), Op::ResolveImage(s, sl, t, tl, r.to_vec()))
    }
    pub unsafe fn cmd_clear_color_image(&self, cb: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, c: &vk::ClearColorValue, r: &[vk::ImageSubresourceRange]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_clear_color_image(cb, i, l, c, r), Op::ClearColor(i, l, *c, r.to_vec()))
    }
    pub unsafe fn cmd_clear_depth_stencil_image(&self, cb: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, c: &vk::ClearDepthStencilValue, r: &[vk::ImageSubresourceRange]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_clear_depth_stencil_image(cb, i, l, c, r), Op::ClearDepth(i, l, *c, r.to_vec()))
    }
    pub unsafe fn cmd_clear_attachments(&self, cb: vk::CommandBuffer, a: &[vk::ClearAttachment], r: &[vk::ClearRect]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_clear_attachments(cb, a, r), Op::ClearAttachments(a.to_vec(), r.to_vec()))
    }
    pub unsafe fn cmd_begin_rendering(&self, cb: vk::CommandBuffer, ri: &vk::RenderingInfo<'_>) {
        unsafe { self.cmd_begin_rendering_vrs(cb, ri, None) }
    }
    /// `cmd_begin_rendering` with the pass's shading-rate attachment (#214), chained here for a real
    /// command buffer and carried in the taped `Rendering` for a virtual one.
    pub unsafe fn cmd_begin_rendering_vrs(&self, cb: vk::CommandBuffer, ri: &vk::RenderingInfo<'_>, vrs: Option<VrsPass>) {
        direct_or_tape!(self, cb, {
            let mut fsr = vrs.map(vrs_attachment_info);
            match fsr.as_mut() {
                Some(x) => self.f.dev.cmd_begin_rendering(cb, &(*ri).push_next(x)),
                None => self.f.dev.cmd_begin_rendering(cb, ri),
            }
        }, {
            assert!(ri.p_next.is_null(), "tape: RenderingInfo with a p_next chain");
            // SAFETY: the counts and pointers of a RenderingInfo the caller built from slices and references.
            let colors: &[vk::RenderingAttachmentInfo] = if ri.color_attachment_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ri.p_color_attachments, ri.color_attachment_count as usize) } };
            let one = |p: *const vk::RenderingAttachmentInfo| unsafe { p.as_ref() }.map(|x| own!(RenderingAttachmentInfo, x));
            Op::BeginRendering(Box::new(Rendering { vrs, flags: ri.flags, area: ri.render_area, layers: ri.layer_count, view_mask: ri.view_mask, colors: own_all!(RenderingAttachmentInfo, colors), depth: one(ri.p_depth_attachment), stencil: one(ri.p_stencil_attachment) }))
        })
    }
    pub unsafe fn cmd_end_rendering(&self, cb: vk::CommandBuffer) {
        direct_or_tape!(self, cb, self.f.dev.cmd_end_rendering(cb), Op::EndRendering)
    }
    pub unsafe fn cmd_push_constants(&self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, c: &[u8]) {
        if is_virtual(cb) {
            self.store.push_bytes(cb, c, |at, len| Op::Push { layout, stages, offset, at, len })
        } else {
            unsafe { self.f.dev.cmd_push_constants(cb, layout, stages, offset, c) }
        }
    }
    pub unsafe fn cmd_update_buffer(&self, cb: vk::CommandBuffer, buf: vk::Buffer, offset: u64, data: &[u8]) {
        if is_virtual(cb) {
            self.store.push_bytes(cb, data, |at, len| Op::UpdateBuffer { buf, offset, at, len })
        } else {
            unsafe { self.f.dev.cmd_update_buffer(cb, buf, offset, data) }
        }
    }
    pub unsafe fn cmd_bind_pipeline(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
        direct_or_tape!(self, cb, self.f.dev.cmd_bind_pipeline(cb, bp, p), Op::BindPipeline(bp, p))
    }
    /// `VulkanBackend::bind_descriptors`'s three calls: the resource and sampler descriptor buffers
    /// at `a`, sets 0 and 1 at their starts, set 2's embedded samplers.
    pub unsafe fn bind_descriptor_buffers(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout, a: [vk::DeviceAddress; 2]) {
        self.desc.bound(cb, usize::from(bp == vk::PipelineBindPoint::COMPUTE));
        if is_virtual(cb) {
            self.push(cb, Op::BindDescriptors(bp, layout, a));
        } else {
            unsafe { replay(&self.f, cb, &Op::BindDescriptors(bp, layout, a), &[]) }
        }
    }
    /// Updates only set 2's embedded immutable samplers in `cb` (sets 0 & 1 and descriptor buffer
    /// bases are already bound and layout-compatible across all title pipeline layouts).
    pub unsafe fn bind_embedded_samplers(&self, cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, layout: vk::PipelineLayout) {
        if is_virtual(cb) {
            self.push(cb, Op::BindEmbeddedSamplers(bp, layout));
        } else {
            unsafe { replay(&self.f, cb, &Op::BindEmbeddedSamplers(bp, layout), &[]) }
        }
    }
    pub unsafe fn cmd_bind_vertex_buffers2(&self, cb: vk::CommandBuffer, first: u32, bufs: &[vk::Buffer], offsets: &[u64], sizes: Option<&[u64]>, strides: Option<&[u64]>) {
        direct_or_tape!(self, cb, self.f.dev.cmd_bind_vertex_buffers2(cb, first, bufs, offsets, sizes, strides), match (bufs, offsets) {
            ([buf], [offset]) if sizes.is_none_or(|s| s.len() == 1) && strides.is_none_or(|s| s.len() == 1) => Op::BindVertexBuffer { first, buf: *buf, offset: *offset, size: sizes.map(|s| s[0]), stride: strides.map(|s| s[0]) },
            _ => Op::BindVertexBuffers(Box::new(VertexBuffersOps { first, bufs: bufs.to_vec(), offsets: offsets.to_vec(), sizes: sizes.map(<[u64]>::to_vec), strides: strides.map(<[u64]>::to_vec) })),
        })
    }
    pub unsafe fn cmd_bind_index_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, t: vk::IndexType) {
        direct_or_tape!(self, cb, self.f.dev.cmd_bind_index_buffer(cb, b, o, t), Op::BindIndexBuffer(b, o, t))
    }
    /// VK_KHR_maintenance5's bind with a size (the caller checks the device has it: `Dev::m5`).
    pub unsafe fn cmd_bind_index_buffer2(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, s: u64, t: vk::IndexType) {
        direct_or_tape!(self, cb, replay(&self.f, cb, &Op::BindIndexBuffer2(b, o, s, t), &[]), Op::BindIndexBuffer2(b, o, s, t))
    }
    pub unsafe fn cmd_draw(&self, cb: vk::CommandBuffer, a: u32, b: u32, c: u32, e: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw(cb, a, b, c, e), Op::Draw(a, b, c, e))
    }
    pub unsafe fn cmd_draw_indexed(&self, cb: vk::CommandBuffer, a: u32, b: u32, c: u32, v: i32, e: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw_indexed(cb, a, b, c, v, e), Op::DrawIndexed(a, b, c, v, e))
    }
    pub unsafe fn cmd_draw_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, n: u32, s: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw_indirect(cb, b, o, n, s), Op::DrawIndirect(b, o, n, s))
    }
    pub unsafe fn cmd_draw_indexed_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, n: u32, s: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_draw_indexed_indirect(cb, b, o, n, s), Op::DrawIndexedIndirect(b, o, n, s))
    }
    pub unsafe fn cmd_draw_mesh_tasks(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        direct_or_tape!(self, cb, self.f.mesh.cmd_draw_mesh_tasks(cb, x, y, z), Op::DrawMesh(x, y, z))
    }
    pub unsafe fn cmd_draw_mesh_tasks_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, n: u32, s: u32) {
        direct_or_tape!(self, cb, self.f.mesh.cmd_draw_mesh_tasks_indirect(cb, b, o, n, s), Op::DrawMeshIndirect(b, o, n, s))
    }
    pub unsafe fn cmd_dispatch(&self, cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_dispatch(cb, x, y, z), Op::Dispatch(x, y, z))
    }
    pub unsafe fn cmd_dispatch_indirect(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64) {
        direct_or_tape!(self, cb, self.f.dev.cmd_dispatch_indirect(cb, b, o), Op::DispatchIndirect(b, o))
    }
    pub unsafe fn cmd_fill_buffer(&self, cb: vk::CommandBuffer, b: vk::Buffer, o: u64, s: u64, v: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_fill_buffer(cb, b, o, s, v), Op::FillBuffer(b, o, s, v))
    }
    pub unsafe fn cmd_write_timestamp2(&self, cb: vk::CommandBuffer, s: vk::PipelineStageFlags2, p: vk::QueryPool, q: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_write_timestamp2(cb, s, p, q), Op::Timestamp2(s, p, q))
    }
    pub unsafe fn cmd_reset_query_pool(&self, cb: vk::CommandBuffer, p: vk::QueryPool, a: u32, n: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_reset_query_pool(cb, p, a, n), Op::ResetQueryPool(p, a, n))
    }
    pub unsafe fn cmd_begin_query(&self, cb: vk::CommandBuffer, p: vk::QueryPool, q: u32, fl: vk::QueryControlFlags) {
        direct_or_tape!(self, cb, self.f.dev.cmd_begin_query(cb, p, q, fl), Op::BeginQuery(p, q, fl))
    }
    pub unsafe fn cmd_end_query(&self, cb: vk::CommandBuffer, p: vk::QueryPool, q: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_end_query(cb, p, q), Op::EndQuery(p, q))
    }
    pub unsafe fn cmd_set_viewport_with_count(&self, cb: vk::CommandBuffer, v: &[vk::Viewport]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_viewport_with_count(cb, v), match v {
            [one] => Op::Viewport(*one),
            _ => Op::Viewports(v.to_vec()),
        })
    }
    pub unsafe fn cmd_set_scissor_with_count(&self, cb: vk::CommandBuffer, s: &[vk::Rect2D]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_scissor_with_count(cb, s), match s {
            [one] => Op::Scissor(*one),
            _ => Op::Scissors(s.to_vec()),
        })
    }
    pub unsafe fn cmd_set_stencil_reference(&self, cb: vk::CommandBuffer, fm: vk::StencilFaceFlags, r: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_stencil_reference(cb, fm, r), Op::StencilReference(fm, r))
    }
    pub unsafe fn cmd_set_stencil_write_mask(&self, cb: vk::CommandBuffer, fm: vk::StencilFaceFlags, m: u32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_stencil_write_mask(cb, fm, m), Op::StencilWriteMask(fm, m))
    }
    pub unsafe fn cmd_set_blend_constants(&self, cb: vk::CommandBuffer, c: &[f32; 4]) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_blend_constants(cb, c), Op::BlendConstants(*c))
    }
    pub unsafe fn cmd_set_depth_bounds(&self, cb: vk::CommandBuffer, a: f32, b: f32) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_depth_bounds(cb, a, b), Op::DepthBounds(a, b))
    }
    pub unsafe fn cmd_set_depth_write_enable(&self, cb: vk::CommandBuffer, e: bool) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_depth_write_enable(cb, e), Op::DepthWriteEnable(e))
    }
    pub unsafe fn cmd_set_primitive_topology(&self, cb: vk::CommandBuffer, t: vk::PrimitiveTopology) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_primitive_topology(cb, t), Op::PrimitiveTopology(t))
    }
    pub unsafe fn cmd_set_primitive_restart_enable(&self, cb: vk::CommandBuffer, e: bool) {
        direct_or_tape!(self, cb, self.f.dev.cmd_set_primitive_restart_enable(cb, e), Op::PrimitiveRestartEnable(e))
    }
    /// `vkCmdSetFragmentShadingRateKHR` (#214). Only called on a device with the extension
    /// (`pipejob::VRS_DYNAMIC`); without its dispatch table it records nothing.
    pub unsafe fn cmd_set_fragment_shading_rate(&self, cb: vk::CommandBuffer, size: vk::Extent2D, ops: [vk::FragmentShadingRateCombinerOpKHR; 2]) {
        if is_virtual(cb) {
            self.push(cb, Op::FragmentShadingRate(size, ops))
        } else if let Some(fsr) = &self.f.fsr {
            unsafe { (fsr.fp().cmd_set_fragment_shading_rate_khr)(cb, &size, &ops) }
        }
    }
    pub unsafe fn cmd_begin_debug_label(&self, cb: vk::CommandBuffer, name: &std::ffi::CStr, color: [f32; 4]) {
        let Some(du) = &self.f.debug_utils else { return };
        if is_virtual(cb) {
            self.store.push_bytes(cb, name.to_bytes_with_nul(), |at, len| Op::BeginLabel { at, len, color });
        } else {
            let info = vk::DebugUtilsLabelEXT::default().label_name(name).color(color);
            unsafe { du.cmd_begin_debug_utils_label(cb, &info) };
        }
    }
    pub unsafe fn cmd_end_debug_label(&self, cb: vk::CommandBuffer) {
        let Some(du) = &self.f.debug_utils else { return };
        if is_virtual(cb) {
            self.push(cb, Op::EndLabel);
        } else {
            unsafe { du.cmd_end_debug_utils_label(cb) };
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn buf(n: u64) -> vk::Buffer {
        vk::Buffer::from_raw(n)
    }

    /// A tape holds the commands in the order and with the values of their calls: bytes are copied
    /// when recorded, so a later change to the caller's array does not reach the replay.
    #[test]
    fn tape_keeps_order_and_values() {
        let s = Store::default();
        let cb = s.open();
        assert!(is_virtual(cb));
        let mut pc = [1u8, 2, 3, 4];
        s.push(cb, Op::Dispatch(1, 2, 3));
        s.push_bytes(cb, &pc, |at, len| Op::Push { layout: vk::PipelineLayout::null(), stages: vk::ShaderStageFlags::ALL, offset: 0, at, len });
        pc[0] = 9;
        let _ = std::hint::black_box(pc);
        s.push(cb, Op::Draw(3, 1, 0, 0));
        let ops = s.ops_of(cb);
        assert!(matches!(ops[0], Op::Dispatch(1, 2, 3)));
        assert!(matches!(ops[1], Op::Push { at: 0, len: 4, .. }));
        assert!(matches!(ops[2], Op::Draw(3, 1, 0, 0)));
        let b = s.batch(&[cb], 7).unwrap();
        let t = unsafe { b.take_tape(0) }.unwrap();
        assert_eq!(t.bytes, [1, 2, 3, 4]);
        assert_eq!(s.stats.get(), [1, 3, 0]);
    }

    /// A command for a tape that is gone is counted, not recorded elsewhere.
    #[test]
    fn op_without_tape_is_counted() {
        let s = Store::default();
        let cb = s.open();
        s.clear();
        s.push(cb, Op::CopyBuffer(buf(1), buf(2), vec![]));
        assert_eq!(s.stats.get()[2], 1);
        assert!(unsafe { s.batch(&[cb], 1).unwrap().take_tape(0) }.is_none());
    }

    /// Several workers replay one batch in any order; the submission keeps the serial order of the
    /// command buffers (virtual ones out of id order, as an epoch's prologue after its body has), real
    /// ones stay in place, and a failed replay is left out and counted.
    #[test]
    fn parallel_replay_keeps_submission_order() {
        let s = Store::default();
        let (a, b, c, d) = (s.open(), s.open(), s.open(), s.open());
        for (k, cb) in [a, b, c, d].into_iter().enumerate() {
            for _ in 0..=k {
                s.push(cb, Op::Dispatch(k as u32, 0, 0));
            }
        }
        // d's tape is made to fail below (four ops).
        let real = vk::CommandBuffer::from_raw(0x1000);
        let order = vec![real, a, c, b, d];
        let batch = Arc::new(s.batch(&order, 5).unwrap());
        let failed = Arc::new(AtomicU64::new(0));
        let threads: Vec<_> = (0..3)
            .map(|_| {
                let (batch, failed) = (batch.clone(), failed.clone());
                std::thread::spawn(move || {
                    let mut st = WorkerState { pool: vk::CommandPool::null(), free: vec![], inflight: Default::default() };
                    // The "real" buffer of a tape: 0x2000 + the dispatch's x of its ops (its list).
                    st.run(&batch, &failed, |t, _| match t.ops.len() {
                        4 => None,
                        _ => match t.ops[0] {
                            Op::Dispatch(x, ..) => Some(vk::CommandBuffer::from_raw(0x2000 + u64::from(x))),
                            _ => None,
                        },
                    });
                })
            })
            .collect();
        let mut cbs = order.clone();
        resolve(&mut cbs, &[batch]);
        for t in threads {
            t.join().unwrap();
        }
        let raw: Vec<u64> = cbs.iter().map(|c| c.as_raw()).collect();
        assert_eq!(raw, [0x1000, 0x2000, 0x2002, 0x2001]);
        assert_eq!(failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn real_drops_virtual() {
        let s = Store::default();
        let v = s.open();
        let r = vk::CommandBuffer::from_raw(0x7f00_0000_1000);
        assert_eq!(real(&[v, r]), [r]);
    }

    #[test]
    fn tape_op_size_stays_compact() {
        assert!(std::mem::size_of::<Op>() <= 64, "Op grew past 64 bytes: {}", std::mem::size_of::<Op>());
        let mut td = TapeData::default();
        td.push(Op::MemBarrier(
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            vk::MemoryBarrier::default(),
        ));
        td.push(Op::Viewport(vk::Viewport { x: 0.0, y: 0.0, width: 1920.0, height: 1080.0, min_depth: 0.0, max_depth: 1.0 }));
        td.push(Op::Scissor(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1920, height: 1080 } }));
        assert!(matches!(td.ops[0], Op::MemBarrier(..)));
        assert!(matches!(td.ops[1], Op::Viewport(_)));
        assert!(matches!(td.ops[2], Op::Scissor(_)));
    }

    #[test]
    fn shared_queue_steals_small_batches_while_worker_zero_blocked() {
        use std::sync::Barrier;

        let s = Store::default();
        let q = Arc::new(TapeQueue::default());
        let failed = Arc::new(AtomicU64::new(0));
        let slow_enter = Arc::new(Barrier::new(2));
        let slow_release = Arc::new(Barrier::new(2));

        let mut workers = Vec::new();
        for wid in 0..4usize {
            let (q, failed, slow_enter, slow_release) = (q.clone(), failed.clone(), slow_enter.clone(), slow_release.clone());
            workers.push(std::thread::spawn(move || {
                let mut st = WorkerState { pool: vk::CommandPool::null(), free: vec![], inflight: Default::default() };
                while let Some((b, i)) = q.pop() {
                    st.run_one(&b, i, &failed, |t, _| match t.ops[0] {
                        Op::Dispatch(999, ..) => {
                            let _ = wid;
                            slow_enter.wait();
                            slow_release.wait();
                            Some(vk::CommandBuffer::from_raw(0x9999))
                        }
                        Op::Dispatch(x, ..) => Some(vk::CommandBuffer::from_raw(0x3000 + u64::from(x))),
                        _ => None,
                    });
                }
            }));
        }

        // Wait until workers enter `q.waiting` before pushing the slow batch.
        while umem::lockwait::lock(&q.inner).unwrap().waiting < 4 {
            std::thread::yield_now();
        }
        let slow_cb = s.open();
        s.push(slow_cb, Op::Dispatch(999, 0, 0));
        let slow_batch = Arc::new(s.batch(&[slow_cb], 1).unwrap());
        q.push(slow_batch.clone(), 1);
        // Pin one worker inside the slow batch while workers 1..3 stay available.
        slow_enter.wait();

        // Push 16 single-tape batches; all 16 must finish even though 1 worker is completely blocked.
        let mut fast = Vec::new();
        for k in 0..16u32 {
            let cb = s.open();
            s.push(cb, Op::Dispatch(k, 0, 0));
            let b = Arc::new(s.batch(&[cb], u64::from(k) + 2).unwrap());
            q.push(b.clone(), 1);
            fast.push((cb, b, k));
        }
        for (cb, b, k) in &fast {
            let mut list = vec![*cb];
            resolve(&mut list, std::slice::from_ref(b));
            assert_eq!(list.len(), 1);
            assert_eq!(list[0].as_raw(), 0x3000 + u64::from(*k));
        }

        // Unblock the slow worker and verify clean shutdown.
        slow_release.wait();
        let mut slow_list = vec![slow_cb];
        resolve(&mut slow_list, std::slice::from_ref(&slow_batch));
        assert_eq!(slow_list[0].as_raw(), 0x9999);
        q.close();
        for w in workers {
            w.join().unwrap();
        }
        assert_eq!(failed.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn compute_op_safety_and_sanitization_264() {
        use vk::{AccessFlags2 as A, PipelineBindPoint as BP, PipelineStageFlags2 as S};

        // Compute / transfer ops are compute-safe.
        assert!(is_compute_safe_op(&Op::Dispatch(1, 1, 1)));
        assert!(is_compute_safe_op(&Op::BindPipeline(BP::COMPUTE, vk::Pipeline::null())));
        assert!(is_compute_safe_op(&Op::FillBuffer(vk::Buffer::null(), 0, 16, 0)));

        // Graphics-only ops are rejected.
        assert!(!is_compute_safe_op(&Op::EndRendering));
        assert!(!is_compute_safe_op(&Op::Draw(3, 1, 0, 0)));
        assert!(!is_compute_safe_op(&Op::ClearAttachments(vec![], vec![])));
        assert!(!is_compute_safe_op(&Op::BindPipeline(BP::GRAPHICS, vk::Pipeline::null())));
        assert!(sanitize_op_for_compute(&Op::EndRendering).is_none());
        assert!(sanitize_op_for_compute(&Op::ClearAttachments(vec![], vec![])).is_none());

        // Memory barrier and push-constant stages are sanitized for compute queues.
        let bar = Op::MemBarrier2(
            vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_GRAPHICS)
                .src_access_mask(A::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(S::COMPUTE_SHADER | S::FRAGMENT_SHADER)
                .dst_access_mask(A::SHADER_READ | A::VERTEX_ATTRIBUTE_READ),
        );
        let Some(Op::MemBarrier2(san)) = sanitize_op_for_compute(&bar) else {
            panic!("expected sanitized MemBarrier2");
        };
        assert_eq!(san.src_stage_mask, S::ALL_COMMANDS);
        assert_eq!(san.src_access_mask, A::NONE);
        assert_eq!(san.dst_stage_mask, S::COMPUTE_SHADER);
        assert_eq!(san.dst_access_mask, A::SHADER_READ);

        let push = Op::Push {
            layout: vk::PipelineLayout::null(),
            stages: vk::ShaderStageFlags::ALL_GRAPHICS,
            offset: 0,
            at: 0,
            len: 4,
        };
        let Some(Op::Push { stages, .. }) = sanitize_op_for_compute(&push) else {
            panic!("expected sanitized Push");
        };
        assert_eq!(stages, vk::ShaderStageFlags::COMPUTE);
    }

    #[test]
    fn store_all_compute_safe_rejects_graphics_ops_and_accepts_compute_ops_264() {
        let store = Store::default();
        let cb_comp = store.open();
        store.push(cb_comp, Op::BindPipeline(vk::PipelineBindPoint::COMPUTE, vk::Pipeline::null()));
        store.push(cb_comp, Op::Dispatch(4, 1, 1));
        assert!(store.all_compute_safe(&[cb_comp]));
        assert!(!store.all_compute_safe(&[]));
        // Real (non-virtual) command buffers are never eligible for compute tape routing.
        assert!(!store.all_compute_safe(&[vk::CommandBuffer::from_raw(0x1234)]));

        let cb_gfx = store.open();
        store.push(cb_gfx, Op::Dispatch(1, 1, 1));
        store.push(cb_gfx, Op::ClearAttachments(vec![], vec![]));
        assert!(!store.all_compute_safe(&[cb_gfx]));
        assert!(!store.all_compute_safe(&[cb_comp, cb_gfx]));
    }
}

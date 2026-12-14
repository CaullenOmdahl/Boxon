//! Precise sync: epochs between barrier points, the barriers between them, and the command
//! buffers that carry an epoch's prologue (descriptor copies and ExecuteIndirect argument clamps).
//! Moved out of lib.rs (rule 4) with the clamp prologue of direct mode.

use crate::{VulkanBackend, STAGE_SIZE};
use ash::vk;

pub(crate) type StageScope = (vk::PipelineStageFlags2, vk::AccessFlags2);

#[inline]
fn or_scope(a: StageScope, b: StageScope) -> StageScope {
    (a.0 | b.0, a.1 | b.1)
}

/// `D3D12_BARRIER_ACCESS` write bits verified against `d3d12.h` / `windows-0.62.2`:
/// `RENDER_TARGET` (`0x8`) | `UNORDERED_ACCESS` (`0x10`) | `DEPTH_STENCIL_WRITE` (`0x20`)
/// | `STREAM_OUTPUT` (`0x100`) | `COPY_DEST` (`0x400`) | `RESOLVE_DEST` (`0x1000`)
/// | `RAYTRACING_ACCELERATION_STRUCTURE_WRITE` (`0x8000`)
/// | `VIDEO_DECODE_WRITE` (`0x4_0000`) | `VIDEO_PROCESS_WRITE` (`0x10_0000`) | `VIDEO_ENCODE_WRITE` (`0x40_0000`).
pub(crate) const EBARRIER_WRITE_ACCESS: u32 = 0x0054_9538;
/// `D3D12_BARRIER_ACCESS_NO_ACCESS` (`0x8000_0000`).
pub(crate) const EBARRIER_NO_ACCESS: u32 = 0x8000_0000;

/// Per-item classification for D3D12 Enhanced Barriers (#226/#227).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EBarrierItemKind {
    /// Either `sync_before == 0` (`SYNC_NONE`) or `sync_after == 0` (`SYNC_NONE`).
    SyncNone,
    /// Both `sync` masks are non-zero and neither `access` has write capability.
    ReadToRead,
    /// `access_before` is read-only / `NO_ACCESS`, while `access_after` may write (WAR).
    WarOnly,
    /// `access_before` may write (including `COMMON = 0`), requiring full memory ordering.
    WriteBefore,
}

/// Returns `true` when `access` may perform a GPU write (`COMMON = 0` is treated conservatively as write).
#[inline]
pub(crate) fn ebarrier_access_writes(access: u32) -> bool {
    access == 0 || (access != EBARRIER_NO_ACCESS && (access & EBARRIER_WRITE_ACCESS) != 0)
}

/// Classifies one D3D12 Enhanced Barrier item from its `[before, after]` sync and access masks (#226/#227).
#[inline]
pub(crate) fn classify_ebarrier_item(sync: [u32; 2], access: [u32; 2]) -> EBarrierItemKind {
    if sync[0] == 0 || sync[1] == 0 {
        EBarrierItemKind::SyncNone
    } else if ebarrier_access_writes(access[0]) {
        EBarrierItemKind::WriteBefore
    } else if ebarrier_access_writes(access[1]) {
        EBarrierItemKind::WarOnly
    } else {
        EBarrierItemKind::ReadToRead
    }
}

/// Whole-call requirement derived from a D3D12 Enhanced Barrier `BarrierGroupsFull` batch (#227).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EBarrierNeed {
    /// Only `SYNC_NONE` and/or `ReadToRead` transitions: no GPU barrier needed when skipping RR.
    None,
    /// No `WriteBefore` items, at least one write-after-read transition: execution-only barrier.
    WarOnly {
        src: vk::PipelineStageFlags2,
        dst: vk::PipelineStageFlags2,
    },
    /// At least one `WriteBefore` item (or truncated/unknown group): full epoch memory barrier.
    Memory,
}

/// Returns `true` when read-to-read / execution-only barrier elision is enabled (`VKB_SYNC != "title-all"`).
#[inline]
pub(crate) fn skip_rr_enabled() -> bool {
    static SKIP_RR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP_RR.get_or_init(|| crate::envc!("VKB_SYNC").map_or(true, |v| v != "title-all"))
}

/// Maps `D3D12_BARRIER_SYNC` stage bits to `VkPipelineStageFlags2` (#227).
/// Unknown/unmapped non-zero bits (including `SPLIT = 0x8000_0000`) conservatively include `ALL_COMMANDS`.
#[inline]
pub(crate) fn d3d12_sync_to_vk(sync: u32) -> vk::PipelineStageFlags2 {
    if sync == 0 {
        return vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    const KNOWN_MASK: u32 = 0x0000_FFFF | 0x0080_0000 | 0x0100_0000;
    let mut out = vk::PipelineStageFlags2::NONE;
    if sync & 0x1 != 0 {
        out |= vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    if sync & 0x2 != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS;
    }
    if sync & 0x4 != 0 {
        out |= vk::PipelineStageFlags2::INDEX_INPUT;
    }
    if sync & 0x8 != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::TASK_SHADER_EXT
            | vk::PipelineStageFlags2::MESH_SHADER_EXT;
    }
    if sync & 0x10 != 0 {
        out |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
    }
    if sync & 0x20 != 0 {
        out |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    }
    if sync & 0x40 != 0 {
        out |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if sync & 0x80 != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if sync & 0x100 != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS;
    }
    if sync & 0x200 != 0 {
        out |= vk::PipelineStageFlags2::ALL_TRANSFER;
    }
    if sync & 0x400 != 0 {
        out |= vk::PipelineStageFlags2::RESOLVE
            | vk::PipelineStageFlags2::ALL_TRANSFER
            | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if sync & 0x800 != 0 {
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT;
    }
    if sync & 0x1000 != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if sync & 0x2000 != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::TASK_SHADER_EXT
            | vk::PipelineStageFlags2::MESH_SHADER_EXT
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if sync & 0x4000 != 0 {
        out |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            | vk::PipelineStageFlags2::ALL_TRANSFER;
    }
    if sync & 0x8000 != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER;
    }
    if sync & 0x0080_0000 != 0 {
        out |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if sync & 0x0100_0000 != 0 {
        out |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR
            | vk::PipelineStageFlags2::ALL_TRANSFER;
    }
    if (sync & !KNOWN_MASK) != 0 || out.is_empty() {
        out |= vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    out
}

/// Graphics-only `VkPipelineStageFlags2` bits that are illegal on a `COMPUTE`-only queue family
/// (`VUID-VkMemoryBarrier2-srcStageMask-03906` / `dstStageMask-03906`, `#264`).
pub(crate) const GRAPHICS_ONLY_STAGES2: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw()
        | vk::PipelineStageFlags2::VERTEX_INPUT.as_raw()
        | vk::PipelineStageFlags2::INDEX_INPUT.as_raw()
        | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT.as_raw()
        | vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
        | vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER.as_raw()
        | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER.as_raw()
        | vk::PipelineStageFlags2::GEOMETRY_SHADER.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
        | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw()
        | vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS.as_raw()
        | vk::PipelineStageFlags2::TASK_SHADER_EXT.as_raw()
        | vk::PipelineStageFlags2::MESH_SHADER_EXT.as_raw()
        | vk::PipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw()
        | vk::PipelineStageFlags2::RESOLVE.as_raw()
        | vk::PipelineStageFlags2::BLIT.as_raw(),
);

/// Graphics-only `VkAccessFlags2` bits that are illegal on a `COMPUTE`-only queue family
/// (`VUID-VkMemoryBarrier2-srcAccessMask-03900` / `dstAccessMask-03900`, `#264`).
pub(crate) const GRAPHICS_ONLY_ACCESS2: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::INDEX_READ.as_raw()
        | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ.as_raw()
        | vk::AccessFlags2::INPUT_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR.as_raw(),
);

/// Sanitizes a `VkPipelineStageFlags2` mask for a `COMPUTE | TRANSFER` queue family (`#264`).
///
/// INVARIANT (#264): A compute-family command buffer must never carry graphics-only pipeline
/// stages. If a non-empty stage mask consisted solely of graphics-only stages, it degrades to
/// `ALL_COMMANDS` rather than `NONE` so ordering is never silently dropped.
#[inline]
pub(crate) fn sanitize_compute_stage2(stage: vk::PipelineStageFlags2) -> vk::PipelineStageFlags2 {
    if stage.is_empty() {
        return vk::PipelineStageFlags2::NONE;
    }
    let cleaned = stage & !GRAPHICS_ONLY_STAGES2;
    if cleaned.is_empty() {
        vk::PipelineStageFlags2::ALL_COMMANDS
    } else {
        cleaned
    }
}

/// Sanitizes a `VkAccessFlags2` mask against its already-sanitized `COMPUTE`-family stage mask (`#264`).
#[inline]
pub(crate) fn sanitize_compute_access2(
    access: vk::AccessFlags2,
    sanitized_stage: vk::PipelineStageFlags2,
) -> vk::AccessFlags2 {
    let no_access_stages = vk::PipelineStageFlags2::TOP_OF_PIPE | vk::PipelineStageFlags2::BOTTOM_OF_PIPE;
    if sanitized_stage.is_empty() || (sanitized_stage & !no_access_stages).is_empty() {
        return vk::AccessFlags2::NONE;
    }
    access & !GRAPHICS_ONLY_ACCESS2
}

/// Sanitizes a `VkMemoryBarrier2` for recording onto a `COMPUTE`-only command pool (`#264`).
#[inline]
pub(crate) fn sanitize_compute_memory_barrier2(
    mut b: vk::MemoryBarrier2<'static>,
) -> vk::MemoryBarrier2<'static> {
    let src_stage = sanitize_compute_stage2(b.src_stage_mask);
    let dst_stage = sanitize_compute_stage2(b.dst_stage_mask);
    b.src_stage_mask = src_stage;
    b.dst_stage_mask = dst_stage;
    b.src_access_mask = sanitize_compute_access2(b.src_access_mask, src_stage);
    b.dst_access_mask = sanitize_compute_access2(b.dst_access_mask, dst_stage);
    b
}

/// Sanitizes a `VkBufferMemoryBarrier2` for recording onto a `COMPUTE`-only command pool (`#264`).
#[inline]
pub(crate) fn sanitize_compute_buffer_barrier2(
    mut b: vk::BufferMemoryBarrier2<'static>,
) -> vk::BufferMemoryBarrier2<'static> {
    let src_stage = sanitize_compute_stage2(b.src_stage_mask);
    let dst_stage = sanitize_compute_stage2(b.dst_stage_mask);
    b.src_stage_mask = src_stage;
    b.dst_stage_mask = dst_stage;
    b.src_access_mask = sanitize_compute_access2(b.src_access_mask, src_stage);
    b.dst_access_mask = sanitize_compute_access2(b.dst_access_mask, dst_stage);
    b
}

/// Sanitizes a `VkImageMemoryBarrier2` for recording onto a `COMPUTE`-only command pool (`#264`).
#[inline]
pub(crate) fn sanitize_compute_image_barrier2(
    mut b: vk::ImageMemoryBarrier2<'static>,
) -> vk::ImageMemoryBarrier2<'static> {
    let src_stage = sanitize_compute_stage2(b.src_stage_mask);
    let dst_stage = sanitize_compute_stage2(b.dst_stage_mask);
    b.src_stage_mask = src_stage;
    b.dst_stage_mask = dst_stage;
    b.src_access_mask = sanitize_compute_access2(b.src_access_mask, src_stage);
    b.dst_access_mask = sanitize_compute_access2(b.dst_access_mask, dst_stage);
    b
}

/// Sanitizes a legacy `VkPipelineStageFlags` mask for a `COMPUTE`-only command pool (`#264`).
#[inline]
pub(crate) fn sanitize_compute_stage_legacy(stage: vk::PipelineStageFlags) -> vk::PipelineStageFlags {
    const GFX_ONLY: vk::PipelineStageFlags = vk::PipelineStageFlags::from_raw(
        vk::PipelineStageFlags::ALL_GRAPHICS.as_raw()
            | vk::PipelineStageFlags::VERTEX_INPUT.as_raw()
            | vk::PipelineStageFlags::VERTEX_SHADER.as_raw()
            | vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER.as_raw()
            | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER.as_raw()
            | vk::PipelineStageFlags::GEOMETRY_SHADER.as_raw()
            | vk::PipelineStageFlags::FRAGMENT_SHADER.as_raw()
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS.as_raw()
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS.as_raw()
            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT.as_raw()
            | vk::PipelineStageFlags::TASK_SHADER_EXT.as_raw()
            | vk::PipelineStageFlags::MESH_SHADER_EXT.as_raw()
            | vk::PipelineStageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR.as_raw(),
    );
    if stage.is_empty() {
        return vk::PipelineStageFlags::empty();
    }
    let cleaned = stage & !GFX_ONLY;
    if cleaned.is_empty() {
        vk::PipelineStageFlags::ALL_COMMANDS
    } else {
        cleaned
    }
}

/// Sanitizes a legacy `VkAccessFlags` mask for a `COMPUTE`-only command pool (`#264`).
#[inline]
pub(crate) fn sanitize_compute_access_legacy(
    access: vk::AccessFlags,
    sanitized_stage: vk::PipelineStageFlags,
) -> vk::AccessFlags {
    const GFX_ONLY: vk::AccessFlags = vk::AccessFlags::from_raw(
        vk::AccessFlags::INDEX_READ.as_raw()
            | vk::AccessFlags::VERTEX_ATTRIBUTE_READ.as_raw()
            | vk::AccessFlags::INPUT_ATTACHMENT_READ.as_raw()
            | vk::AccessFlags::COLOR_ATTACHMENT_READ.as_raw()
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE.as_raw()
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
            | vk::AccessFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR.as_raw(),
    );
    let no_access_stages = vk::PipelineStageFlags::TOP_OF_PIPE | vk::PipelineStageFlags::BOTTOM_OF_PIPE;
    if sanitized_stage.is_empty() || (sanitized_stage & !no_access_stages).is_empty() {
        return vk::AccessFlags::empty();
    }
    access & !GFX_ONLY
}

/// Maps `D3D12_BARRIER_SYNC` stage bits to `VkPipelineStageFlags2`, sanitizing for `COMPUTE`-only
/// queues when `kind == QueueFamilyKind::Compute` (`#264`).
#[allow(dead_code)] // Wired in #264 Phase 3 (title kind == 2 queue routing).
#[inline]
pub(crate) fn d3d12_sync_to_vk_for_queue(
    sync: u32,
    kind: crate::tape::QueueFamilyKind,
) -> vk::PipelineStageFlags2 {
    let raw = d3d12_sync_to_vk(sync);
    match kind {
        crate::tape::QueueFamilyKind::Graphics => raw,
        crate::tape::QueueFamilyKind::Compute => sanitize_compute_stage2(raw),
    }
}

/// Folds one Enhanced Barrier item's `(sync, access)` pair into an accumulated [`EBarrierNeed`] (#227).
#[inline]
pub(crate) fn merge_ebarrier_need(
    acc: EBarrierNeed,
    sync: [u32; 2],
    access: [u32; 2],
) -> EBarrierNeed {
    if acc == EBarrierNeed::Memory {
        return EBarrierNeed::Memory;
    }
    match classify_ebarrier_item(sync, access) {
        EBarrierItemKind::SyncNone | EBarrierItemKind::ReadToRead => acc,
        EBarrierItemKind::WriteBefore => EBarrierNeed::Memory,
        EBarrierItemKind::WarOnly => {
            let s = d3d12_sync_to_vk(sync[0]);
            let d = d3d12_sync_to_vk(sync[1]);
            match acc {
                EBarrierNeed::None => EBarrierNeed::WarOnly { src: s, dst: d },
                EBarrierNeed::WarOnly { src, dst } => {
                    EBarrierNeed::WarOnly { src: src | s, dst: dst | d }
                }
                EBarrierNeed::Memory => EBarrierNeed::Memory,
            }
        }
    }
}

/// Classifies a decoded slice of [`frame::d3d::BarrierGroup`]s (#227).
/// Returns [`EBarrierNeed::Memory`] for an empty slice (conservative fallback).
pub(crate) fn classify_ebarrier_groups(groups: &[frame::d3d::BarrierGroup]) -> EBarrierNeed {
    if groups.is_empty() {
        return EBarrierNeed::Memory;
    }
    let mut need = EBarrierNeed::None;
    for g in groups {
        for b in &g.barriers {
            let (sync, access) = match *b {
                frame::d3d::GroupBarrier::Global { sync, access } => (sync, access),
                frame::d3d::GroupBarrier::Texture { sync, access, .. } => (sync, access),
                frame::d3d::GroupBarrier::Buffer { sync, access, .. } => (sync, access),
            };
            need = merge_ebarrier_need(need, sync, access);
            if need == EBarrierNeed::Memory {
                return EBarrierNeed::Memory;
            }
        }
    }
    need
}

/// Single D3D12 legacy `ResBarrier` read-only / `BEGIN_ONLY` elision rule.
// INVARIANT (#186): Single D3D12 ResBarrier read-only/BEGIN_ONLY elision rule shared by
// `backend_ops`, `liststage`, and `execworker`.
#[inline]
pub(crate) fn res_barrier_needed(x: frame::d3d::ResBarrier, skip_rr: bool) -> bool {
    // D3D12 states: these bits are write states; any other non-zero state only reads.
    const WRITES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
    let read_only = |s: u32| s != 0 && s & WRITES == 0;
    match x {
        // A split barrier's BEGIN_ONLY half needs no synchronisation; its END_ONLY half does.
        frame::d3d::ResBarrier::Transition { flags, .. } if flags & 1 != 0 && skip_rr => false,
        // Read state to read state: no memory hazard and no write to order against.
        frame::d3d::ResBarrier::Transition { before, after, .. }
            if skip_rr && read_only(before) && read_only(after) =>
        {
            false
        }
        _ => true,
    }
}

/// Zero-allocation scanner over raw `Entry::BarrierGroupsFull` wire bytes (#186, #227).
/// Walks all `n` groups so `on_resource(id, is_present_layout_31)` observes every texture/buffer
/// resource even after [`EBarrierNeed::Memory`] is reached, returning `(n, need)`.
pub(crate) fn scan_ebarrier_groups_raw(
    args: &[u8],
    mut on_resource: impl FnMut(u64, bool),
) -> (usize, EBarrierNeed) {
    let mut a = frame::rd::Rd::new(args);
    let count = a.u32();
    let groups = a.bytes().unwrap_or(&[]);
    let n = (groups.len() / 16).min(count as usize);
    let mut need = if n < count as usize { EBarrierNeed::Memory } else { EBarrierNeed::None };
    for gi in 0..n {
        let kind = frame::rd::u32_at(groups, gi * 16);
        let b = a.bytes().unwrap_or(&[]);
        match kind {
            1 => {
                for chunk in b.as_chunks::<64>().0.iter() {
                    let resource = frame::rd::u64_at(chunk, 24);
                    let is_present = frame::rd::u32_at(chunk, 20) == 31;
                    on_resource(resource, is_present);
                    let sync = [frame::rd::u32_at(chunk, 0), frame::rd::u32_at(chunk, 4)];
                    let access = [frame::rd::u32_at(chunk, 8), frame::rd::u32_at(chunk, 12)];
                    need = merge_ebarrier_need(need, sync, access);
                }
            }
            2 => {
                for chunk in b.as_chunks::<40>().0.iter() {
                    on_resource(frame::rd::u64_at(chunk, 16), false);
                    let sync = [frame::rd::u32_at(chunk, 0), frame::rd::u32_at(chunk, 4)];
                    let access = [frame::rd::u32_at(chunk, 8), frame::rd::u32_at(chunk, 12)];
                    need = merge_ebarrier_need(need, sync, access);
                }
            }
            0 => {
                for chunk in b.as_chunks::<16>().0.iter() {
                    let sync = [frame::rd::u32_at(chunk, 0), frame::rd::u32_at(chunk, 4)];
                    let access = [frame::rd::u32_at(chunk, 8), frame::rd::u32_at(chunk, 12)];
                    need = merge_ebarrier_need(need, sync, access);
                }
            }
            _ => {
                need = EBarrierNeed::Memory;
            }
        }
    }
    (n, need)
}

/// Zero-allocation classifier over raw `Entry::BarrierGroupsFull` wire bytes (#227).
pub(crate) fn classify_ebarrier_groups_raw(args: &[u8]) -> EBarrierNeed {
    let mut a = frame::rd::Rd::new(args);
    let count = a.u32();
    let groups = a.bytes().unwrap_or(&[]);
    let n = (groups.len() / 16).min(count as usize);
    if count == 0 {
        return EBarrierNeed::None;
    }
    if n < count as usize {
        return EBarrierNeed::Memory;
    }
    let mut need = EBarrierNeed::None;
    for gi in 0..n {
        let kind = frame::rd::u32_at(groups, gi * 16);
        let b = a.bytes().unwrap_or(&[]);
        let Some(&stride) = frame::d3d::GroupBarrier::SIZES.get(kind as usize) else {
            return EBarrierNeed::Memory;
        };
        for chunk in b.chunks_exact(stride) {
            let sync = [frame::rd::u32_at(chunk, 0), frame::rd::u32_at(chunk, 4)];
            let access = [frame::rd::u32_at(chunk, 8), frame::rd::u32_at(chunk, 12)];
            need = merge_ebarrier_need(need, sync, access);
            if need == EBarrierNeed::Memory {
                return EBarrierNeed::Memory;
            }
        }
    }
    need
}

/// Combines a pending WAR execution-barrier stage pair into `slot` (#227).
#[inline]
pub(crate) fn merge_war(
    slot: &mut Option<(vk::PipelineStageFlags2, vk::PipelineStageFlags2)>,
    src: vk::PipelineStageFlags2,
    dst: vk::PipelineStageFlags2,
) {
    match slot {
        Some((s, d)) => {
            *s |= src;
            *d |= dst;
        }
        None => *slot = Some((src, dst)),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SyncScopes {
    /// Writes visible to `COMPUTE_SHADER`, deferred for `ALL_GRAPHICS` and `ALL_COMMANDS`.
    pub to_gfx: StageScope,
    /// Writes visible to `ALL_GRAPHICS`, deferred for `COMPUTE_SHADER` and `ALL_COMMANDS`.
    pub to_cs: StageScope,
    /// Writes visible to both `COMPUTE_SHADER` and `ALL_GRAPHICS`, deferred for `ALL_COMMANDS`.
    pub to_other: StageScope,
}

impl SyncScopes {
    #[inline]
    pub fn any(&self) -> bool {
        !self.to_gfx.0.is_empty() || !self.to_cs.0.is_empty() || !self.to_other.0.is_empty()
    }

    /// Whether `pre_op_precise` will emit a pending cross-stage barrier for `class`.
    ///
    /// INVARIANT (#336): Must match the `pending` dispatch in `pre_op_precise` so `gpuprof`
    /// `mode=op` does not emit empty `ALL_COMMANDS` timestamp marks when only `pending.to_other`
    /// is non-empty on draws or dispatches.
    #[inline]
    pub fn has_pending_for(&self, class: &str) -> bool {
        match class {
            "op: dispatch" | crate::INDIRECT_CLASS => !self.to_cs.0.is_empty(),
            "op: draw" => !self.to_gfx.0.is_empty(),
            _ => self.any(),
        }
    }

    #[inline]
    pub fn take_all(&mut self, since: &mut StageScope) -> StageScope {
        let src = or_scope(*since, or_scope(self.to_gfx, or_scope(self.to_cs, self.to_other)));
        *since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        *self = Self::default();
        src
    }

    #[inline]
    pub fn step_to_cs(&mut self, since: &mut StageScope) -> Option<vk::MemoryBarrier2<'static>> {
        let src = or_scope(*since, self.to_cs);
        if src.0.is_empty() {
            return None;
        }
        self.to_gfx = or_scope(self.to_gfx, *since);
        self.to_other = or_scope(self.to_other, self.to_cs);
        *since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        self.to_cs = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let mut dst_acc = if src == (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_WRITE) {
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE
        } else {
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::INDIRECT_COMMAND_READ
        };
        if src.1.contains(vk::AccessFlags2::TRANSFER_WRITE) {
            dst_acc |= vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT;
        }
        Some(
            vk::MemoryBarrier2::default()
                .src_stage_mask(src.0)
                .src_access_mask(src.1)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(dst_acc),
        )
    }

    #[inline]
    pub fn step_to_gfx(&mut self, since: &mut StageScope) -> Option<vk::MemoryBarrier2<'static>> {
        let src = or_scope(*since, self.to_gfx);
        if src.0.is_empty() {
            return None;
        }
        self.to_cs = or_scope(self.to_cs, *since);
        self.to_other = or_scope(self.to_other, self.to_gfx);
        *since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        self.to_gfx = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let mut dst_acc = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::INDIRECT_COMMAND_READ;
        if src.1.contains(vk::AccessFlags2::TRANSFER_WRITE) {
            dst_acc |= vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT;
        }
        Some(
            vk::MemoryBarrier2::default()
                .src_stage_mask(src.0)
                .src_access_mask(src.1)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
                .dst_access_mask(dst_acc),
        )
    }

    /// Flushes accumulated scopes targeting `dst_stage`, narrowing destination access masks when
    /// `dst_stage` is narrower than `ALL_COMMANDS`.
    #[inline]
    pub fn step_for(
        &mut self,
        since: &mut StageScope,
        dst_stage: vk::PipelineStageFlags2,
    ) -> (vk::MemoryBarrier2<'static>, bool) {
        let (src, acc) = self.take_all(since);
        let is_narrow = !src.intersects(vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::ALL_COMMANDS);
        let mut dst_acc = if dst_stage == vk::PipelineStageFlags2::COMPUTE_SHADER {
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::UNIFORM_READ
        } else if dst_stage == vk::PipelineStageFlags2::ALL_TRANSFER {
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE
        } else {
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::INDIRECT_COMMAND_READ
        };
        if acc.contains(vk::AccessFlags2::TRANSFER_WRITE) {
            dst_acc |= vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT;
        }
        let b = vk::MemoryBarrier2::default()
            .src_stage_mask(if src.is_empty() { vk::PipelineStageFlags2::TOP_OF_PIPE } else { src })
            .src_access_mask(acc)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_acc);
        (b, is_narrow)
    }

    #[inline]
    pub fn step_all(&mut self, since: &mut StageScope) -> (vk::MemoryBarrier2<'static>, bool) {
        self.step_for(since, vk::PipelineStageFlags2::ALL_COMMANDS)
    }
}

impl VulkanBackend {
    /// Stages and write accesses of an op class (the source scope of a later barrier).
    pub(crate) fn class_scope(class: &str) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        match class {
            "op: dispatch" => (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_WRITE),
            "op: draw" => (vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            "op: clear" | "op: copy" => (vk::PipelineStageFlags2::ALL_TRANSFER | vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            // indirect: the draw/dispatch it issues registers itself
            _ => (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        }
    }

    #[inline]
    fn emit_narrow_barrier(&mut self, cb: vk::CommandBuffer, b: vk::MemoryBarrier2<'_>) {
        let arr = [b];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&arr)) };
        self.sync.sync_stats.barriers += 1;
        self.sync.sync_stats.narrow_barriers += 1;
    }

    /// A barrier from everything recorded since the last one to every later command.
    pub(crate) fn barrier_since(&mut self, cb: vk::CommandBuffer) {
        let (b, is_narrow) = self.sync.sync_stats.pending.step_all(&mut self.sync.since);
        if is_narrow {
            self.sync.sync_stats.narrow_barriers += 1;
        }
        let arr = [b];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&arr)) };
        self.sync.sync_stats.barriers += 1;
    }
}

/// Pure predicate mirroring whether `pre_op_precise`/`pre_op_inner` or `exact_copy_due` will emit
/// barriers or copies for `class`, used to gate `gpuprof`'s `"sync: barriers + descriptor copies"`
/// mark (`#336`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pre_op_needs_sync_mark(
    precise: bool,
    class: &str,
    need_barrier: bool,
    after_barrier: bool,
    conflict: bool,
    has_war_barrier: bool,
    pending: &SyncScopes,
    desc_pending: bool,
    dirty: bool,
    att_hazard: bool,
    exact_due: bool,
) -> bool {
    if exact_due || desc_pending {
        return true;
    }
    if precise {
        need_barrier
            || after_barrier
            || conflict
            || class == "op: copy"
            || has_war_barrier
            || pending.has_pending_for(class)
            || att_hazard
    } else {
        dirty
    }
}

/// Whether `pre_op` should emit its `gpuprof` op timestamp mark for `class` (`#345`).
///
/// INVARIANT (#345): When `class == INDIRECT_CLASS` and `clamp_in_prologue` (`precise || direct`)
/// is true, the indirect clamp itself runs in `sync: clamp_prologue` and `execute_indirect` emits
/// no GPU commands on `cb` before `draw_call`/`dispatch_call` stamps its own mark. Omitting the
/// empty `INDIRECT_CLASS` mark avoids ~6,900 empty `ALL_COMMANDS` timestamp pairs in `gpuprof`.
#[inline]
pub(crate) fn pre_op_needs_op_mark(class: &str, clamp_in_prologue: bool) -> bool {
    !(class == crate::INDIRECT_CLASS && clamp_in_prologue)
}

impl VulkanBackend {
    /// Whether `pre_op` will emit a barrier, descriptor copy, or exact unaligned-view copy for
    /// `class` (`#336`). Called only when `self.marks_on` is true.
    pub(crate) fn pre_op_has_sync_work(&self, class: &'static str) -> bool {
        let att_hazard = if !self.sync.precise {
            false
        } else if class == "op: draw" {
            !self.same_pass()
                && self
                    .rec
                    .targets
                    .iter()
                    .chain(self.rec.depth_target.iter())
                    .any(|t| self.sync.att_written.contains(&t.resource))
        } else if class == "op: clear" {
            self.sync.clear_att.is_some_and(|a| self.sync.att_written.contains(&a))
        } else {
            false
        };
        pre_op_needs_sync_mark(
            self.sync.precise,
            class,
            self.sync.need_barrier,
            self.sync.after_barrier,
            self.sync.conflict,
            self.sync.war_barrier.is_some(),
            &self.sync.sync_stats.pending,
            !self.desc.pending.is_empty(),
            self.sync.dirty,
            att_hazard,
            self.desc.exact.any_due(),
        )
    }

    /// Precise sync. Descriptor writes are hoisted to the start of the current epoch (one copy batch,
    /// executed before the epoch's first op) unless an op of the epoch already read the slot: then a new
    /// epoch starts. Between ops, a global barrier only where the title put one (D3D12 barriers are
    /// required for UAV and state hazards), around copies, after internal writes, and between two
    /// draws/clears on the same image (which D3D12 orders by itself).
    pub(crate) fn pre_op_precise(&mut self, cb: vk::CommandBuffer, class: &'static str) -> vk::CommandBuffer {
        self.sync.sync_stats.ops += 1;
        let mut cb = cb;
        let is_copy = class == "op: copy";
        if is_copy && !self.sync.need_barrier && !self.sync.after_barrier {
            self.sync.sync_stats.copy_barriers += 1;
        }
        if is_copy || std::mem::take(&mut self.sync.after_barrier) {
            self.sync.need_barrier = true;
        }
        // A barrier point (or a descriptor conflict) starts a new epoch; its prologue holds the barrier,
        // the epoch's descriptor copies and its indirect-argument clamps.
        if self.sync.conflict || self.sync.need_barrier {
            // INVARIANT (#227): A full epoch barrier subsumes any pending WAR-only execution barrier.
            self.sync.war_barrier = None;
            if self.sync.conflict && !self.sync.need_barrier {
                self.sync.sync_stats.conflict_epochs += 1;
            }
            self.sync.conflict = false;
            self.end_pass(cb);
            if self.sync.direct && self.desc.pending.is_empty() {
                // Nothing to hoist: the barrier goes in line, in the same command buffer.
                self.inline_epoch(cb, class);
            } else {
                cb = self.flush_epoch(cb);
            }
        } else if let Some((src, dst)) = self.sync.war_barrier.take() {
            // INVARIANT (#227): Close any open indirect clamp prologue before a WAR execution
            // barrier so later indirect argument clamps cannot hoist ahead of earlier reads.
            self.close_clamps();
            self.end_pass(cb);
            self.emit_narrow_barrier(
                cb,
                vk::MemoryBarrier2::default()
                    .src_stage_mask(src)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(dst)
                    .dst_access_mask(vk::AccessFlags2::NONE),
            );
            self.sync.sync_stats.war_barriers += 1;
        }
        let mut b = None;
        // INVARIANT (#196): `INDIRECT_CLASS` runs the compute clamp prologue before issuing the
        // draw/dispatch; route it to `step_to_cs` (just like `"op: dispatch"`) rather than
        // falling into `_` (`ALL_COMMANDS` + `end_pass()`).
        match class {
            "op: dispatch" | crate::INDIRECT_CLASS if !self.sync.sync_stats.pending.to_cs.0.is_empty() => {
                b = self.sync.sync_stats.pending.step_to_cs(&mut self.sync.since);
            }
            "op: draw" if !self.sync.sync_stats.pending.to_gfx.0.is_empty() => {
                b = self.sync.sync_stats.pending.step_to_gfx(&mut self.sync.since);
            }
            "op: dispatch" | "op: draw" | crate::INDIRECT_CLASS => {}
            _ if self.sync.sync_stats.pending.any() => {
                self.end_pass(cb);
                self.barrier_since(cb);
            }
            _ => {}
        }
        if let Some(bar) = b {
            self.end_pass(cb);
            self.emit_narrow_barrier(cb, bar);
        }
        if !self.desc.pending.is_empty() {
            let total: u64 = self.desc.pending.iter().map(|w| u64::from(w.len)).sum();
            if self.desc.stage_head + total > STAGE_SIZE {
                self.note("descriptor staging ring overflow (writes dropped)", || format!("{total} bytes"));
                self.desc.pending.clear();
            }
            for w in std::mem::take(&mut self.desc.pending) {
                let at = self.desc.stage_head;
                unsafe { std::ptr::copy_nonoverlapping(w.data.as_ptr(), self.desc.stage.ptr.add(at as usize), w.len as usize) };
                self.desc.stage_head += u64::from(w.len);
                match self.sync.epoch_copies.last_mut() {
                    Some((b, l)) if *b == w.buf && l.src_offset + l.size == at && l.dst_offset + l.size == w.off => l.size += u64::from(w.len),
                    _ => self.sync.epoch_copies.push((w.buf, vk::BufferCopy { src_offset: at, dst_offset: w.off, size: u64::from(w.len) })),
                }
            }
        }
        let mut atts = [0u64; 9];
        let mut n_atts = 0usize;
        match class {
            "op: draw" => {
                for t in self.rec.targets.iter().chain(self.rec.depth_target.iter()) {
                    if n_atts < atts.len() {
                        atts[n_atts] = t.resource;
                        n_atts += 1;
                    }
                }
            }
            "op: clear" => {
                if let Some(a) = self.sync.clear_att.take() {
                    atts[0] = a;
                    n_atts = 1;
                }
            }
            _ => {}
        }
        let atts = &atts[..n_atts];
        let continuing = class == "op: draw" && self.same_pass();
        if continuing {
            // Same pass: Vulkan keeps primitive order for attachment writes, as D3D12 does.
            self.sync.sync_stats.merged_draws += 1;
        } else if atts.iter().any(|a| self.sync.att_written.contains(a)) {
            self.sync.sync_stats.attachment_barriers += 1;
            self.sync.att_written.clear();
            self.end_pass(cb);
            // Attachment to attachment (draws, clears): only the graphics/transfer stages.
            let st = vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::ALL_TRANSFER;
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(st)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(st)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
            self.sync.sync_stats.barriers += 1;
        }
        self.sync.att_written.extend(atts.iter().copied());
        let (st, acc) = Self::class_scope(class);
        self.sync.since.0 |= st;
        self.sync.since.1 |= acc;
        self.sync.body_ops += 1;
        if is_copy {
            self.sync.after_barrier = true;
        }
        // Drained, not taken: both sets keep their capacity from op to op.
        self.sync.epoch_reads.extend(self.sync.cur_reads.drain());
        cb
    }

    /// Precise with direct descriptors: a new epoch without a new command buffer (the barrier
    /// against everything recorded since the last one, in line).
    pub(crate) fn inline_epoch(&mut self, cb: vk::CommandBuffer, class: &str) {
        self.close_clamps();
        self.sync.sync_stats.epochs += 1;
        match class {
            "op: dispatch" | crate::INDIRECT_CLASS => {
                if let Some(b) = self.sync.sync_stats.pending.step_to_cs(&mut self.sync.since) {
                    self.emit_narrow_barrier(cb, b);
                }
            }
            "op: draw" => {
                if let Some(b) = self.sync.sync_stats.pending.step_to_gfx(&mut self.sync.since) {
                    self.emit_narrow_barrier(cb, b);
                }
            }
            _ if !self.sync.since.0.is_empty() || self.sync.sync_stats.pending.any() => {
                self.barrier_since(cb);
            }
            _ => {}
        }
        self.sync.epoch_reads.clear();
        self.sync.att_written.clear();
        self.sync.need_barrier = false;
        self.sync.body_ops = 0;
    }

    /// Precise: closes the epoch of `body` (its prologue: barrier, descriptor copies, barrier; then
    /// the body) and opens a new one.
    pub(crate) fn flush_epoch(&mut self, body: vk::CommandBuffer) -> vk::CommandBuffer {
        self.close_epoch(body);
        let cb = self.vk.new_cb();
        self.sync.bound.0 = vk::CommandBuffer::null();
        self.sync.cb = Some(cb);
        self.ts(cb);
        self.sync.cb_gen += 1;
        self.mark(cb, "other (list start, non-op commands)");
        cb
    }

    pub(crate) fn close_epoch(&mut self, body: vk::CommandBuffer) {
        self.close_clamps();
        self.sync.sync_stats.epochs += 1;
        self.end_pass(body);
        let copies = std::mem::take(&mut self.sync.epoch_copies);
        let clamps = std::mem::take(&mut self.sync.epoch_clamps);
        let body_ops = std::mem::take(&mut self.sync.body_ops);
        unsafe {
            self.mark(body, "end");
            self.ts(body);
            self.vk.end(body);
            // An empty epoch with nothing to copy or clamp needs no prologue: the next one's barrier
            // covers everything recorded since the last barrier (`since`).
            if body_ops == 0 && copies.is_empty() && clamps.is_empty() {
                self.sync.sync_stats.skipped_prologues += 1;
                self.sync.ended.push(body);
            } else {
                let pro = self.vk.new_cb();
                self.ts(pro);
                self.sync.cb_gen += 1;
                self.mark(pro, "sync: epoch prologue (barriers, descriptor copies, clamps)");
                // Prologue k runs after body k-1: order it (and earlier unsynchronised work) first.
                let ran = !self.sync.since.0.is_empty() || self.sync.sync_stats.pending.any();
                if ran {
                    self.barrier_since(pro);
                }
                if !copies.is_empty() || !clamps.is_empty() {
                    let mut by_buf: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> = vec![];
                    for (b, c) in copies {
                        match by_buf.iter_mut().find(|x| x.0 == b) {
                            Some(x) => x.1.push(c),
                            None => by_buf.push((b, vec![c])),
                        }
                    }
                    for (buf, regions) in by_buf {
                        self.vk.cmd_copy_buffer(pro, self.desc.stage.buf, buf, &regions);
                        self.sync.since.0 |= vk::PipelineStageFlags2::COPY;
                        self.sync.since.1 |= vk::AccessFlags2::TRANSFER_WRITE;
                    }
                    if !clamps.is_empty() {
                        self.vk.cmd_bind_pipeline(pro, vk::PipelineBindPoint::COMPUTE, self.pipes.clamp.0);
                        self.emit_clamps(pro, &clamps);
                        self.sync.since.0 |= vk::PipelineStageFlags2::COMPUTE_SHADER;
                        self.sync.since.1 |= vk::AccessFlags2::SHADER_WRITE;
                    }
                    self.barrier_since(pro);
                }
                self.mark(pro, "end");
                self.ts(pro);
                self.vk.end(pro);
                self.sync.ended.push(pro);
                self.sync.ended.push(body);
            }
        }
        self.sync.epoch_reads.clear();
        self.sync.att_written.clear();
        self.sync.need_barrier = false;
        self.sync.war_barrier = None;
    }

    pub(crate) fn pro_uav_overlaps(&self, base: u64, arg_size: u64, count: Option<(u64, u64)>) -> bool {
        !self.sync.pro_root_uavs.is_empty()
            && self.sync.pro_root_uavs.iter().any(|&u| {
                (u >= base && u < base.saturating_add(arg_size)) || count.is_some_and(|(cb, csz)| u >= cb && u < cb.saturating_add(csz))
            })
    }

    /// Splits the open clamp prologue locally when a prior shader root-UAV write in this epoch
    /// overlaps the indirect op's argument or count buffer (`overlaps_uav`), ordering subsequent
    /// indirect clamps after a `SHADER_WRITE -> COMPUTE_SHADER` barrier without disturbing carry state.
    pub(crate) fn split_clamp_prologue(&mut self, mut cb: vk::CommandBuffer, overlaps_uav: bool) -> (vk::CommandBuffer, bool) {
        if overlaps_uav && self.sync.clamp_pro.is_some() && self.sync.epoch_copies.is_empty() {
            self.close_clamps();
            self.end_pass(cb);
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
            self.sync.sync_stats.barriers += 1;
            cb = self.sync.cb.unwrap_or(cb);
        }
        self.clamp_prologue(cb)
    }

    /// Direct mode: the command buffer that holds this epoch's ExecuteIndirect argument clamps, the
    /// clamp pipeline bound. The first clamp of an epoch ends the current command buffer there and
    /// puts the prologue between it and a new one for the rest of the epoch; later clamps of the epoch
    /// go into the same prologue, and `close_clamps` ends it at the next barrier point with one
    /// compute-to-indirect barrier. As the staged mode's epoch prologue (`close_epoch`), and as D3D12
    /// requires: the arguments are final at the epoch's barrier (an earlier writer needs a transition
    /// to INDIRECT_ARGUMENT), so every clamp of the epoch may run right after it. An inline clamp
    /// instead cost every indirect op a compute dispatch, a CS-to-indirect drain, the end of its
    /// render pass and an attachment barrier for the next draw (learnings perf-spikes.md, hand-off 6).
    /// Returns the buffer to record the clamp dispatch into (not `self.cb`) and whether it is `cb`
    /// itself (the in-line fallback: the caller then orders the clamp before the op with a barrier).
    pub(crate) fn clamp_prologue(&mut self, cb: vk::CommandBuffer) -> (vk::CommandBuffer, bool) {
        if let Some(p) = self.sync.clamp_pro {
            return (p, false);
        }
        unsafe {
            if !self.sync.epoch_copies.is_empty() {
                // Deliberate fallback: this epoch's descriptor copies go before `cb` (close_epoch),
                // so a prologue after part of it would split the epoch from its copies. Direct mode
                // stages copies only for buffers without a CPU mapping (`queue_write`); counted.
                self.note("ExecuteIndirect clamp in line (the epoch has staged descriptor copies)", String::new);
                self.end_pass(cb);
                self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipes.clamp.0);
                self.sync.bound.0 = vk::CommandBuffer::null();
                return (cb, true);
            }
            self.end_pass(cb);
            self.mark(cb, "end");
            self.ts(cb);
            self.vk.end(cb);
            self.sync.ended.push(cb);
            let pro = self.vk.new_cb();
            self.sync.cb_gen += 1;
            self.sync.clamp_pro_gen = self.sync.cb_gen;
            self.mark_gen(pro, "sync: clamp_prologue", self.sync.clamp_pro_gen);
            if self.d.has_debug_labels() {
                self.vk.cmd_begin_debug_label(pro, c"sync: clamp_prologue", [0.95, 0.55, 0.15, 1.0]);
            }
            self.vk.cmd_bind_pipeline(pro, vk::PipelineBindPoint::COMPUTE, self.pipes.clamp.0);
            // Its place in submission order is taken now; it is ended before the list is.
            self.sync.ended.push(pro);
            let body = self.vk.new_cb();
            self.sync.bound.0 = vk::CommandBuffer::null();
            self.sync.cb = Some(body);
            self.ts(body);
            self.sync.cb_gen += 1;
            self.mark(body, "other (list start, non-op commands)");
            self.sync.clamp_pro = Some(pro);
            self.sync.pro_root_uavs.clear();
            self.sync.sync_stats.clamp_prologues += 1;
            (pro, false)
        }
    }

    /// `VKB_CLAMP_VERIFY=1` (gpu-hints #5): an indirect dispatch whose arguments a draw or dispatch
    /// of its epoch may have written after the epoch's clamp prologue read them gets a check right
    /// before it, in a command buffer of its own (as `clamp_prologue`, so the body's bindings and push
    /// constants stay untouched): clamp.comp in verify mode compares the record as it is now with the
    /// prologue's copy and reports a difference (clampreport.rs, why 64). Writes nothing the op reads.
    /// Owner up-ports-2; removal: once the count is answered (kept as a debug switch while the
    /// clamp's placement is open).
    pub(crate) fn verify_clamp(&mut self, cb: vk::CommandBuffer, pc: &[u8; 32]) {
        let mut v = *pc;
        let kind = u32::from_le_bytes(v[16..20].try_into().unwrap()) | 16;
        v[16..20].copy_from_slice(&kind.to_le_bytes());
        unsafe {
            self.end_pass(cb);
            self.mark(cb, "end");
            self.ts(cb);
            self.vk.end(cb);
            self.sync.ended.push(cb);
            let check = self.vk.new_cb();
            // Everything before it (the epoch's writes) done and visible to its reads.
            self.barrier_all(check);
            self.vk.cmd_bind_pipeline(check, vk::PipelineBindPoint::COMPUTE, self.pipes.clamp.0);
            self.vk.cmd_push_constants(check, self.pipes.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, &v);
            self.vk.cmd_dispatch(check, 1, 1, 1);
            self.vk.end(check);
            self.sync.ended.push(check);
            let body = self.vk.new_cb();
            self.sync.bound.0 = vk::CommandBuffer::null();
            self.sync.cb = Some(body);
            self.ts(body);
            self.sync.cb_gen += 1;
            self.mark(body, "other (list start, non-op commands)");
        }
        self.sync.sync_stats.clamp_verifies += 1;
    }

    /// Queues an indirect clamp into the open clamp prologue (batched at `close_clamps`), or runs it
    /// in line immediately when the epoch already has staged descriptor copies.
    pub(crate) fn record_clamp(&mut self, pro: vk::CommandBuffer, inline: bool, pc: &[u8; 32]) {
        if inline {
            unsafe {
                self.vk.cmd_push_constants(pro, self.pipes.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, pc);
                self.vk.cmd_dispatch(pro, 1, 1, 1);
            }
            self.clamp_barrier(pro);
        } else {
            self.sync.epoch_clamps.push(*pc);
        }
    }

    /// Ends the open clamp prologue (at a barrier point or the list's end): one barrier makes its
    /// clamps' writes visible to the indirect reads of the epoch's ops.
    /// The epoch's clamps are one dispatch (`emit_clamps`, `clampbatch.rs`, O42). This recorder keeps
    /// the prologue command buffer: a real command buffer cannot be patched after later ops follow it,
    /// so the body-recorded clamp site of `live/execworker.rs` is not available here.
    pub(crate) fn close_clamps(&mut self) {
        let Some(pro) = self.sync.clamp_pro.take() else { return };
        let clamps = std::mem::take(&mut self.sync.epoch_clamps);
        self.emit_clamps(pro, &clamps);
        self.sync.epoch_clamps = clamps;
        self.sync.epoch_clamps.clear();
        self.sync.pro_root_uavs.clear();
        self.clamp_barrier(pro);
        if self.d.has_debug_labels() {
            unsafe { self.vk.cmd_end_debug_label(pro) };
        }
        self.mark_gen(pro, "end", self.sync.clamp_pro_gen);
        self.vk.end(pro);
    }

    /// Records the clamp dispatch of `records` into `pro` (the clamp pipeline bound): one record as its
    /// own push constants, two or more as one table dispatch of `ceil(n / 64)` groups
    /// (`clampbatch.rs`, O42; `close_epoch`'s staged mode ran one `Dispatch(1, 1, 1)` a record
    /// before). Without a scratch buffer to stage a table in, or past the clamp ring, one dispatch a
    /// record as before.
    pub(crate) fn emit_clamps(&mut self, pro: vk::CommandBuffer, records: &[[u8; 32]]) {
        let mut head = self.pipes.clamp_tags.job_head;
        if head + records.len() as u64 > crate::SCRATCH_SLOTS {
            head = 0;
        }
        let dst = self.pipes.scratch.as_ref().map(|s| crate::clampbatch::TableDst { ptr: s.ptr, addr: s.addr, head });
        // SAFETY: `scratch` maps the clamp ring; `head` was wrapped so the table fits it.
        let plan = unsafe { crate::clampbatch::stage(records, dst) };
        let Some(plan) = plan else { return };
        let push = |me: &Self, pc: &[u8; 32]| unsafe { me.vk.cmd_push_constants(pro, me.pipes.clamp.1, vk::ShaderStageFlags::COMPUTE, 0, pc) };
        unsafe {
            match &plan {
                crate::clampbatch::Plan::One(pc) => {
                    push(self, pc);
                    self.vk.cmd_dispatch(pro, 1, 1, 1);
                }
                crate::clampbatch::Plan::Table { push: pc, n } => {
                    self.pipes.clamp_tags.job_head = head + u64::from(*n);
                    push(self, pc);
                    self.vk.cmd_dispatch(pro, crate::clampbatch::groups(*n as usize), 1, 1);
                }
                crate::clampbatch::Plan::Each(_) => {
                    for pc in records {
                        push(self, pc);
                        self.vk.cmd_dispatch(pro, 1, 1, 1);
                    }
                }
            }
        }
        self.sync.sync_stats.clamp_dispatches += plan.dispatches() as u64;
    }

    /// Clamp writes (compute) before indirect argument reads.
    pub(crate) fn clamp_barrier(&mut self, cb: vk::CommandBuffer) {
        let b = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
            .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)];
        unsafe { self.vk.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
        self.sync.sync_stats.barriers += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_draw_defers_cs_and_dispatch_defers_gfx_with_to_other_preserved() {
        let mut since = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        let mut pending = SyncScopes::default();

        // Draw writes color -> draw barrier narrows dst to ALL_GRAPHICS and defers CS visibility.
        let gfx_scope = VulkanBackend::class_scope("op: draw");
        since = or_scope(since, gfx_scope);
        let b1 = pending.step_to_gfx(&mut since).expect("draw barrier");
        assert_eq!(b1.dst_stage_mask, vk::PipelineStageFlags2::ALL_GRAPHICS);
        assert_eq!(pending.to_cs, gfx_scope);
        assert_eq!(pending.to_gfx.0, vk::PipelineStageFlags2::NONE);
        assert_eq!(since.0, vk::PipelineStageFlags2::NONE);

        // Next dispatch sees deferred gfx write and emits COMPUTE_SHADER barrier; original gfx write moves to `to_other`.
        let cs_scope = VulkanBackend::class_scope("op: dispatch");
        since = or_scope(since, cs_scope);
        let b2 = pending.step_to_cs(&mut since).expect("dispatch barrier");
        assert_eq!(b2.dst_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert!(b2.src_stage_mask.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
        assert!(b2.src_stage_mask.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert_eq!(pending.to_gfx, cs_scope);
        assert_eq!(pending.to_other, gfx_scope);
        assert_eq!(pending.to_cs.0, vk::PipelineStageFlags2::NONE);

        // Subsequent copy / ALL_COMMANDS flush synchronizes BOTH `to_gfx` and `to_other`.
        let (b3, is_narrow) = pending.step_all(&mut since);
        assert!(!is_narrow);
        assert_eq!(b3.dst_stage_mask, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert!(b3.src_stage_mask.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
        assert!(b3.src_stage_mask.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(!pending.any());
        assert_eq!(since.0, vk::PipelineStageFlags2::NONE);
    }

    #[test]
    fn narrow_compute_only_fast_path_uses_shader_rw_and_defers_gfx() {
        let cs_scope = VulkanBackend::class_scope("op: dispatch");
        let mut since = cs_scope;
        let mut pending = SyncScopes::default();

        let b = pending.step_to_cs(&mut since).expect("compute barrier");
        assert_eq!(b.src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b.src_access_mask, vk::AccessFlags2::SHADER_WRITE);
        assert_eq!(b.dst_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(b.dst_access_mask, vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        assert_eq!(pending.to_gfx, cs_scope);
        assert!(pending.to_cs.0.is_empty());
        assert!(since.0.is_empty());

        // Second compute dispatch with no writes since and empty `to_cs` emits no redundant barrier.
        assert!(pending.step_to_cs(&mut since).is_none());
    }

    #[test]
    fn step_for_narrows_destination_stage_and_access_masks() {
        let mut since = VulkanBackend::class_scope("op: dispatch");
        let mut pending = SyncScopes::default();
        let (b_cs, is_narrow) = pending.step_for(&mut since, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert!(is_narrow);
        assert_eq!(b_cs.dst_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(
            b_cs.dst_access_mask,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::UNIFORM_READ
        );

        let mut since_tr = VulkanBackend::class_scope("op: copy");
        let (b_tr, _) = pending.step_for(&mut since_tr, vk::PipelineStageFlags2::ALL_TRANSFER);
        assert_eq!(b_tr.dst_stage_mask, vk::PipelineStageFlags2::ALL_TRANSFER);
        assert!(b_tr.dst_access_mask.contains(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE));
    }

    fn push_wire_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(bytes);
    }

    fn encode_barrier_groups_wire(groups: &[frame::d3d::BarrierGroup]) -> Vec<u8> {
        let mut meta = Vec::new();
        for g in groups {
            meta.extend_from_slice(&g.kind.to_le_bytes());
            meta.extend_from_slice(&(g.barriers.len() as u32).to_le_bytes());
            meta.extend_from_slice(&0u64.to_le_bytes());
        }
        let mut args = Vec::new();
        args.extend_from_slice(&(groups.len() as u32).to_le_bytes());
        push_wire_bytes(&mut args, &meta);
        for g in groups {
            let mut blob = Vec::new();
            for b in &g.barriers {
                match *b {
                    frame::d3d::GroupBarrier::Global { sync, access } => {
                        blob.extend_from_slice(&sync[0].to_le_bytes());
                        blob.extend_from_slice(&sync[1].to_le_bytes());
                        blob.extend_from_slice(&access[0].to_le_bytes());
                        blob.extend_from_slice(&access[1].to_le_bytes());
                    }
                    frame::d3d::GroupBarrier::Texture { sync, access, layout, resource, subresources } => {
                        let mut rec = [0u8; 64];
                        rec[0..4].copy_from_slice(&sync[0].to_le_bytes());
                        rec[4..8].copy_from_slice(&sync[1].to_le_bytes());
                        rec[8..12].copy_from_slice(&access[0].to_le_bytes());
                        rec[12..16].copy_from_slice(&access[1].to_le_bytes());
                        rec[16..20].copy_from_slice(&layout[0].to_le_bytes());
                        rec[20..24].copy_from_slice(&layout[1].to_le_bytes());
                        rec[24..32].copy_from_slice(&resource.to_le_bytes());
                        for (idx, s) in subresources.iter().enumerate() {
                            rec[32 + idx * 4..36 + idx * 4].copy_from_slice(&s.to_le_bytes());
                        }
                        blob.extend_from_slice(&rec);
                    }
                    frame::d3d::GroupBarrier::Buffer { sync, access, resource, offset, size } => {
                        let mut rec = [0u8; 40];
                        rec[0..4].copy_from_slice(&sync[0].to_le_bytes());
                        rec[4..8].copy_from_slice(&sync[1].to_le_bytes());
                        rec[8..12].copy_from_slice(&access[0].to_le_bytes());
                        rec[12..16].copy_from_slice(&access[1].to_le_bytes());
                        rec[16..24].copy_from_slice(&resource.to_le_bytes());
                        rec[24..32].copy_from_slice(&offset.to_le_bytes());
                        rec[32..40].copy_from_slice(&size.to_le_bytes());
                        blob.extend_from_slice(&rec);
                    }
                }
            }
            push_wire_bytes(&mut args, &blob);
        }
        args
    }

    #[test]
    fn classify_ebarrier_raw_matches_decoded_and_handles_edge_cases() {
        use frame::d3d::{BarrierGroup, GroupBarrier};

        // 1. SyncNone + ReadToRead -> None
        let g_none = vec![
            BarrierGroup {
                kind: 1,
                barriers: vec![GroupBarrier::Texture {
                    resource: 1,
                    sync: [0, 0x1000],
                    access: [EBARRIER_NO_ACCESS, 0x10],
                    layout: [0, 3],
                    subresources: [0; 6],
                }],
            },
            BarrierGroup {
                kind: 2,
                barriers: vec![GroupBarrier::Buffer {
                    resource: 2,
                    sync: [0x1000, 0x200],
                    access: [0x80, 0x800],
                    offset: 0,
                    size: 64,
                }],
            },
        ];
        assert_eq!(classify_ebarrier_groups(&g_none), EBarrierNeed::None);
        assert_eq!(classify_ebarrier_groups_raw(&encode_barrier_groups_wire(&g_none)), EBarrierNeed::None);

        // 2. WarOnly + SyncNone -> WarOnly with combined stages
        let g_war = vec![
            BarrierGroup {
                kind: 0,
                barriers: vec![GroupBarrier::Global { sync: [0, 0x80], access: [0, 0x10] }],
            },
            BarrierGroup {
                kind: 2,
                barriers: vec![GroupBarrier::Buffer {
                    resource: 3,
                    sync: [0x10, 0x80],
                    access: [0x80, 0x10],
                    offset: 0,
                    size: 64,
                }],
            },
        ];
        let expected_war = EBarrierNeed::WarOnly {
            src: vk::PipelineStageFlags2::FRAGMENT_SHADER,
            dst: vk::PipelineStageFlags2::COMPUTE_SHADER,
        };
        assert_eq!(classify_ebarrier_groups(&g_war), expected_war);
        assert_eq!(classify_ebarrier_groups_raw(&encode_barrier_groups_wire(&g_war)), expected_war);

        // 3. WarOnly + WriteBefore -> Memory
        let mut g_mixed = g_war;
        g_mixed.push(BarrierGroup {
            kind: 2,
            barriers: vec![GroupBarrier::Buffer {
                resource: 4,
                sync: [0x80, 0x1000],
                access: [0x10, 0x80],
                offset: 0,
                size: 64,
            }],
        });
        assert_eq!(classify_ebarrier_groups(&g_mixed), EBarrierNeed::Memory);
        assert_eq!(classify_ebarrier_groups_raw(&encode_barrier_groups_wire(&g_mixed)), EBarrierNeed::Memory);

        // 4. COMMON (0x0) with non-zero sync -> conservative Memory
        let g_common = vec![BarrierGroup {
            kind: 1,
            barriers: vec![GroupBarrier::Texture {
                resource: 5,
                sync: [0x80, 0x1000],
                access: [0, 0x80],
                layout: [0, 1],
                subresources: [0; 6],
            }],
        }];
        assert_eq!(classify_ebarrier_groups(&g_common), EBarrierNeed::Memory);
        assert_eq!(classify_ebarrier_groups_raw(&encode_barrier_groups_wire(&g_common)), EBarrierNeed::Memory);

        // 5. Truncated count/wire bytes or unknown group kind -> conservative Memory
        let mut trunc = Vec::new();
        trunc.extend_from_slice(&2u32.to_le_bytes()); // claims 2 groups, provides 0
        push_wire_bytes(&mut trunc, &[]);
        assert_eq!(classify_ebarrier_groups_raw(&trunc), EBarrierNeed::Memory);

        let unknown_kind = vec![BarrierGroup { kind: 99, barriers: vec![] }];
        assert_eq!(classify_ebarrier_groups_raw(&encode_barrier_groups_wire(&unknown_kind)), EBarrierNeed::Memory);
    }

    #[test]
    fn d3d12_sync_to_vk_maps_known_bits_and_falls_back_on_unknown() {
        assert_eq!(d3d12_sync_to_vk(0x80), vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(
            d3d12_sync_to_vk(0x1000),
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER
        );
        assert_eq!(d3d12_sync_to_vk(0x200), vk::PipelineStageFlags2::ALL_TRANSFER);
        assert!(d3d12_sync_to_vk(0x8000_0000).contains(vk::PipelineStageFlags2::ALL_COMMANDS));
        assert!(d3d12_sync_to_vk(0x0010_0000).contains(vk::PipelineStageFlags2::ALL_COMMANDS));
    }

    #[test]
    fn res_barrier_needed_elides_begin_only_and_read_to_read_only_when_skip_rr() {
        use frame::d3d::ResBarrier;

        let begin_only = ResBarrier::Transition { resource: 1, subresource: 0, before: 0x8, after: 0x80, flags: 1 };
        let rr = ResBarrier::Transition { resource: 1, subresource: 0, before: 0x40, after: 0x80, flags: 0 };
        let write_to_read = ResBarrier::Transition { resource: 1, subresource: 0, before: 0x8, after: 0x80, flags: 0 };
        let uav = ResBarrier::Uav { resource: 2 };
        let alias = ResBarrier::Aliasing { before: 3, after: 4 };

        assert!(!res_barrier_needed(begin_only, true));
        assert!(!res_barrier_needed(rr, true));
        assert!(res_barrier_needed(write_to_read, true));
        assert!(res_barrier_needed(uav, true));
        assert!(res_barrier_needed(alias, true));

        assert!(res_barrier_needed(begin_only, false));
        assert!(res_barrier_needed(rr, false));
    }

    #[test]
    fn scan_ebarrier_groups_raw_collects_objects_and_present_after_memory_need() {
        use frame::d3d::{BarrierGroup, GroupBarrier};

        let groups = vec![
            BarrierGroup {
                kind: 2,
                barriers: vec![GroupBarrier::Buffer {
                    resource: 0x100,
                    sync: [0x80, 0x1000],
                    access: [0x10, 0x80], // WriteBefore -> Memory
                    offset: 0,
                    size: 64,
                }],
            },
            BarrierGroup {
                kind: 1,
                barriers: vec![GroupBarrier::Texture {
                    resource: 0x200,
                    sync: [0x1000, 0x200],
                    access: [0x80, 0x80],
                    layout: [4, 31], // PRESENT layout=31 AFTER Memory was already set
                    subresources: [0; 6],
                }],
            },
        ];
        let wire = encode_barrier_groups_wire(&groups);
        let mut objs = Vec::new();
        let mut presents = Vec::new();
        let (n, need) = scan_ebarrier_groups_raw(&wire, |o, p| {
            objs.push(o);
            if p {
                presents.push(o);
            }
        });
        assert_eq!(n, 2);
        assert_eq!(need, classify_ebarrier_groups_raw(&wire));
        assert_eq!(need, EBarrierNeed::Memory);
        assert_eq!(objs, vec![0x100, 0x200]);
        assert_eq!(presents, vec![0x200]);
    }

    #[test]
    fn sync_scopes_has_pending_for_ignores_to_other_on_draw_and_dispatch_336() {
        let mut pending = SyncScopes::default();
        let mut since = (vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
        assert!(pending.step_to_cs(&mut since).is_some());
        // After step_to_cs, to_gfx is non-empty; step_to_gfx moves it to to_other and clears to_gfx.
        assert!(pending.step_to_gfx(&mut since).is_some());
        assert!(pending.to_cs.0.is_empty());
        assert!(pending.to_gfx.0.is_empty());
        assert!(!pending.to_other.0.is_empty());
        assert!(pending.any());

        // Draws, dispatches, and indirects do not flush `to_other` in `pre_op_precise`.
        assert!(!pending.has_pending_for("op: draw"));
        assert!(!pending.has_pending_for("op: dispatch"));
        assert!(!pending.has_pending_for(crate::INDIRECT_CLASS));
        // Other ops (`clear`, `copy`) flush `pending.any()` via `barrier_since`.
        assert!(pending.has_pending_for("op: clear"));
        assert!(pending.has_pending_for("op: copy"));

        // Re-populate `to_cs` only: dispatch/indirect see it, draw does not.
        pending.to_cs = (vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::SHADER_WRITE);
        assert!(pending.has_pending_for("op: dispatch"));
        assert!(pending.has_pending_for(crate::INDIRECT_CLASS));
        assert!(!pending.has_pending_for("op: draw"));

        // Re-populate `to_gfx` only: draw sees it, dispatch/indirect do not.
        pending.to_cs = (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE);
        pending.to_gfx = (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_WRITE);
        assert!(pending.has_pending_for("op: draw"));
        assert!(!pending.has_pending_for("op: dispatch"));
        assert!(!pending.has_pending_for(crate::INDIRECT_CLASS));
    }

    #[test]
    fn pre_op_needs_sync_mark_matches_precise_and_non_precise_paths_336() {
        let to_other_only = SyncScopes {
            to_other: (vk::PipelineStageFlags2::ALL_GRAPHICS, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
            ..Default::default()
        };

        // Precise mode: persistent `to_other` + `dirty` alone must NOT emit a sync mark on draw/dispatch.
        assert!(!pre_op_needs_sync_mark(
            true, "op: draw", false, false, false, false, &to_other_only, false, true, false, false
        ));
        assert!(!pre_op_needs_sync_mark(
            true, "op: dispatch", false, false, false, false, &to_other_only, false, true, false, false
        ));
        // WAR barrier, attachment hazard, exact copies, and copies DO emit a sync mark.
        assert!(pre_op_needs_sync_mark(
            true, "op: draw", false, false, false, true, &to_other_only, false, false, false, false
        ));
        assert!(pre_op_needs_sync_mark(
            true, "op: draw", false, false, false, false, &to_other_only, false, false, true, false
        ));
        assert!(pre_op_needs_sync_mark(
            true, "op: dispatch", false, false, false, false, &to_other_only, false, false, false, true
        ));
        assert!(pre_op_needs_sync_mark(
            true, "op: copy", false, false, false, false, &SyncScopes::default(), false, false, false, false
        ));
        // Non-precise mode (`pre_op_inner`): depends on `dirty`, `desc_pending`, or `exact_due`.
        assert!(!pre_op_needs_sync_mark(
            false, "op: draw", true, true, true, true, &to_other_only, false, false, true, false
        ));
        assert!(pre_op_needs_sync_mark(
            false, "op: draw", false, false, false, false, &SyncScopes::default(), false, true, false, false
        ));
    }

    #[test]
    fn pre_op_needs_op_mark_skips_prologue_deferred_indirect_345() {
        // Deferred indirect clamps (precise or direct mode) emit no GPU commands on `cb` before
        // `draw_call`/`dispatch_call` stamps its own mark; the clamp itself is stamped in
        // `sync: clamp_prologue`.
        assert!(!pre_op_needs_op_mark(crate::INDIRECT_CLASS, true));
        // Inline-clamp mode (neither precise nor direct) dispatches clamp on `cb` and keeps its mark.
        assert!(pre_op_needs_op_mark(crate::INDIRECT_CLASS, false));
        // Normal draw/dispatch/copy/clear ops always emit their op mark.
        for class in ["op: draw", "op: dispatch", "op: copy", "op: clear"] {
            assert!(pre_op_needs_op_mark(class, true), "{class} deferred");
            assert!(pre_op_needs_op_mark(class, false), "{class} inline");
        }
    }

    #[test]
    fn compute_barrier_sanitizer_strips_graphics_stages_and_accesses_264() {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};

        // Pure graphics stage degrades to ALL_COMMANDS (never NONE).
        assert_eq!(sanitize_compute_stage2(S::ALL_GRAPHICS), S::ALL_COMMANDS);
        assert_eq!(sanitize_compute_stage2(S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT), S::ALL_COMMANDS);
        // NONE stays NONE.
        assert_eq!(sanitize_compute_stage2(S::NONE), S::NONE);
        // Mixed compute + graphics keeps only compute/transfer/indirect/AS stages.
        let mixed = S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::DRAW_INDIRECT | S::ALL_TRANSFER | S::ACCELERATION_STRUCTURE_BUILD_KHR;
        let cleaned = sanitize_compute_stage2(mixed);
        assert_eq!(cleaned, S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::ALL_TRANSFER | S::ACCELERATION_STRUCTURE_BUILD_KHR);
        assert!(!cleaned.intersects(GRAPHICS_ONLY_STAGES2));

        // MemoryBarrier2 sanitization strips graphics access bits and clears accesses on TOP_OF_PIPE.
        let b = sanitize_compute_memory_barrier2(
            vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_GRAPHICS | S::ALL_TRANSFER)
                .src_access_mask(A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_GRAPHICS)
                .dst_access_mask(A::VERTEX_ATTRIBUTE_READ | A::SHADER_READ | A::INDIRECT_COMMAND_READ),
        );
        assert_eq!(b.src_stage_mask, S::ALL_TRANSFER);
        assert_eq!(b.src_access_mask, A::TRANSFER_WRITE);
        assert_eq!(b.dst_stage_mask, S::ALL_COMMANDS);
        assert_eq!(b.dst_access_mask, A::SHADER_READ | A::INDIRECT_COMMAND_READ);

        let top = sanitize_compute_memory_barrier2(
            vk::MemoryBarrier2::default()
                .src_stage_mask(S::TOP_OF_PIPE)
                .src_access_mask(A::SHADER_WRITE)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(A::SHADER_READ),
        );
        assert_eq!(top.src_access_mask, A::NONE);
        assert_eq!(top.dst_access_mask, A::SHADER_READ);

        // d3d12_sync_to_vk_for_queue never emits graphics-only stages on Compute.
        for bit in [0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000, 0x8000, 0x0080_0000, 0x0100_0000] {
            let st = d3d12_sync_to_vk_for_queue(bit, crate::tape::QueueFamilyKind::Compute);
            assert!(!st.intersects(GRAPHICS_ONLY_STAGES2), "bit {bit:#x} leaked graphics stage {st:?}");
            assert!(!st.is_empty(), "bit {bit:#x} degraded to empty");
        }
    }
}

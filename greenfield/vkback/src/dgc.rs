//! `VK_EXT_device_generated_commands` (DGC) FFI, layout management, preprocess memory-requirement
//! cache, generation-gated token-stream / preprocess arenas, and telemetry (`#468`).
//!
//! # Ownership & Threading
//! - [`DgcDevice`] is immutable, `Send + Sync`, and owned by [`crate::dev::Dev`] (cloned into
//!   [`crate::tape::Fns`] so `vkback-rec*` replay threads invoke `vkCmdExecuteGeneratedCommandsEXT`
//!   without locks).
//! - [`DgcState`] is owned by [`crate::VulkanBackend`] on `vkback-live`. During Stage 1
//!   (`prepare_list_spec`), `vkback-live` populates the per-`(pipeline_id, DgcAction)` preprocess
//!   requirement cache and lazily creates the preprocess arenas using the queried memory-type mask.
//! - During Stage 2 (`live/execpar_run.rs`), workers hold an immutable `&DgcSnap` pointing at the
//!   active generation's arenas and allocate strictly disjoint token-stream chunks and aligned
//!   preprocess slices lock-free via atomic bump cursors.
//! - At `Present` (`live/present.rs`), [`DgcState::advance_frame`] stamps the active generation
//!   with the latest submission serial and rotates to a completed generation (never blocking).
//!
//! # RADV Implicit Preprocess Contract
//! // INVARIANT (#468): Use implicit preprocess only (`flags = 0`, `isPreprocessed = VK_FALSE`,
//! // `sequenceCountAddress = 0`, `indirectExecutionSet = 0`, `maxDrawCount = 1`). Never load or
//! // invoke `vkCmdPreprocessGeneratedCommandsEXT`, and guarantee every `Op::ExecuteDgc` owns a
//! // unique, aligned `preprocessAddress` slice (VUID 11142).

use crate::dev::{Buf, Dev};
use crate::fx::{FxNew, HashMap};
use ash::vk;
use std::ffi::{CStr, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// `VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT` (bit 38, `#468`).
pub(crate) const PIPELINE_CREATE_2_INDIRECT_BINDABLE_EXT: u64 = 0x40_0000_0000;
/// `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT` (bit 31, `#468`).
pub(crate) const BUFFER_USAGE_2_PREPROCESS_BUFFER_EXT: u64 = 0x8000_0000;
/// `VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT` (`#468`).
pub(crate) const STAGE_2_COMMAND_PREPROCESS_EXT: u64 = 0x0002_0000;
/// `VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT` (`#468`).
pub(crate) const ACCESS_2_COMMAND_PREPROCESS_READ_EXT: u64 = 0x0002_0000;

/// `clamp.comp` `raw_kind` flag bit instructing the shader to write only the exact action word
/// count (mesh 3, draw 4, indexed 5) into a DGC token-stream slot at `slot + 256` (`#468`).
pub(crate) const CLAMP_DGC_DST_BIT: u32 = 64;

const STRUCT_MEM_REQ_EXT: u32 = 1_000_572_002;
const STRUCT_GEN_INFO_EXT: u32 = 1_000_572_004;
const STRUCT_LAYOUT_CREATE_EXT: u32 = 1_000_572_006;
const STRUCT_LAYOUT_TOKEN_EXT: u32 = 1_000_572_007;
const STRUCT_GEN_PIPELINE_INFO_EXT: u32 = 1_000_572_013;

const TOKEN_PUSH_CONSTANT_EXT: u32 = 1;
const TOKEN_DRAW_INDEXED_EXT: u32 = 5;
const TOKEN_DRAW_EXT: u32 = 6;
const TOKEN_DRAW_MESH_TASKS_EXT: u32 = 1_000_328_000;

/// Push-constant block prefix inside every DGC sequence record (bytes `0..256`).
pub(crate) const PUSH_BLOCK_BYTES: u32 = 256;
/// Maximum sequences emitted in a single `Op::ExecuteDgc` (longer runs split into fresh slices).
pub(crate) const DGC_MAX_SEQ: u32 = 256;
/// Default minimum consecutive same-pipeline push-only draws to emit `Op::ExecuteDgc`.
pub(crate) const DEFAULT_MIN_RUN: u32 = 8;

/// Discrete `maxSequenceCount` query buckets for `vkGetGeneratedCommandsMemoryRequirementsEXT`.
const REQ_BUCKETS: [u32; 6] = [8, 16, 32, 64, 128, DGC_MAX_SEQ];

/// Number of frame-gated arena generations (`#468`).
pub(crate) const ARENA_GENS: usize = 4;
/// Host-visible coherent token-stream buffer size per generation (`6 MiB` = ~22k sequences/frame).
const STREAM_GEN_BYTES: u64 = 6 << 20;
/// Device-local preprocess buffer size per generation (`24 MiB` = ~28k NAVI21 sequences/frame).
const PREPROCESS_GEN_BYTES: u64 = 24 << 20;
/// Contiguous per-worker stream chunk size (`128 KiB`, holds >= 460 sequences per atomic grab).
pub(crate) const WORKER_STREAM_CHUNK: u64 = 128 << 10;

/// Returns `true` when opt-in `VKB_DGC=1` is enabled (default off).
///
/// Owner: `#468`. Reason: A/B evaluation of `VK_EXT_device_generated_commands` draw coalescing.
/// Removal: flip default or remove once the live RX 6800 A/B decides `#468`.
#[inline]
pub(crate) fn enabled() -> bool {
    matches!(crate::envc!("VKB_DGC"), Ok("1"))
}

/// Minimum run length before emitting `Op::ExecuteDgc` (`VKB_DGC_MIN_RUN`, default `8`, min `2`).
///
/// Owner: `#468`. Reason: tune the break-even run length against RADV's per-execute preprocess cost.
/// Removal: keep as tuned default or remove with `VKB_DGC`.
#[inline]
pub(crate) fn min_run() -> u32 {
    static MIN_RUN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MIN_RUN.get_or_init(|| {
        crate::envc!("VKB_DGC_MIN_RUN")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(DEFAULT_MIN_RUN, |n| n.clamp(2, DGC_MAX_SEQ))
    })
}

/// Builds `VkPipelineCreateFlags2CreateInfoKHR` carrying `base | INDIRECT_BINDABLE_BIT_EXT` (`#468`).
///
/// // INVARIANT (#468): Per `VK_KHR_maintenance5`, chaining `PipelineCreateFlags2CreateInfoKHR`
/// // replaces `GraphicsPipelineCreateInfo::flags`, so `base` (e.g. `DESCRIPTOR_BUFFER_EXT`,
/// // `LIBRARY_KHR`) MUST be preserved alongside bit 38.
#[inline]
pub(crate) fn pipeline_flags2(base: vk::PipelineCreateFlags) -> vk::PipelineCreateFlags2CreateInfoKHR<'static> {
    vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(
        u64::from(base.as_raw()) | PIPELINE_CREATE_2_INDIRECT_BINDABLE_EXT,
    ))
}

/// Action token variant supported by Boxon's DGC indirect-commands layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum DgcAction {
    Mesh = 0,
    Draw = 1,
    Indexed = 2,
}

impl DgcAction {
    pub(crate) const ALL: [DgcAction; 3] = [DgcAction::Mesh, DgcAction::Draw, DgcAction::Indexed];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// Bytes of the action record appended at offset `256` in each sequence.
    #[inline]
    pub(crate) const fn action_bytes(self) -> u32 {
        match self {
            Self::Mesh => 12,
            Self::Draw => 16,
            Self::Indexed => 20,
        }
    }

    /// Total byte stride of one DGC sequence (`256 B` push block + action record).
    #[inline]
    pub(crate) const fn stride(self) -> u32 {
        PUSH_BLOCK_BYTES + self.action_bytes()
    }

    /// Vulkan `VkShaderStageFlags` bitmask for this layout (`MESH|TASK|FRAG` or `VERT|FRAG`).
    #[inline]
    pub(crate) const fn shader_stages(self) -> u32 {
        match self {
            Self::Mesh => {
                vk::ShaderStageFlags::MESH_EXT.as_raw()
                    | vk::ShaderStageFlags::TASK_EXT.as_raw()
                    | vk::ShaderStageFlags::FRAGMENT.as_raw()
            }
            Self::Draw | Self::Indexed => {
                vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw()
            }
        }
    }

    #[inline]
    const fn token_type(self) -> u32 {
        match self {
            Self::Mesh => TOKEN_DRAW_MESH_TASKS_EXT,
            Self::Draw => TOKEN_DRAW_EXT,
            Self::Indexed => TOKEN_DRAW_INDEXED_EXT,
        }
    }
}

#[repr(C)]
struct VkGeneratedCommandsPipelineInfoEXT {
    s_type: u32,
    p_next: *mut c_void,
    pipeline: vk::Pipeline,
}

#[repr(C)]
struct VkGeneratedCommandsMemoryRequirementsInfoEXT {
    s_type: u32,
    p_next: *const c_void,
    indirect_execution_set: u64,
    indirect_commands_layout: u64,
    max_sequence_count: u32,
    max_draw_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct VkGeneratedCommandsInfoEXT {
    pub(crate) s_type: u32,
    pub(crate) p_next: *const c_void,
    pub(crate) shader_stages: u32,
    pub(crate) indirect_execution_set: u64,
    pub(crate) indirect_commands_layout: u64,
    pub(crate) indirect_address: u64,
    pub(crate) indirect_address_size: u64,
    pub(crate) preprocess_address: u64,
    pub(crate) preprocess_size: u64,
    pub(crate) max_sequence_count: u32,
    pub(crate) sequence_count_address: u64,
    pub(crate) max_draw_count: u32,
}

#[repr(C)]
struct VkIndirectCommandsPushConstantTokenEXT {
    update_range: vk::PushConstantRange,
}

#[repr(C)]
union VkIndirectCommandsTokenDataEXT {
    p_push_constant: *const VkIndirectCommandsPushConstantTokenEXT,
    p_vertex_buffer: *const c_void,
    p_index_buffer: *const c_void,
    p_execution_set: *const c_void,
}

#[repr(C)]
struct VkIndirectCommandsLayoutTokenEXT {
    s_type: u32,
    p_next: *const c_void,
    ty: u32,
    data: VkIndirectCommandsTokenDataEXT,
    offset: u32,
}

#[repr(C)]
struct VkIndirectCommandsLayoutCreateInfoEXT {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    shader_stages: u32,
    indirect_stride: u32,
    pipeline_layout: vk::PipelineLayout,
    token_count: u32,
    p_tokens: *const VkIndirectCommandsLayoutTokenEXT,
}

type PfnGetGeneratedCommandsMemoryRequirementsEXT = unsafe extern "system" fn(
    vk::Device,
    *const VkGeneratedCommandsMemoryRequirementsInfoEXT,
    *mut vk::MemoryRequirements2<'_>,
);
type PfnCmdExecuteGeneratedCommandsEXT =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Bool32, *const VkGeneratedCommandsInfoEXT);
type PfnCreateIndirectCommandsLayoutEXT = unsafe extern "system" fn(
    vk::Device,
    *const VkIndirectCommandsLayoutCreateInfoEXT,
    *const vk::AllocationCallbacks<'_>,
    *mut u64,
) -> vk::Result;
type PfnDestroyIndirectCommandsLayoutEXT =
    unsafe extern "system" fn(vk::Device, u64, *const vk::AllocationCallbacks<'_>);

/// Recorded `Op::ExecuteDgc` payload replayed on `vkback-rec*` threads (`tape.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DgcOp {
    pub pipeline: vk::Pipeline,
    pub shader_stages: u32,
    pub layout: u64,
    pub indirect_address: u64,
    pub indirect_address_size: u64,
    pub preprocess_address: u64,
    pub preprocess_size: u64,
    pub max_sequence_count: u32,
}

impl DgcOp {
    /// Constructs the raw `VkGeneratedCommandsInfoEXT` struct for implicit preprocess execution.
    pub(crate) fn to_raw(self, p_next: *const c_void) -> VkGeneratedCommandsInfoEXT {
        // INVARIANT (#468): RADV implicit preprocess path — `indirectExecutionSet == 0`,
        // `sequenceCountAddress == 0`, `maxDrawCount == 1`, `pNext == &PipelineInfo`.
        VkGeneratedCommandsInfoEXT {
            s_type: STRUCT_GEN_INFO_EXT,
            p_next,
            shader_stages: self.shader_stages,
            indirect_execution_set: 0,
            indirect_commands_layout: self.layout,
            indirect_address: self.indirect_address,
            indirect_address_size: self.indirect_address_size,
            preprocess_address: self.preprocess_address,
            preprocess_size: self.preprocess_size,
            max_sequence_count: self.max_sequence_count,
            sequence_count_address: 0,
            max_draw_count: 1,
        }
    }
}

/// Device-level `VK_EXT_device_generated_commands` function table and capabilities.
///
/// Immutable and `Send + Sync` so `tape.rs` worker threads can replay `Op::ExecuteDgc`.
pub struct DgcDevice {
    pub caps: umem::DgcCaps,
    dev_handle: vk::Device,
    get_mem_reqs: PfnGetGeneratedCommandsMemoryRequirementsEXT,
    cmd_execute: PfnCmdExecuteGeneratedCommandsEXT,
    create_layout: PfnCreateIndirectCommandsLayoutEXT,
    destroy_layout: PfnDestroyIndirectCommandsLayoutEXT,
}

// SAFETY: Vulkan device handles and loaded device function pointers are thread-safe to share.
unsafe impl Send for DgcDevice {}
unsafe impl Sync for DgcDevice {}

impl DgcDevice {
    /// Loads `VK_EXT_device_generated_commands` entry points when `caps.supported` is true.
    ///
    /// Returns `None` if unsupported, required limits are below Boxon's layout shapes, or any
    /// required PFN fails to resolve.
    ///
    /// # Safety
    /// `instance` and `dev` must be valid Vulkan handles enabled with `VK_EXT_device_generated_commands`.
    pub unsafe fn load(instance: &ash::Instance, dev: &ash::Device, caps: umem::DgcCaps) -> Option<Arc<Self>> {
        if !caps.supported
            || caps.max_indirect_commands_token_count < 2
            || caps.max_indirect_commands_token_offset < PUSH_BLOCK_BYTES
            || caps.max_indirect_commands_indirect_stride < DgcAction::Indexed.stride()
            || caps.max_indirect_sequence_count < DGC_MAX_SEQ
        {
            return None;
        }
        let load_fn = |name: &CStr| unsafe { instance.get_device_proc_addr(dev.handle(), name.as_ptr()) };
        let p_reqs = load_fn(c"vkGetGeneratedCommandsMemoryRequirementsEXT")?;
        let p_exec = load_fn(c"vkCmdExecuteGeneratedCommandsEXT")?;
        let p_create = load_fn(c"vkCreateIndirectCommandsLayoutEXT")?;
        let p_destroy = load_fn(c"vkDestroyIndirectCommandsLayoutEXT")?;
        // SAFETY: PFN signatures match the Vulkan 1.3.296 `VK_EXT_device_generated_commands` spec.
        unsafe {
            Some(Arc::new(Self {
                caps,
                dev_handle: dev.handle(),
                get_mem_reqs: std::mem::transmute::<unsafe extern "system" fn(), PfnGetGeneratedCommandsMemoryRequirementsEXT>(p_reqs),
                cmd_execute: std::mem::transmute::<unsafe extern "system" fn(), PfnCmdExecuteGeneratedCommandsEXT>(p_exec),
                create_layout: std::mem::transmute::<unsafe extern "system" fn(), PfnCreateIndirectCommandsLayoutEXT>(p_create),
                destroy_layout: std::mem::transmute::<unsafe extern "system" fn(), PfnDestroyIndirectCommandsLayoutEXT>(p_destroy),
            }))
        }
    }

    /// Creates one implicit-preprocess (`flags = 0`) `[PUSH_CONSTANT_EXT(0..256, ALL), action]`
    /// indirect-commands layout.
    ///
    /// # Safety
    /// `pipe_layout` must be a valid `VkPipelineLayout` with a `[0..256, ALL]` push-constant range.
    pub(crate) unsafe fn create_action_layout(
        &self,
        pipe_layout: vk::PipelineLayout,
        action: DgcAction,
    ) -> Result<u64, vk::Result> {
        let pc_token = VkIndirectCommandsPushConstantTokenEXT {
            update_range: vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::ALL,
                offset: 0,
                size: PUSH_BLOCK_BYTES,
            },
        };
        let tokens = [
            VkIndirectCommandsLayoutTokenEXT {
                s_type: STRUCT_LAYOUT_TOKEN_EXT,
                p_next: std::ptr::null(),
                ty: TOKEN_PUSH_CONSTANT_EXT,
                data: VkIndirectCommandsTokenDataEXT { p_push_constant: &pc_token },
                offset: 0,
            },
            VkIndirectCommandsLayoutTokenEXT {
                s_type: STRUCT_LAYOUT_TOKEN_EXT,
                p_next: std::ptr::null(),
                ty: action.token_type(),
                data: VkIndirectCommandsTokenDataEXT { p_vertex_buffer: std::ptr::null() },
                offset: PUSH_BLOCK_BYTES,
            },
        ];
        // INVARIANT (#468): `flags = 0` keeps RADV on implicit preprocess (no EXPLICIT_PREPROCESS,
        // no UNORDERED_SEQUENCES so draw ordering stays strictly deterministic).
        let ci = VkIndirectCommandsLayoutCreateInfoEXT {
            s_type: STRUCT_LAYOUT_CREATE_EXT,
            p_next: std::ptr::null(),
            flags: 0,
            shader_stages: action.shader_stages(),
            indirect_stride: action.stride(),
            pipeline_layout: pipe_layout,
            token_count: tokens.len() as u32,
            p_tokens: tokens.as_ptr(),
        };
        let mut handle = 0u64;
        let res = unsafe { (self.create_layout)(self.dev_handle, &ci, std::ptr::null(), &mut handle) };
        if res == vk::Result::SUCCESS && handle != 0 {
            Ok(handle)
        } else {
            Err(res)
        }
    }

    /// Destroys a layout created by [`Self::create_action_layout`].
    ///
    /// # Safety
    /// No in-flight command buffer may reference `layout`.
    pub unsafe fn destroy_action_layout(&self, layout: u64) {
        if layout != 0 {
            unsafe { (self.destroy_layout)(self.dev_handle, layout, std::ptr::null()) };
        }
    }

    /// Queries preprocess buffer memory requirements for `(pipeline, layout, max_sequence_count)`.
    ///
    /// # Safety
    /// `pipeline` and `layout` must be valid handles belonging to this device (`pipeline` created
    /// with `PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT`).
    pub unsafe fn memory_requirements(
        &self,
        pipeline: vk::Pipeline,
        layout: u64,
        max_sequence_count: u32,
    ) -> vk::MemoryRequirements {
        let pipe_info = VkGeneratedCommandsPipelineInfoEXT {
            s_type: STRUCT_GEN_PIPELINE_INFO_EXT,
            p_next: std::ptr::null_mut(),
            pipeline,
        };
        let info = VkGeneratedCommandsMemoryRequirementsInfoEXT {
            s_type: STRUCT_MEM_REQ_EXT,
            p_next: (&pipe_info as *const VkGeneratedCommandsPipelineInfoEXT).cast(),
            indirect_execution_set: 0,
            indirect_commands_layout: layout,
            max_sequence_count,
            max_draw_count: 1,
        };
        let mut req2 = vk::MemoryRequirements2::default();
        unsafe { (self.get_mem_reqs)(self.dev_handle, &info, &mut req2) };
        req2.memory_requirements
    }

    /// Records `vkCmdExecuteGeneratedCommandsEXT` (`isPreprocessed = VK_FALSE`) onto `cb`.
    ///
    /// # Safety
    /// `cb` must be inside an open dynamic rendering pass with matching state and bound pipeline,
    /// and `op.preprocess_address` must be unique and aligned per VUID 11142.
    #[inline]
    pub unsafe fn cmd_execute(&self, cb: vk::CommandBuffer, op: &DgcOp) {
        let pipe_info = VkGeneratedCommandsPipelineInfoEXT {
            s_type: STRUCT_GEN_PIPELINE_INFO_EXT,
            p_next: std::ptr::null_mut(),
            pipeline: op.pipeline,
        };
        let raw = op.to_raw((&pipe_info as *const VkGeneratedCommandsPipelineInfoEXT).cast());
        unsafe { (self.cmd_execute)(cb, vk::FALSE, &raw) };
    }
}

/// Cached preprocess memory requirements for one `(pipeline_id, DgcAction)` pair across [`REQ_BUCKETS`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct DgcPipeReqs {
    pub(crate) sizes: [u64; REQ_BUCKETS.len()],
    pub(crate) alignment: u64,
}

impl DgcPipeReqs {
    /// Returns `(preprocess_size, alignment)` for `seq_count` (`1..=DGC_MAX_SEQ`).
    #[inline]
    pub(crate) fn for_count(&self, seq_count: u32) -> (u64, u64) {
        for (i, &b) in REQ_BUCKETS.iter().enumerate() {
            if seq_count <= b {
                return (self.sizes[i], self.alignment.max(1));
            }
        }
        (self.sizes[REQ_BUCKETS.len() - 1], self.alignment.max(1))
    }
}

/// Atomic telemetry counters updated across Stage 2 workers and reported in `live/present.rs`.
#[derive(Default)]
pub(crate) struct DgcStats {
    pub(crate) runs: AtomicU64,
    pub(crate) sequences: AtomicU64,
    pub(crate) direct_sequences: AtomicU64,
    pub(crate) indirect_sequences: AtomicU64,
    pub(crate) max_run: AtomicU64,
    pub(crate) split_cap: AtomicU64,
    pub(crate) skipped_min_run: AtomicU64,
    pub(crate) skipped_state: AtomicU64,
    pub(crate) arena_full: AtomicU64,
    pub(crate) gen_busy: AtomicU64,
    pub(crate) preprocess_bytes: AtomicU64,
    pub(crate) stream_bytes: AtomicU64,
    pub(crate) serial_fallback: AtomicU64,
}

impl DgcStats {
    #[inline]
    pub(crate) fn record_max_run(&self, len: u64) {
        self.max_run.fetch_max(len, Ordering::Relaxed);
    }

    /// Drains window counters and formats the `dgc:` telemetry line for `vk.log`.
    pub(crate) fn take_line(&self) -> String {
        let runs = self.runs.swap(0, Ordering::Relaxed);
        let seq = self.sequences.swap(0, Ordering::Relaxed);
        let direct = self.direct_sequences.swap(0, Ordering::Relaxed);
        let indirect = self.indirect_sequences.swap(0, Ordering::Relaxed);
        let max_run = self.max_run.swap(0, Ordering::Relaxed);
        let split_cap = self.split_cap.swap(0, Ordering::Relaxed);
        let skipped_min = self.skipped_min_run.swap(0, Ordering::Relaxed);
        let skipped_state = self.skipped_state.swap(0, Ordering::Relaxed);
        let arena_full = self.arena_full.swap(0, Ordering::Relaxed);
        let gen_busy = self.gen_busy.swap(0, Ordering::Relaxed);
        let pre_b = self.preprocess_bytes.swap(0, Ordering::Relaxed);
        let st_b = self.stream_bytes.swap(0, Ordering::Relaxed);
        let serial_fb = self.serial_fallback.swap(0, Ordering::Relaxed);
        let avg = if runs > 0 { seq as f64 / runs as f64 } else { 0.0 };
        format!(
            "dgc: runs {runs}, sequences {seq} (direct {direct}, indirect {indirect}), avg_run {avg:.1}, max_run {max_run}, split_cap {split_cap}, skipped_min_run {skipped_min}, skipped_state {skipped_state}, arena_full {arena_full}, gen_busy {gen_busy}, serial_fb {serial_fb}, stream {:.1} KB, preprocess {:.1} KB",
            st_b as f64 / 1024.0,
            pre_b as f64 / 1024.0,
        )
    }
}

/// One generation's token-stream and preprocess arenas.
pub(crate) struct ArenaGen {
    pub(crate) stream: Buf,
    pub(crate) stream_cur: AtomicU64,
    pub(crate) pre: Option<Buf>,
    pub(crate) pre_cur: AtomicU64,
    pub(crate) last_serial: u64,
}

// SAFETY: `Buf::ptr` is a persistently mapped coherent host pointer partitioned into disjoint
// non-overlapping ranges by `stream_cur` atomic bump allocations.
unsafe impl Sync for ArenaGen {}
unsafe impl Send for ArenaGen {}

impl ArenaGen {
    #[inline]
    fn align_up(v: u64, align: u64) -> u64 {
        let a = align.max(1);
        debug_assert!(a.is_power_of_two());
        (v + (a - 1)) & !(a - 1)
    }

    /// Lock-free allocation of a contiguous `len`-byte stream chunk (`16`-byte aligned).
    /// Returns `(offset, host_ptr, device_addr)` or `None` if exhausted.
    #[inline]
    pub(crate) fn alloc_stream_chunk(&self, len: u64) -> Option<(u64, *mut u8, u64)> {
        let bytes = Self::align_up(len, 16);
        let mut cur = self.stream_cur.load(Ordering::Relaxed);
        loop {
            let end = cur.checked_add(bytes)?;
            if end > self.stream.size {
                return None;
            }
            match self.stream_cur.compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    // SAFETY: `[cur, cur + bytes)` is within the persistently mapped `stream` buffer
                    // and exclusively claimed by this CAS.
                    let ptr = unsafe { self.stream.ptr.add(cur as usize) };
                    return Some((cur, ptr, self.stream.addr + cur));
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Lock-free allocation of a unique, `align`-aligned preprocess slice (`VUID 11142`).
    /// Returns `(preprocess_device_addr, size)` or `None` if unavailable/exhausted.
    #[inline]
    pub(crate) fn alloc_preprocess(&self, size: u64, align: u64) -> Option<(u64, u64)> {
        if size == 0 {
            return Some((0, 0));
        }
        let pre = self.pre.as_ref()?;
        let a = align.max(16).next_power_of_two();
        let mut cur = self.pre_cur.load(Ordering::Relaxed);
        loop {
            let raw_addr = pre.addr.checked_add(cur)?;
            let aligned_addr = Self::align_up(raw_addr, a);
            let aligned_off = aligned_addr - pre.addr;
            let end = aligned_off.checked_add(size)?;
            if end > pre.size {
                return None;
            }
            match self.pre_cur.compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some((aligned_addr, size)),
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn used_any(&self) -> bool {
        self.stream_cur.load(Ordering::Relaxed) > 0 || self.pre_cur.load(Ordering::Relaxed) > 0
    }

    #[inline]
    fn reset_cursors(&self) {
        self.stream_cur.store(0, Ordering::Relaxed);
        self.pre_cur.store(0, Ordering::Relaxed);
    }
}

/// Immutable per-chunk snapshot passed to Stage 2 parallel workers (`BackendSnap::dgc`).
pub(crate) struct DgcSnap<'a> {
    pub(crate) layouts: [u64; 3],
    pub(crate) reqs: &'a HashMap<(u64, DgcAction), Option<DgcPipeReqs>>,
    pub(crate) active: Option<&'a ArenaGen>,
    pub(crate) stats: &'a DgcStats,
    pub(crate) min_run: u32,
}

/// Renderer-owned DGC state (`VulkanBackend::dgc`).
pub(crate) struct DgcState {
    pub(crate) dev: Arc<DgcDevice>,
    pub(crate) layouts: [u64; 3],
    pub(crate) queried_pipes: crate::fx::HashSet<u64>,
    pub(crate) reqs: HashMap<(u64, DgcAction), Option<DgcPipeReqs>>,
    pub(crate) gens: Vec<ArenaGen>,
    pub(crate) active_gen: Option<usize>,
    pub(crate) pre_mem_type_index: Option<u32>,
    pub(crate) stats: DgcStats,
    pub(crate) min_run: u32,
    pub(crate) pre_alloc_failed: bool,
}

impl DgcState {
    /// Initializes indirect-commands layouts and host-visible token-stream arenas.
    /// Preprocess arenas are allocated lazily on the first pipeline requirement query so the
    /// exact `VkMemoryRequirements::memoryTypeBits` returned by the driver is honored.
    pub(crate) fn init(d: &Dev, pipe_layout: vk::PipelineLayout) -> Result<Self, String> {
        let Some(dev) = d.dgc.clone() else {
            return Err("device does not support VK_EXT_device_generated_commands".into());
        };
        let mut layouts = [0u64; 3];
        for action in DgcAction::ALL {
            match unsafe { dev.create_action_layout(pipe_layout, action) } {
                Ok(h) => layouts[action.index()] = h,
                Err(e) => {
                    for &h in &layouts {
                        unsafe { dev.destroy_action_layout(h) };
                    }
                    return Err(format!("vkCreateIndirectCommandsLayoutEXT({action:?}): {e}"));
                }
            }
        }
        let stream_usage = vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut gens: Vec<ArenaGen> = Vec::with_capacity(ARENA_GENS);
        for _ in 0..ARENA_GENS {
            let stream = match d
                .buffer_bar(STREAM_GEN_BYTES, stream_usage)
                .or_else(|_| d.buffer(STREAM_GEN_BYTES, stream_usage, true))
            {
                Ok(b) => b,
                Err(e) => {
                    for g in gens {
                        d.free_buf(g.stream);
                    }
                    for &h in &layouts {
                        unsafe { dev.destroy_action_layout(h) };
                    }
                    return Err(format!("dgc token-stream buffer: {e}"));
                }
            };
            gens.push(ArenaGen {
                stream,
                stream_cur: AtomicU64::new(0),
                pre: None,
                pre_cur: AtomicU64::new(0),
                last_serial: 0,
            });
        }
        Ok(Self {
            dev,
            layouts,
            queried_pipes: crate::fx::HashSet::default(),
            reqs: HashMap::new(),
            gens,
            active_gen: Some(0),
            pre_mem_type_index: None,
            stats: DgcStats::default(),
            min_run: min_run(),
            pre_alloc_failed: false,
        })
    }

    /// Ensures preprocess arenas exist using the driver-reported `query_mem_type_bits` mask.
    fn ensure_pre_arenas(&mut self, d: &Dev, query_mem_type_bits: u32) -> Option<u32> {
        if let Some(ty) = self.pre_mem_type_index {
            return Some(ty);
        }
        if self.pre_alloc_failed {
            return None;
        }
        let mut created = Vec::with_capacity(self.gens.len());
        let mut chosen_ty = None;
        for _ in 0..self.gens.len() {
            match create_preprocess_buffer(d, PREPROCESS_GEN_BYTES, query_mem_type_bits) {
                Ok((buf, ty)) => {
                    chosen_ty = Some(ty);
                    created.push(buf);
                }
                Err(e) => {
                    eprintln!("vkback: dgc: preprocess buffer alloc failed (falling back to normal draws): {e}");
                    for b in created {
                        d.free_buf(b);
                    }
                    self.pre_alloc_failed = true;
                    return None;
                }
            }
        }
        for (g, b) in self.gens.iter_mut().zip(created) {
            g.pre = Some(b);
            g.pre_cur.store(0, Ordering::Relaxed);
        }
        self.pre_mem_type_index = chosen_ty;
        chosen_ty
    }

    /// Stage 1 hook (`vkback-live`): queries and caches preprocess requirements for
    /// `(pipe_id, action)` so Stage 2 workers read immutable data lock-free.
    pub(crate) fn ensure_pipeline_reqs(&mut self, d: &Dev, pipe_id: u64, pipeline: vk::Pipeline, is_mesh: bool) {
        if !self.queried_pipes.insert(pipe_id) {
            return;
        }
        let actions: &[DgcAction] = if is_mesh {
            &[DgcAction::Mesh]
        } else {
            &[DgcAction::Draw, DgcAction::Indexed]
        };
        for &action in actions {
            if self.reqs.contains_key(&(pipe_id, action)) {
                continue;
            }
            let layout = self.layouts[action.index()];
            let mut sizes = [0u64; REQ_BUCKETS.len()];
            let mut alignment = 1u64;
            let mut mem_type_bits = u32::MAX;
            for (i, &count) in REQ_BUCKETS.iter().enumerate() {
                // SAFETY: `pipeline` was created with `INDIRECT_BINDABLE` and `layout` is live.
                let r = unsafe { self.dev.memory_requirements(pipeline, layout, count) };
                sizes[i] = r.size;
                alignment = alignment.max(r.alignment.max(1));
                if r.size > 0 && r.memory_type_bits != 0 {
                    mem_type_bits &= r.memory_type_bits;
                }
            }
            let needs_pre = sizes.iter().any(|&s| s > 0);
            if needs_pre {
                let Some(ty) = self.ensure_pre_arenas(d, mem_type_bits) else {
                    self.reqs.insert((pipe_id, action), None);
                    continue;
                };
                if mem_type_bits != u32::MAX && (mem_type_bits & (1u32 << ty)) == 0 {
                    self.reqs.insert((pipe_id, action), None);
                    continue;
                }
            }
            self.reqs.insert(
                (pipe_id, action),
                Some(DgcPipeReqs { sizes, alignment }),
            );
        }
    }

    /// Tries to acquire a GPU-completed generation if none is active (`gen_busy` recovery).
    pub(crate) fn try_acquire_free(&mut self, completed_serial: u64) {
        if self.active_gen.is_some() {
            return;
        }
        if let Some(idx) = select_free_gen(&self.gens, None, completed_serial) {
            self.gens[idx].reset_cursors();
            self.active_gen = Some(idx);
        }
    }

    /// Called once per `Present` (`live/present.rs`): stamps the active generation with the
    /// latest submitted (or pending-submit) serial and rotates to a GPU-completed generation.
    /// Never blocks: if every generation is still in flight, sets `active_gen = None` (`gen_busy`).
    pub(crate) fn advance_frame(&mut self, current_serial: u64, has_unsubmitted: bool, completed_serial: u64) {
        let retire_serial = current_serial.saturating_add(u64::from(has_unsubmitted)).max(1);
        let prev = self.active_gen;
        if let Some(idx) = prev {
            if self.gens[idx].used_any() {
                self.gens[idx].last_serial = retire_serial;
            } else {
                // Unused generation can be kept immediately without waiting.
                return;
            }
        }
        if let Some(next) = select_free_gen(&self.gens, prev, completed_serial) {
            self.gens[next].reset_cursors();
            self.active_gen = Some(next);
        } else {
            self.active_gen = None;
            self.stats.gen_busy.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Produces the immutable Stage 2 worker snapshot.
    #[inline]
    pub(crate) fn snap(&self) -> DgcSnap<'_> {
        DgcSnap {
            layouts: self.layouts,
            reqs: &self.reqs,
            active: self.active_gen.map(|i| &self.gens[i]),
            stats: &self.stats,
            min_run: self.min_run,
        }
    }

    /// Frees all Vulkan layouts and arena buffers while `d` is still alive (`VulkanBackend::drop`).
    pub(crate) fn destroy(&mut self, d: &Dev) {
        for g in self.gens.drain(..) {
            d.free_buf(g.stream);
            if let Some(pre) = g.pre {
                d.free_buf(pre);
            }
        }
        for h in &mut self.layouts {
            unsafe { self.dev.destroy_action_layout(*h) };
            *h = 0;
        }
    }
}

/// Picks the next generation index whose `last_serial <= completed_serial` (round-robin from `prev`).
fn select_free_gen(gens: &[ArenaGen], prev: Option<usize>, completed_serial: u64) -> Option<usize> {
    let n = gens.len();
    let start = prev.map_or(0, |i| (i + 1) % n);
    for off in 0..n {
        let idx = (start + off) % n;
        if Some(idx) == prev && gens[idx].used_any() && gens[idx].last_serial > completed_serial {
            continue;
        }
        if gens[idx].last_serial <= completed_serial {
            return Some(idx);
        }
    }
    None
}

/// Creates a device-local preprocess buffer with `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`
/// and binds memory from `buf_req.memory_type_bits & query_mem_type_bits` (`#468`).
fn create_preprocess_buffer(d: &Dev, size: u64, query_mem_type_bits: u32) -> Result<(Buf, u32), String> {
    let usage32 = vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let usage2 = vk::BufferUsageFlags2KHR::from_raw(
        u64::from(usage32.as_raw()) | BUFFER_USAGE_2_PREPROCESS_BUFFER_EXT,
    );
    let mut u2_ci = vk::BufferUsageFlags2CreateInfoKHR::default().usage(usage2);
    let (fams, fam_len) = d
        .keep
        .as_ref()
        .map(|m| m.buffer_sharing_families())
        .unwrap_or(([d.family, 0], 1));
    let mut bci = vk::BufferCreateInfo::default()
        .size(size.max(256))
        .usage(usage32)
        .push_next(&mut u2_ci);
    if fam_len > 1 {
        bci = bci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&fams[..fam_len]);
    } else {
        bci = bci.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }
    unsafe {
        let buf = d.dev.create_buffer(&bci, None).map_err(|e| format!("create_buffer preprocess: {e}"))?;
        let req = d.dev.get_buffer_memory_requirements(buf);
        let allowed = req.memory_type_bits & query_mem_type_bits;
        let ty = d
            .find_mem(allowed, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| d.find_mem(allowed, vk::MemoryPropertyFlags::empty()));
        let Some(ty) = ty else {
            d.dev.destroy_buffer(buf, None);
            return Err(format!(
                "no memory type matching buf_bits={:#x} & dgc_bits={:#x}",
                req.memory_type_bits, query_mem_type_bits
            ));
        };
        let mem = match d.alloc_mem_type(req, ty, true, Some(0.9)) {
            Ok(m) => m,
            Err(e) => {
                d.dev.destroy_buffer(buf, None);
                return Err(e);
            }
        };
        if let Err(e) = d.dev.bind_buffer_memory(buf, mem, 0) {
            d.dev.destroy_buffer(buf, None);
            d.dev.free_memory(mem, None);
            return Err(format!("bind_buffer_memory preprocess: {e}"));
        }
        let addr = d.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
        Ok((Buf { buf, mem, ptr: std::ptr::null_mut(), size, addr }, ty))
    }
}

/// Packs the 256-byte push-constant block identically to the normal `Op::Push(0..len)` +
/// `Op::Push(248..256)` sequence (`#215`, `#468`, O22).
#[inline]
pub(crate) fn pack_push_block(words: &[u32], quad_bytes: [u8; 8]) -> [u8; 256] {
    let mut out = [0u8; 256];
    let n_bytes = (words.len() * 4).min(256);
    if n_bytes > 0 {
        // SAFETY: `words` is a valid slice of `u32` (little-endian host).
        let src = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), n_bytes) };
        out[..n_bytes].copy_from_slice(src);
    }
    let qoff = crate::spv_pass::quadmask::PUSH_OFFSET as usize;
    out[qoff..qoff + 8].copy_from_slice(&quad_bytes);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use std::mem::{offset_of, size_of};

    /// INVARIANT (#468): Compile-time/unit verification of every raw `VK_EXT_device_generated_commands`
    /// `#[repr(C)]` struct size and field offset on 64-bit targets.
    #[test]
    fn dgc_ffi_struct_layouts_match_vulkan_spec_468() {
        assert_eq!(size_of::<umem::RawDgcFeatures>(), 24);
        assert_eq!(size_of::<VkGeneratedCommandsPipelineInfoEXT>(), 24);
        assert_eq!(offset_of!(VkGeneratedCommandsPipelineInfoEXT, pipeline), 16);

        assert_eq!(size_of::<VkGeneratedCommandsMemoryRequirementsInfoEXT>(), 40);
        assert_eq!(offset_of!(VkGeneratedCommandsMemoryRequirementsInfoEXT, indirect_execution_set), 16);
        assert_eq!(offset_of!(VkGeneratedCommandsMemoryRequirementsInfoEXT, indirect_commands_layout), 24);
        assert_eq!(offset_of!(VkGeneratedCommandsMemoryRequirementsInfoEXT, max_sequence_count), 32);
        assert_eq!(offset_of!(VkGeneratedCommandsMemoryRequirementsInfoEXT, max_draw_count), 36);

        assert_eq!(size_of::<VkGeneratedCommandsInfoEXT>(), 96);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, shader_stages), 16);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, indirect_execution_set), 24);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, indirect_commands_layout), 32);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, indirect_address), 40);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, indirect_address_size), 48);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, preprocess_address), 56);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, preprocess_size), 64);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, max_sequence_count), 72);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, sequence_count_address), 80);
        assert_eq!(offset_of!(VkGeneratedCommandsInfoEXT, max_draw_count), 88);

        assert_eq!(size_of::<VkIndirectCommandsPushConstantTokenEXT>(), 12);
        assert_eq!(size_of::<VkIndirectCommandsLayoutTokenEXT>(), 40);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutTokenEXT, ty), 16);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutTokenEXT, data), 24);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutTokenEXT, offset), 32);

        assert_eq!(size_of::<VkIndirectCommandsLayoutCreateInfoEXT>(), 56);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutCreateInfoEXT, flags), 16);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutCreateInfoEXT, shader_stages), 20);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutCreateInfoEXT, indirect_stride), 24);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutCreateInfoEXT, pipeline_layout), 32);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutCreateInfoEXT, token_count), 40);
        assert_eq!(offset_of!(VkIndirectCommandsLayoutCreateInfoEXT, p_tokens), 48);
    }

    #[test]
    fn dgc_op_builds_radv_implicit_preprocess_info_468() {
        let op = DgcOp {
            pipeline: vk::Pipeline::from_raw(0x1234),
            shader_stages: DgcAction::Mesh.shader_stages(),
            layout: 0x5678,
            indirect_address: 0x1000_0000,
            indirect_address_size: 268 * 16,
            preprocess_address: 0x2000_0100,
            preprocess_size: 16_384,
            max_sequence_count: 16,
        };
        let p_next = 0xdead_beefusize as *const c_void;
        let raw = op.to_raw(p_next);
        assert_eq!(raw.s_type, STRUCT_GEN_INFO_EXT);
        assert_eq!(raw.p_next, p_next);
        assert_eq!(raw.shader_stages, DgcAction::Mesh.shader_stages());
        assert_eq!(raw.indirect_execution_set, 0);
        assert_eq!(raw.indirect_commands_layout, 0x5678);
        assert_eq!(raw.indirect_address, 0x1000_0000);
        assert_eq!(raw.indirect_address_size, 268 * 16);
        assert_eq!(raw.preprocess_address, 0x2000_0100);
        assert_eq!(raw.preprocess_size, 16_384);
        assert_eq!(raw.max_sequence_count, 16);
        assert_eq!(raw.sequence_count_address, 0);
        assert_eq!(raw.max_draw_count, 1);
    }

    #[test]
    fn pipeline_flags2_preserves_base_and_sets_indirect_bindable_468() {
        let base = vk::PipelineCreateFlags::LIBRARY_KHR | vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
        let f2 = pipeline_flags2(base);
        let raw = f2.flags.as_raw();
        assert_ne!(raw & PIPELINE_CREATE_2_INDIRECT_BINDABLE_EXT, 0);
        assert_eq!(raw & !PIPELINE_CREATE_2_INDIRECT_BINDABLE_EXT, u64::from(base.as_raw()));
    }

    #[test]
    fn pack_push_block_matches_normal_push_and_quadmask_468() {
        let mut words = [0u32; 64];
        for (i, w) in words.iter_mut().enumerate() {
            *w = 0x1000_0000 + i as u32;
        }
        let partial_mask = 0x0000_ffff_0000_ffffu64;
        let quad = crate::spv_pass::quadmask::push_bytes(partial_mask, true);
        // Short words (12 words) zero-pad up to 248 and place quad at 248..256.
        let short = pack_push_block(&words[..12], quad);
        for i in 0..12 {
            assert_eq!(u32::from_le_bytes(short[i * 4..i * 4 + 4].try_into().unwrap()), words[i]);
        }
        assert!(short[48..248].iter().all(|&b| b == 0));
        assert_eq!(&short[248..256], &quad);
        // Full 64-word push still overwrites 248..256 with quad (matching normal draw_call order).
        let full = pack_push_block(&words, quad);
        assert_eq!(&full[248..256], &quad);
    }

    #[test]
    fn arena_slices_are_disjoint_aligned_and_generation_gated_468() {
        let mut backing = vec![0u8; 4096];
        let mut gens: Vec<ArenaGen> = (0..ARENA_GENS)
            .map(|i| ArenaGen {
                stream: Buf {
                    buf: vk::Buffer::null(),
                    mem: vk::DeviceMemory::null(),
                    ptr: backing.as_mut_ptr(),
                    size: 4096,
                    addr: 0x1000_0000 + (i as u64) * 0x10000,
                },
                stream_cur: AtomicU64::new(0),
                pre: Some(Buf {
                    buf: vk::Buffer::null(),
                    mem: vk::DeviceMemory::null(),
                    ptr: std::ptr::null_mut(),
                    size: 4096,
                    addr: 0x2000_0080 + (i as u64) * 0x10000, // deliberately unaligned to 256
                }),
                pre_cur: AtomicU64::new(0),
                last_serial: 0,
            })
            .collect();

        // Exhaustive disjointness and 256-byte alignment check on gen 0.
        let mut prev_end = 0u64;
        for _ in 0..6 {
            let (addr, sz) = gens[0].alloc_preprocess(500, 256).expect("fits");
            assert_eq!(addr % 256, 0);
            assert_eq!(sz, 500);
            assert!(addr >= prev_end);
            prev_end = addr + sz;
        }
        assert!(gens[0].alloc_preprocess(2048, 256).is_none());

        // Generation rotation refuses busy gens and reuses completed ones.
        gens[0].last_serial = 10;
        gens[1].last_serial = 11;
        gens[2].last_serial = 12;
        gens[3].last_serial = 13;
        assert_eq!(select_free_gen(&gens, Some(0), 9), None);
        assert_eq!(select_free_gen(&gens, Some(0), 11), Some(1));
        assert_eq!(select_free_gen(&gens, Some(2), 10), Some(0));
    }

    #[test]
    fn req_buckets_cover_every_sequence_count_468() {
        let reqs = DgcPipeReqs {
            sizes: [8_000, 16_000, 32_000, 64_000, 128_000, 256_000],
            alignment: 256,
        };
        assert_eq!(reqs.for_count(1), (8_000, 256));
        assert_eq!(reqs.for_count(8), (8_000, 256));
        assert_eq!(reqs.for_count(9), (16_000, 256));
        assert_eq!(reqs.for_count(64), (64_000, 256));
        assert_eq!(reqs.for_count(256), (256_000, 256));
    }

    #[test]
    fn dgc_live_device_creates_all_three_action_layouts_468() {
        let Ok(d) = Dev::new() else {
            return; // Offline run without Vulkan ICD (`VK_ICD_FILENAMES=/nonexistent`).
        };
        if d.dgc.is_none() {
            return; // Device without VK_EXT_device_generated_commands.
        }
        let lay = crate::layout::make(&d, 4096).expect("layout::make");
        let mut st = DgcState::init(&d, lay.pipe).expect("DgcState::init");
        for action in DgcAction::ALL {
            assert_ne!(st.layouts[action.index()], 0, "{action:?} layout handle must be non-null");
        }
        st.destroy(&d);
        unsafe {
            d.dev.destroy_pipeline_layout(lay.pipe, None);
            d.dev.destroy_descriptor_set_layout(lay.sets[0], None);
            d.dev.destroy_descriptor_set_layout(lay.sets[1], None);
        }
    }
}

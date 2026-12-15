//! Rewrites `memory_flat` 2 GiB bindless SSBO slice lookups into direct 64-bit
//! `PhysicalStorageBuffer` (BDA) loads and stores (default on; `VKB_FLAT_BDA=0` opts out).
//!
//! # Why this pass exists
//! `boxon-vkshader` lowers `global_load_*` / `global_store_*` title-memory accesses through
//! `FLAT_VIEWS = 64` 2 GiB bindless SSBO slices (`vkshader/src/emit/lower/memory.rs` +
//! `vkback/src/flatviews.rs`) with `NonUniform` descriptor indexing. On RADV, each `NonUniform`
//! slice handle generates a hardware waterfall loop (`s_and_not1_wrexec`) and blocks load
//! vectorization (`387–822` scalar `buffer_load_dword` per hot BVH walker, `101–296` waterfalls).
//!
//! Meanwhile, `umem::title_window()` already maps the entire `1 << 37` (128 GiB) guest window
//! into one contiguous sparse `VkBuffer` with `SHADER_DEVICE_ADDRESS` and
//! `residencyNonResidentStrict` at a fixed GPU VA `window_da`. Replacing `memory_flat` SSBO
//! accesses with `PhysicalStorageBuffer` BDA eliminates the waterfalls and allows RADV ACO to
//! auto-coalesce adjacent loads into `global_load_dwordx4` with zero VGPR bloat.
//!
//! # Safety & Fault-Freedom
//! - Runs in `pipejob.rs` **before** [`super::coherent::device_scope`] so globally coherent flat
//!   loads still receive `Volatile` device-scope visibility.
//! - Out-of-window addresses (`slice >= FLAT_VIEWS`, i.e. `va >= 1 << 37`) are redirected once
//!   per `flat_ssbo` via a single 32-bit `OpULessThan` + `OpSelect` to a permanently unbound 4 GiB
//!   sparse buffer (`null_slice_da`, 0 bytes physical VRAM, `residencyNonResidentStrict` reads `0`
//!   and drops writes).
//! - When `slice` comes from `(hi8 << 1) | (lo >> 31)` (with `hi8` masked `<= 0x7fff_ffff`) and
//!   every element's `dw` comes from `(((lo & 0x7fff_ffff) + byte_k) >> 2) + dw_k` with 4-byte-
//!   aligned constant offsets `< 64 KiB`, the pass reconstructs the 64-bit address directly via
//!   `pack64(win_lo, win_hi + hi8)` and `lo & !3` (+ constant byte offset), bypassing the 2 GiB
//!   slice-split/reconstruct round-trip (`v_lshlrev_b64 ..., 31`, `v_bfe_u32 ..., 2, 29`) on RADV.
//!   All other shapes fall back to `sbase + (u64(dw) << 2)`.
//! - `[window_da, null_slice_da]` are read once in `main`'s entry block from the uniform
//!   descriptor slot `mem_base + FLAT_BDA_INFO`, keeping `VkPipelineCache` entries stable across
//!   runs (no runtime device addresses are baked into SPIR-V constants).
//! - Any flat SSBO used by `OpAtomic*` or any unrecognized consumer is left untouched on the
//!   original SSBO path.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::flatviews::{FLAT_BDA_INFO, FLAT_VIEWS};

// SPIR-V opcodes (SPIR-V 1.5).
const OP_NAME: u32 = 5;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_UCONVERT: u32 = 113;
const OP_CONVERT_UTOPTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_IADD: u32 = 128;
const OP_IMUL: u32 = 132;
const OP_SELECT: u32 = 169;
const OP_ULESS_THAN: u32 = 176;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_BITFIELD_UEXTRACT: u32 = 203;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_SWITCH: u32 = 251;

const CAP_INT64: u32 = 11;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const ADDR_PHYSICAL_STORAGE_BUFFER64: u32 = 5348;
const MEM_VULKAN: u32 = 3;
const SC_STORAGE_BUFFER: u32 = 12;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const DEC_NON_UNIFORM: u32 = 5300;
const GLSL_UMIN: u32 = 38;
const MEM_ACCESS_ALIGNED: u32 = 0x2;
const HEAP_MAX: u32 = 2_097_151;
const LO_SLICE_MASK: u32 = 0x7fff_ffff;
const DIRECT_HI_LIMIT: u32 = FLAT_VIEWS / 2;
const DIRECT_MAX_BYTE_OFF: u32 = 1 << 16;

/// Cache salt folded into `pipejob::post_translation_pass_hash` when `VKB_FLAT_BDA=0` opts out.
const CACHE_SALT_OFF: u32 = 0x4244_4130;
/// Cache salt folded into `pipejob::post_translation_pass_hash` when 4 GiB-aligned direct BDA
/// packing (`win_lo == 0 && null_lo == 0`) with `BitOr`-offset peeling and bounded dynamic byte
/// offsets is active.
const CACHE_SALT_4G: u32 = 0x4244_4134;

/// Runtime readiness gate updated by `flatviews::write_flat_views`: defaults to `true` for offline
/// tools (`vk-xlcost`, `vk-store bake-pipelines`), and is flipped to `false` if a live session has
/// no sparse `title_window()` or fails to allocate the `FLAT_BDA_INFO` / null-slice buffers so a
/// shader never dereferences device address `0`.
static RUNTIME_READY: AtomicBool = AtomicBool::new(true);

/// Whether both `window_da` and `null_slice_da` are 4 GiB-aligned (`low 32 bits == 0`).
/// Defaults to `true` for offline tools (`umem::BIAS_REQUEST` is `0xffff_a000_0000_0000` and
/// `flatviews::write_flat_views` rounds `null_da_4g` up to a 4 GiB boundary); updated at runtime
/// by `write_flat_views` so any driver that ignores low-32 alignment on `title_window` falls back
/// cleanly to the general 64-bit add path.
static ALIGNED_4G: AtomicBool = AtomicBool::new(true);

/// Rewrite summary returned by [`apply`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stats {
    pub ssbos_rewritten: usize,
    pub loads_rewritten: usize,
    pub stores_rewritten: usize,
}

/// Records whether `write_flat_views` succeeded in populating `mem_base + FLAT_BDA_INFO`.
pub(crate) fn set_runtime_ready(ready: bool) {
    RUNTIME_READY.store(ready, Relaxed);
}

/// Records whether `window_da` and `null_slice_da` both have low 32 bits equal to zero.
pub(crate) fn set_aligned_4g(aligned: bool) {
    ALIGNED_4G.store(aligned, Relaxed);
}

/// Returns `true` when `window_da` and `null_slice_da` are both 4 GiB-aligned.
pub(crate) fn aligned_4g() -> bool {
    ALIGNED_4G.load(Relaxed)
}

/// Returns `true` unless `VKB_FLAT_BDA=0|false|off` is set in the process environment.
pub(crate) fn env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("VKB_FLAT_BDA")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
    })
}

/// Returns `true` when the BDA pass should rewrite modules (`VKB_FLAT_BDA` not disabled and
/// `FLAT_BDA_INFO` is populated).
pub(crate) fn enabled() -> bool {
    env_enabled() && RUNTIME_READY.load(Relaxed)
}

/// Returns the cache salt for the active flat-BDA mode.
// INVARIANT (#228): Folded into `pipejob::post_translation_pass_hash()` so default-on 4 GiB-aligned
// (`VKB_FLAT_BDA=1`/unset + `ALIGNED_4G`), unaligned fallback, and opt-out (`VKB_FLAT_BDA=0`) never
// collide in `VkPipelineCache`.
pub(crate) fn active_cache_salt() -> u32 {
    if !env_enabled() {
        CACHE_SALT_OFF
    } else if aligned_4g() {
        CACHE_SALT_4G
    } else {
        0
    }
}

/// Applies the `memory_flat` BDA pass when enabled and runtime `FLAT_BDA_INFO` is ready.
pub(crate) fn maybe_apply(code: &mut Cow<'_, [u32]>) -> Stats {
    if !enabled() {
        return Stats::default();
    }
    apply(code)
}

#[derive(Clone, Copy)]
struct FlatSsbo {
    ssbo_id: u32,
    ssbo_ptr_ty: u32,
    var_id: u32,
    hidx_id: u32,
    slice_id: u32,
    mem_base_id: u32,
    /// When the slice came from `(hi8 << 1) | (lo >> 31)` with `hi8` masked to `<= 0x7fff_ffff`,
    /// holds `(hi8, lo)` so we can reconstruct the 64-bit address directly without slice shifts.
    direct_hi_lo: Option<(u32, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DirectMode {
    /// Existing fallback: `sbase = in_win ? (win_da + (slice << 31)) : null_da`, `addr = sbase + (dw << 2)`.
    SliceFallback,
    /// All elements have `byte_off == 0`: `sbase = (hi8 < 32) ? (win_da + (hi8 << 32)) : null_da`,
    /// `addr = sbase + u64(lo & !3)` (omitting `& !3` when `lo_aligned` is statically proven).
    HiBaseOnly { hi8: u32, lo: u32, lo_aligned: bool },
    /// Multi-load run or peeled `BitOr(base_lo, k)` (`byte_off > 0` present):
    /// `sbase = (hi8 < 32) ? (win_da + ((hi8 << 32) | (lo & !3))) : null_da`,
    /// `addr = sbase + u64(byte_off)`. Constant `byte_off` folds directly into `global_load offset:`.
    FullBase { hi8: u32, lo: u32, lo_aligned: bool },
}

#[derive(Clone, Copy)]
struct FlatElem {
    ssbo_id: u32,
    elem_ptr_ty: u32,
    dw_id: u32,
    direct_byte_off: Option<u32>,
    direct_dyn_off: Option<u32>,
    direct_dyn_max: u32,
}

fn push_inst(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

fn decode_str(words: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Unconditionally applies the `memory_flat` -> `PhysicalStorageBuffer` rewrite to `code`.
///
/// Preconditions: `code` is a valid SPIR-V module (`code[0] == 0x07230203`).
/// Postconditions: if no eligible `memory_flat` SSBOs are found, `code` is untouched (no copy).
/// Otherwise `code` is rewritten in-place with updated ID bound and valid `PhysicalStorageBuffer64`
/// instructions passing `spirv-val --target-env vulkan1.3`.
pub(crate) fn apply(code: &mut Cow<'_, [u32]>) -> Stats {
    apply_with_aligned_4g(code, aligned_4g())
}

pub(crate) fn apply_with_aligned_4g(code: &mut Cow<'_, [u32]>, use_aligned_4g: bool) -> Stats {
    if code.len() < 5 || code[0] != 0x0723_0203 {
        return Stats::default();
    }

    // Parse instruction boundaries.
    let mut spans: Vec<(usize, usize, u32)> = Vec::new();
    let mut at = 5;
    while at < code.len() {
        let w = code[at];
        let op = w & 0xffff;
        let len = (w >> 16) as usize;
        if len == 0 || at + len > code.len() {
            return Stats::default();
        }
        spans.push((at, len, op));
        at += len;
    }

    // Pass 1: collect capabilities, memory model, types, constants, SSA defs, and entry-block defs.
    let mut has_int64 = false;
    let mut has_psb_cap = false;
    let mut is_psb64_vk = false;
    let mut glsl_ext: Option<u32> = None;
    let mut bool_ty: Option<u32> = None;
    let mut uint_ty: Option<u32> = None;
    let mut uvec2_ty: Option<u32> = None;
    let mut ulong_ty: Option<u32> = None;
    let mut psb_uint_ptr_ty: Option<u32> = None;
    let mut sb_ptrs: HashMap<u32, u32> = HashMap::new(); // ptr_ty -> pointee_ty
    let mut u32_consts: HashMap<u32, u32> = HashMap::new(); // id -> val
    let mut u64_consts: HashMap<u32, u64> = HashMap::new(); // id -> val
    let mut u32_const_by_val: HashMap<u32, u32> = HashMap::new(); // val -> id
    let mut u64_const_by_val: HashMap<u64, u32> = HashMap::new(); // val -> id
    let mut defs: HashMap<u32, usize> = HashMap::new(); // result_id -> span index
    let mut entry_block_defs: HashSet<u32> = HashSet::new();

    // Track whether we are still in the first function's straight-line entry (before any
    // conditional branch or switch). `dxil-spirv` emits a trivial entry block that branches
    // unconditionally to the real entry block, so following unconditional `OpBranch` once keeps
    // dominance exact.
    let mut in_first_fn = false;
    let mut saw_first_fn = false;
    let mut in_entry_chain = false;
    let mut entry_target: Option<u32> = None;

    for (si, &(s, len, op)) in spans.iter().enumerate() {
        let ws = &code[s..s + len];
        match op {
            OP_CAPABILITY if len >= 2 => {
                if ws[1] == CAP_INT64 {
                    has_int64 = true;
                } else if ws[1] == CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES {
                    has_psb_cap = true;
                }
            }
            OP_EXT_INST_IMPORT if len >= 3 => {
                if decode_str(&ws[2..]) == "GLSL.std.450" {
                    glsl_ext = Some(ws[1]);
                }
            }
            OP_MEMORY_MODEL if len >= 3 => {
                is_psb64_vk = ws[1] == ADDR_PHYSICAL_STORAGE_BUFFER64 && ws[2] == MEM_VULKAN;
            }
            OP_TYPE_BOOL if len == 2 => bool_ty = Some(ws[1]),
            OP_TYPE_INT if len == 4 => {
                if ws[2] == 32 && ws[3] == 0 {
                    uint_ty = Some(ws[1]);
                } else if ws[2] == 64 && ws[3] == 0 {
                    ulong_ty = Some(ws[1]);
                }
            }
            OP_TYPE_VECTOR if len == 4 => {
                if Some(ws[2]) == uint_ty && ws[3] == 2 {
                    uvec2_ty = Some(ws[1]);
                }
            }
            OP_TYPE_POINTER if len == 4 => {
                if ws[2] == SC_STORAGE_BUFFER {
                    sb_ptrs.insert(ws[1], ws[3]);
                } else if ws[2] == SC_PHYSICAL_STORAGE_BUFFER && Some(ws[3]) == uint_ty {
                    psb_uint_ptr_ty = Some(ws[1]);
                }
            }
            OP_CONSTANT if len == 4 && Some(ws[1]) == uint_ty => {
                u32_consts.insert(ws[2], ws[3]);
                u32_const_by_val.entry(ws[3]).or_insert(ws[2]);
            }
            OP_CONSTANT if len == 5 && Some(ws[1]) == ulong_ty => {
                let v = u64::from(ws[3]) | (u64::from(ws[4]) << 32);
                u64_consts.insert(ws[2], v);
                u64_const_by_val.entry(v).or_insert(ws[2]);
            }
            OP_FUNCTION => {
                if !saw_first_fn {
                    saw_first_fn = true;
                    in_first_fn = true;
                    in_entry_chain = true;
                }
            }
            OP_FUNCTION_END => {
                in_first_fn = false;
                in_entry_chain = false;
            }
            OP_LABEL if in_first_fn => {
                if let Some(t) = entry_target.take() {
                    in_entry_chain = ws[1] == t;
                }
            }
            OP_BRANCH if in_entry_chain => {
                entry_target = Some(ws[1]);
            }
            OP_BRANCH_CONDITIONAL | OP_SWITCH if in_entry_chain => {
                in_entry_chain = false;
                entry_target = None;
            }
            _ => {}
        }

        if matches!(
            op,
            OP_EXT_INST
                | OP_UCONVERT
                | OP_IADD
                | OP_IMUL
                | OP_SELECT
                | OP_BITWISE_OR
                | OP_BITWISE_AND
                | OP_BITFIELD_UEXTRACT
                | OP_SHIFT_LEFT_LOGICAL
                | OP_SHIFT_RIGHT_LOGICAL
                | OP_ACCESS_CHAIN
                | OP_LOAD
        ) && len >= 3
        {
            defs.insert(ws[2], si);
            if in_entry_chain {
                entry_block_defs.insert(ws[2]);
            }
        } else if in_entry_chain && len >= 3 && op != OP_STORE && op != OP_LABEL && op != OP_DECORATE {
            // Any other result-producing instruction in the entry chain (e.g. OpCompositeExtract).
            if matches!(op, 81 | 124) {
                defs.insert(ws[2], si);
                entry_block_defs.insert(ws[2]);
            }
        }
    }

    let (Some(uint_ty), Some(glsl_ext)) = (uint_ty, glsl_ext) else {
        return Stats::default();
    };
    if !has_psb_cap || !is_psb64_vk {
        return Stats::default();
    }

    // Pass 2: match candidate `memory_flat` SSBO OpAccessChain instructions.
    let mut cand_ssbos: HashMap<u32, FlatSsbo> = HashMap::new();
    for &(s, len, op) in &spans {
        if op != OP_ACCESS_CHAIN || len != 5 {
            continue;
        }
        let ws = &code[s..s + len];
        let (ptr_ty, ssbo_id, var_id, hidx_id) = (ws[1], ws[2], ws[3], ws[4]);
        if !sb_ptrs.contains_key(&ptr_ty) {
            continue;
        }
        // hidx = OpExtInst %uint %glsl UMin %slot %const_2097151
        let Some(&h_si) = defs.get(&hidx_id) else { continue };
        let h_ws = &code[spans[h_si].0..spans[h_si].0 + spans[h_si].1];
        if spans[h_si].2 != OP_EXT_INST
            || h_ws.len() != 7
            || h_ws[3] != glsl_ext
            || h_ws[4] != GLSL_UMIN
            || u32_consts.get(&h_ws[6]) != Some(&HEAP_MAX)
        {
            continue;
        }
        let slot_id = h_ws[5];
        // slot = OpIAdd %uint %mem_base %clamped (either order)
        let Some(&sl_si) = defs.get(&slot_id) else { continue };
        let sl_ws = &code[spans[sl_si].0..spans[sl_si].0 + spans[sl_si].1];
        if spans[sl_si].2 != OP_IADD || sl_ws.len() != 5 {
            continue;
        }
        let mut matched = None;
        for (base_cand, clamp_cand) in [(sl_ws[3], sl_ws[4]), (sl_ws[4], sl_ws[3])] {
            let Some(&c_si) = defs.get(&clamp_cand) else { continue };
            let c_ws = &code[spans[c_si].0..spans[c_si].0 + spans[c_si].1];
            if spans[c_si].2 != OP_EXT_INST
                || c_ws.len() != 7
                || c_ws[3] != glsl_ext
                || c_ws[4] != GLSL_UMIN
                || u32_consts.get(&c_ws[6]) != Some(&FLAT_VIEWS)
            {
                continue;
            }
            let slice_id = c_ws[5];
            let Some(&or_si) = defs.get(&slice_id) else { continue };
            let or_ws = &code[spans[or_si].0..spans[or_si].0 + spans[or_si].1];
            if spans[or_si].2 != OP_BITWISE_OR || or_ws.len() != 5 {
                continue;
            }
            let (a, b) = (or_ws[3], or_ws[4]);
            let match_hi_lo = |x: u32, y: u32| -> Option<(u32, u32)> {
                let (Some(&xi), Some(&yi)) = (defs.get(&x), defs.get(&y)) else { return None };
                let xw = &code[spans[xi].0..spans[xi].0 + spans[xi].1];
                let yw = &code[spans[yi].0..spans[yi].0 + spans[yi].1];
                if spans[xi].2 == OP_SHIFT_LEFT_LOGICAL
                    && xw.len() == 5
                    && u32_consts.get(&xw[4]) == Some(&1)
                    && spans[yi].2 == OP_SHIFT_RIGHT_LOGICAL
                    && yw.len() == 5
                    && u32_consts.get(&yw[4]) == Some(&31)
                {
                    Some((xw[3], yw[3]))
                } else {
                    None
                }
            };
            if let Some((hi_id, lo_id)) = match_hi_lo(a, b).or_else(|| match_hi_lo(b, a)) {
                // INVARIANT (#228): `hi_id < 32` is equivalent to `((hi_id << 1) | (lo >> 31)) < 64`
                // only when `hi_id << 1` cannot overflow 32 bits (`hi_id` masked to `<= 0x7fff_ffff`,
                // e.g. `vkshader`'s `hi & 0xFF`). Without this proof, fall back to `SliceFallback`.
                let hi_no_wrap = defs.get(&hi_id).is_some_and(|&hi_si| {
                    let hw = &code[spans[hi_si].0..spans[hi_si].0 + spans[hi_si].1];
                    spans[hi_si].2 == OP_BITWISE_AND
                        && hw.len() == 5
                        && (u32_consts.get(&hw[3]).is_some_and(|&m| m <= LO_SLICE_MASK)
                            || u32_consts.get(&hw[4]).is_some_and(|&m| m <= LO_SLICE_MASK))
                });
                let direct_hi_lo = hi_no_wrap.then_some((hi_id, lo_id));
                matched = Some((base_cand, slice_id, direct_hi_lo));
                break;
            }
        }
        if let Some((mem_base_id, slice_id, direct_hi_lo)) = matched {
            cand_ssbos.insert(
                ssbo_id,
                FlatSsbo {
                    ssbo_id,
                    ssbo_ptr_ty: ptr_ty,
                    var_id,
                    hidx_id,
                    slice_id,
                    mem_base_id,
                    direct_hi_lo,
                },
            );
        }
    }

    if cand_ssbos.is_empty() {
        return Stats::default();
    }

    // Require one unique `mem_base_id` defined in `main`'s entry chain so the uniform `FlatBdaInfo`
    // load dominates every rewritten access.
    let mut mem_base_id = None;
    for fs in cand_ssbos.values() {
        match mem_base_id {
            None => mem_base_id = Some(fs.mem_base_id),
            Some(prev) if prev == fs.mem_base_id => {}
            Some(_) => return Stats::default(),
        }
    }
    let Some(mem_base_id) = mem_base_id else {
        return Stats::default();
    };
    if !entry_block_defs.contains(&mem_base_id) {
        return Stats::default();
    }

    // Pass 3: collect element OpAccessChains and verify every consumer of every candidate ssbo/elem
    // in function bodies. Any ssbo with non-Load/Store users (e.g. OpAtomic*) is excluded.
    let mut cand_elems: HashMap<u32, FlatElem> = HashMap::new();
    let mut bad_ssbos: HashSet<u32> = HashSet::new();
    let mut elem_has_load: HashSet<u32> = HashSet::new();
    let mut elem_has_store: HashSet<u32> = HashSet::new();
    let mut hidx_other_uses: HashSet<u32> = HashSet::new();
    let hidx_candidates: HashSet<u32> = cand_ssbos.values().map(|f| f.hidx_id).collect();

    // First collect all valid `elem = OpAccessChain %ptr_sb_uint %ssbo %const_0 %dw`.
    let mut in_fn = false;
    for &(s, len, op) in &spans {
        if op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if op == OP_FUNCTION_END {
            in_fn = false;
            continue;
        }
        if !in_fn {
            continue;
        }
        let ws = &code[s..s + len];
        if op == OP_ACCESS_CHAIN && len == 6 && cand_ssbos.contains_key(&ws[3]) {
            if sb_ptrs.get(&ws[1]) == Some(&uint_ty) && u32_consts.get(&ws[4]) == Some(&0) {
                cand_elems.insert(
                    ws[2],
                    FlatElem {
                        ssbo_id: ws[3],
                        elem_ptr_ty: ws[1],
                        dw_id: ws[5],
                        direct_byte_off: None,
                        direct_dyn_off: None,
                        direct_dyn_max: 0,
                    },
                );
            } else {
                bad_ssbos.insert(ws[3]);
            }
            continue;
        }
        // Check if any instruction in a function body uses a candidate ssbo or hidx directly.
        // Skip literal-only operand slots (OpExtInst opcode, OpLoad/OpStore memory-access masks,
        // OpCompositeExtract/Insert/VectorShuffle literal indices, OpSwitch case literals).
        let id_args: &[u32] = match op {
            OP_STORE => &ws[1..3.min(len)],
            OP_LOAD => &ws[3..4.min(len)],
            OP_EXT_INST => &ws[5.min(len)..],
            OP_BRANCH | OP_BRANCH_CONDITIONAL => &ws[1..2.min(len)],
            OP_SWITCH => &ws[1..2.min(len)],
            79 => &ws[3..5.min(len)], // OpVectorShuffle
            81 => &ws[3..4.min(len)], // OpCompositeExtract
            82 => &ws[3..5.min(len)], // OpCompositeInsert
            _ => &ws[3.min(len)..],
        };
        for &arg in id_args {
            if cand_ssbos.contains_key(&arg) {
                bad_ssbos.insert(arg);
            }
            if hidx_candidates.contains(&arg) && !(op == OP_ACCESS_CHAIN && len == 5 && cand_ssbos.contains_key(&ws[2])) {
                hidx_other_uses.insert(arg);
            }
        }
    }

    // Now scan all function-body uses of `cand_elems`.
    in_fn = false;
    for &(s, len, op) in &spans {
        if op == OP_FUNCTION {
            in_fn = true;
            continue;
        }
        if op == OP_FUNCTION_END {
            in_fn = false;
            continue;
        }
        if !in_fn {
            continue;
        }
        let ws = &code[s..s + len];
        if op == OP_LOAD && len >= 4 && cand_elems.contains_key(&ws[3]) {
            elem_has_load.insert(ws[3]);
            continue;
        }
        if op == OP_STORE && len >= 3 && cand_elems.contains_key(&ws[1]) {
            elem_has_store.insert(ws[1]);
            if let Some(e) = cand_elems.get(&ws[2]) {
                bad_ssbos.insert(e.ssbo_id);
            }
            continue;
        }
        let id_args: &[u32] = match op {
            OP_STORE => &ws[1..3.min(len)],
            OP_LOAD => &ws[3..4.min(len)],
            OP_EXT_INST => &ws[5.min(len)..],
            OP_BRANCH | OP_BRANCH_CONDITIONAL => &ws[1..2.min(len)],
            OP_SWITCH => &ws[1..2.min(len)],
            79 => &ws[3..5.min(len)],
            81 => &ws[3..4.min(len)],
            82 => &ws[3..5.min(len)],
            _ => &ws[3.min(len)..],
        };
        for &arg in id_args {
            if let Some(e) = cand_elems.get(&arg) {
                bad_ssbos.insert(e.ssbo_id);
            }
        }
    }

    // Require every matched elem to have at least one Load or Store user.
    let mut ssbo_has_elem: HashSet<u32> = HashSet::new();
    for (&eid, elem) in &cand_elems {
        let l = elem_has_load.contains(&eid);
        let st = elem_has_store.contains(&eid);
        if !l && !st {
            bad_ssbos.insert(elem.ssbo_id);
        } else {
            ssbo_has_elem.insert(elem.ssbo_id);
        }
    }

    cand_ssbos.retain(|id, _| !bad_ssbos.contains(id) && ssbo_has_elem.contains(id));
    if cand_ssbos.is_empty() {
        return Stats::default();
    }
    cand_elems.retain(|_, e| cand_ssbos.contains_key(&e.ssbo_id));
    if cand_elems.is_empty() {
        return Stats::default();
    }

    // Known-zero low 32 bits of an SSA value (bounded recursion) used to:
    // 1. Elide redundant `lo & !3` masks when `lo` is already provably 4-byte aligned,
    // 2. Peel disjoint `OpBitwiseOr(base_lo, k)` constant offsets (`(known_zero_bits(base_lo) & k) == k`)
    //    into `FullBase { hi8, lo: base_lo } + k` so RADV CSEs the shared 64-bit base and folds `k`
    //    directly into `global_load_dword ... offset:k` (and coalesces adjacent loads), and
    // 3. Prove 4-byte alignment of bounded dynamic byte offsets (e.g. `bvh_triangle` `vertex * 12`)
    //    so mixed constant + bounded-dynamic BVH node reads stay on `DirectMode::FullBase`.
    fn known_zero_bits(
        vid: u32,
        depth: u8,
        code: &[u32],
        spans: &[(usize, usize, u32)],
        defs: &HashMap<u32, usize>,
        u32_consts: &HashMap<u32, u32>,
        u64_consts: &HashMap<u32, u64>,
    ) -> u32 {
        if depth > 8 {
            return 0;
        }
        if let Some(&c) = u32_consts.get(&vid) {
            return !c;
        }
        if let Some(&c) = u64_consts.get(&vid) {
            return !(c as u32);
        }
        let Some(&si) = defs.get(&vid) else {
            return 0;
        };
        let (s, len, op) = spans[si];
        let ws = &code[s..s + len];
        match op {
            OP_UCONVERT if len == 4 => known_zero_bits(ws[3], depth + 1, code, spans, defs, u32_consts, u64_consts),
            OP_SHIFT_LEFT_LOGICAL if len == 5 => {
                let sh = u32_consts.get(&ws[4]).copied().map(u64::from).or_else(|| u64_consts.get(&ws[4]).copied());
                let Some(sh) = sh else { return 0 };
                if sh < 32 {
                    let sh = sh as u32;
                    let z = known_zero_bits(ws[3], depth + 1, code, spans, defs, u32_consts, u64_consts);
                    ((1u32 << sh) - 1) | z.wrapping_shl(sh)
                } else {
                    0
                }
            }
            OP_BITWISE_AND if len == 5 => {
                known_zero_bits(ws[3], depth + 1, code, spans, defs, u32_consts, u64_consts)
                    | known_zero_bits(ws[4], depth + 1, code, spans, defs, u32_consts, u64_consts)
            }
            OP_BITWISE_OR if len == 5 => {
                known_zero_bits(ws[3], depth + 1, code, spans, defs, u32_consts, u64_consts)
                    & known_zero_bits(ws[4], depth + 1, code, spans, defs, u32_consts, u64_consts)
            }
            OP_IADD if len == 5 => {
                let za = known_zero_bits(ws[3], depth + 1, code, spans, defs, u32_consts, u64_consts);
                let zb = known_zero_bits(ws[4], depth + 1, code, spans, defs, u32_consts, u64_consts);
                let tz = (!(za & zb)).trailing_zeros();
                if tz >= 32 { !0 } else { (1u32 << tz) - 1 }
            }
            OP_IMUL if len == 5 => {
                let za = known_zero_bits(ws[3], depth + 1, code, spans, defs, u32_consts, u64_consts);
                let zb = known_zero_bits(ws[4], depth + 1, code, spans, defs, u32_consts, u64_consts);
                let tz = za.trailing_ones().saturating_add(zb.trailing_ones()).min(32);
                if tz >= 32 { !0 } else { (1u32 << tz) - 1 }
            }
            OP_SELECT if len == 6 => {
                known_zero_bits(ws[4], depth + 1, code, spans, defs, u32_consts, u64_consts)
                    & known_zero_bits(ws[5], depth + 1, code, spans, defs, u32_consts, u64_consts)
            }
            _ => 0,
        }
    }

    // Sound upper bound on an unsigned 32-bit SSA value (bounded recursion) used to verify that
    // dynamic byte offsets (e.g. `bvh_triangle` `vertex * 12 <= 180`) stay strictly within
    // `DIRECT_MAX_BYTE_OFF` (`64 KiB`, the size of `FLAT_BDA_NULL_BYTES`).
    fn known_max_u32(
        vid: u32,
        depth: u8,
        code: &[u32],
        spans: &[(usize, usize, u32)],
        defs: &HashMap<u32, usize>,
        u32_consts: &HashMap<u32, u32>,
    ) -> u32 {
        if depth > 8 {
            return u32::MAX;
        }
        if let Some(&c) = u32_consts.get(&vid) {
            return c;
        }
        let Some(&si) = defs.get(&vid) else {
            return u32::MAX;
        };
        let (s, len, op) = spans[si];
        let ws = &code[s..s + len];
        match op {
            OP_BITWISE_AND if len == 5 => {
                let ma = known_max_u32(ws[3], depth + 1, code, spans, defs, u32_consts);
                let mb = known_max_u32(ws[4], depth + 1, code, spans, defs, u32_consts);
                ma.min(mb)
            }
            OP_BITFIELD_UEXTRACT if len == 6 => {
                if let Some(&cnt) = u32_consts.get(&ws[5]) {
                    if cnt == 0 {
                        0
                    } else if cnt < 32 {
                        (1u32 << cnt) - 1
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                }
            }
            OP_SHIFT_RIGHT_LOGICAL if len == 5 => {
                if let Some(&sh) = u32_consts.get(&ws[4])
                    && sh < 32
                {
                    known_max_u32(ws[3], depth + 1, code, spans, defs, u32_consts) >> sh
                } else {
                    u32::MAX
                }
            }
            OP_SHIFT_LEFT_LOGICAL if len == 5 => {
                if let Some(&sh) = u32_consts.get(&ws[4])
                    && sh < 32
                {
                    let m = known_max_u32(ws[3], depth + 1, code, spans, defs, u32_consts);
                    if m <= (u32::MAX >> sh) { m << sh } else { u32::MAX }
                } else {
                    u32::MAX
                }
            }
            OP_IMUL if len == 5 => {
                let ma = known_max_u32(ws[3], depth + 1, code, spans, defs, u32_consts);
                let mb = known_max_u32(ws[4], depth + 1, code, spans, defs, u32_consts);
                ma.saturating_mul(mb)
            }
            OP_IADD if len == 5 => {
                let ma = known_max_u32(ws[3], depth + 1, code, spans, defs, u32_consts);
                let mb = known_max_u32(ws[4], depth + 1, code, spans, defs, u32_consts);
                ma.saturating_add(mb)
            }
            OP_BITWISE_OR if len == 5 => {
                let ma = known_max_u32(ws[3], depth + 1, code, spans, defs, u32_consts);
                let mb = known_max_u32(ws[4], depth + 1, code, spans, defs, u32_consts);
                ma.saturating_add(mb)
            }
            OP_SELECT if len == 6 => {
                let ma = known_max_u32(ws[4], depth + 1, code, spans, defs, u32_consts);
                let mb = known_max_u32(ws[5], depth + 1, code, spans, defs, u32_consts);
                ma.max(mb)
            }
            _ => u32::MAX,
        }
    }

    // Classify each surviving `FlatSsbo` for direct 64-bit VA reconstruction: if `slice` came
    // from `(hi8 << 1) | (lo >> 31)` and every element's `dw` came from
    // `(((lo & 0x7fff_ffff) + byte_off) >> 2) + dw_k` with 4-byte-aligned constant or provably
    // bounded dynamic offsets `< 64 KiB`, bypass the slice-split/reconstruct round-trip completely.
    let is_lo_masked = |id: u32, lo_id: u32| -> bool {
        defs.get(&id).is_some_and(|&si| {
            let ws = &code[spans[si].0..spans[si].0 + spans[si].1];
            spans[si].2 == OP_BITWISE_AND
                && ws.len() == 5
                && ((ws[3] == lo_id && u32_consts.get(&ws[4]) == Some(&LO_SLICE_MASK))
                    || (ws[4] == lo_id && u32_consts.get(&ws[3]) == Some(&LO_SLICE_MASK)))
        })
    };
    // Returns `(dyn_byte_id, dyn_byte_max, const_byte_off)`.
    let extract_shifted = |id: u32, lo_id: u32| -> Option<(Option<u32>, u32, u32)> {
        let &si = defs.get(&id)?;
        let ws = &code[spans[si].0..spans[si].0 + spans[si].1];
        if spans[si].2 != OP_SHIFT_RIGHT_LOGICAL || ws.len() != 5 || u32_consts.get(&ws[4]) != Some(&2) {
            return None;
        }
        let inner = ws[3];
        if is_lo_masked(inner, lo_id) {
            return Some((None, 0, 0));
        }
        let &isi = defs.get(&inner)?;
        let iws = &code[spans[isi].0..spans[isi].0 + spans[isi].1];
        if spans[isi].2 == OP_IADD && iws.len() == 5 {
            for (m, c) in [(iws[3], iws[4]), (iws[4], iws[3])] {
                if is_lo_masked(m, lo_id) {
                    if let Some(&k) = u32_consts.get(&c) {
                        if k & 3 == 0 && k < DIRECT_MAX_BYTE_OFF {
                            return Some((None, 0, k));
                        }
                    } else {
                        // INVARIANT (#228): A dynamic byte offset (such as `bvh_triangle`'s
                        // `vertex * 12`) is safe on `DirectMode::FullBase` iff it is provably
                        // 4-byte aligned (`(known_zero_bits & 3) == 3`) and strictly bounded
                        // below `DIRECT_MAX_BYTE_OFF` (`64 KiB`, `FLAT_BDA_NULL_BYTES`).
                        let z = known_zero_bits(c, 0, code, &spans, &defs, &u32_consts, &u64_consts);
                        let mx = known_max_u32(c, 0, code, &spans, &defs, &u32_consts);
                        if (z & 3) == 3 && mx < DIRECT_MAX_BYTE_OFF {
                            return Some((Some(c), mx, 0));
                        }
                    }
                }
            }
        }
        None
    };
    let extract_byte_off = |dw_id: u32, lo_id: u32| -> Option<(Option<u32>, u32, u32)> {
        if let Some(res) = extract_shifted(dw_id, lo_id) {
            return Some(res);
        }
        let &si = defs.get(&dw_id)?;
        let ws = &code[spans[si].0..spans[si].0 + spans[si].1];
        if spans[si].2 == OP_IADD && ws.len() == 5 {
            for (base_dw, c) in [(ws[3], ws[4]), (ws[4], ws[3])] {
                if let Some(&dw_k) = u32_consts.get(&c)
                    && dw_k < DIRECT_MAX_BYTE_OFF / 4
                    && let Some((dyn_id, dyn_max, byte_k)) = extract_shifted(base_dw, lo_id)
                {
                    let total = byte_k.checked_add(dw_k << 2)?;
                    if dyn_max.checked_add(total).is_some_and(|t| t < DIRECT_MAX_BYTE_OFF) {
                        return Some((dyn_id, dyn_max, total));
                    }
                }
            }
        }
        None
    };

    let mut ssbo_elem_info: HashMap<u32, (bool, bool)> = HashMap::with_capacity(cand_ssbos.len());
    for elem in cand_elems.values_mut() {
        let entry = ssbo_elem_info.entry(elem.ssbo_id).or_insert((true, false));
        if let Some((_, lo_id)) = cand_ssbos[&elem.ssbo_id].direct_hi_lo {
            if let Some((dyn_id, dyn_max, off)) = extract_byte_off(elem.dw_id, lo_id) {
                elem.direct_byte_off = Some(off);
                elem.direct_dyn_off = dyn_id;
                elem.direct_dyn_max = dyn_max;
                if off > 0 || dyn_id.is_some() {
                    entry.1 = true;
                }
            } else {
                entry.0 = false;
            }
        } else {
            entry.0 = false;
        }
    }

    let mut ssbo_max_off: HashMap<u32, u32> = HashMap::with_capacity(cand_ssbos.len());
    for elem in cand_elems.values() {
        if let Some(off) = elem.direct_byte_off {
            let max_total = elem.direct_dyn_max.saturating_add(off);
            let entry = ssbo_max_off.entry(elem.ssbo_id).or_insert(0);
            *entry = (*entry).max(max_total);
        }
    }

    let mut ssbo_mode: HashMap<u32, DirectMode> = HashMap::with_capacity(cand_ssbos.len());
    let mut ssbo_peeled_off: HashMap<u32, u32> = HashMap::new();
    let mut extra_u64_offsets: Vec<u64> = Vec::new();
    for (&sid, fs) in &cand_ssbos {
        let mode = match (fs.direct_hi_lo, ssbo_elem_info.get(&sid).copied()) {
            (Some((hi8, lo)), Some((true, has_nonzero_off))) => {
                // INVARIANT (#228): Peeling `lo = OpBitwiseOr(base_lo, k)` into `FullBase(base_lo) + k`
                // is exact iff `(known_zero_bits(base_lo) & k) == k` (so `base_lo | k == base_lo + k`
                // with zero carry into `hi8`), `k & 3 == 0` (preserves `& !3` alignment), and
                // `max_elem_off + k < DIRECT_MAX_BYTE_OFF` (preserves `FLAT_BDA_NULL_BYTES` bounds).
                let max_off = ssbo_max_off.get(&sid).copied().unwrap_or(0);
                let mut peeled: Option<(u32, u32)> = None;
                if let Some(&lsi) = defs.get(&lo) {
                    let (ls, llen, lop) = spans[lsi];
                    if lop == OP_BITWISE_OR && llen == 5 {
                        let lws = &code[ls..ls + llen];
                        for (base_cand, k_id) in [(lws[3], lws[4]), (lws[4], lws[3])] {
                            if let Some(&k) = u32_consts.get(&k_id)
                                && k > 0
                                && k & 3 == 0
                                && max_off.checked_add(k).is_some_and(|t| t < DIRECT_MAX_BYTE_OFF)
                            {
                                let z = known_zero_bits(base_cand, 0, code, &spans, &defs, &u32_consts, &u64_consts);
                                if (z & k) == k {
                                    peeled = Some((base_cand, k));
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some((base_lo, k)) = peeled {
                    ssbo_peeled_off.insert(sid, k);
                    let lo_aligned =
                        (known_zero_bits(base_lo, 0, code, &spans, &defs, &u32_consts, &u64_consts) & 3) == 3;
                    DirectMode::FullBase { hi8, lo: base_lo, lo_aligned }
                } else {
                    let lo_aligned = (known_zero_bits(lo, 0, code, &spans, &defs, &u32_consts, &u64_consts) & 3) == 3;
                    if has_nonzero_off {
                        DirectMode::FullBase { hi8, lo, lo_aligned }
                    } else {
                        DirectMode::HiBaseOnly { hi8, lo, lo_aligned }
                    }
                }
            }
            _ => DirectMode::SliceFallback,
        };
        ssbo_mode.insert(sid, mode);
    }
    for elem in cand_elems.values_mut() {
        if let Some(&k) = ssbo_peeled_off.get(&elem.ssbo_id)
            && let Some(off) = elem.direct_byte_off
        {
            elem.direct_byte_off = Some(off + k);
        }
    }
    for elem in cand_elems.values() {
        if matches!(ssbo_mode[&elem.ssbo_id], DirectMode::FullBase { .. })
            && let Some(off) = elem.direct_byte_off
            && off > 0
        {
            extra_u64_offsets.push(u64::from(off));
        }
    }
    extra_u64_offsets.sort_unstable();
    extra_u64_offsets.dedup();

    // Pick a deterministic `(var_id, ssbo_ptr_ty, elem_ptr_ty)` from the first matched ssbo/elem
    // for loading `FlatBdaInfo` at `mem_base + FLAT_BDA_INFO`.
    let first_elem = cand_elems.values().copied().min_by_key(|e| e.ssbo_id).unwrap();
    let info_ssbo = cand_ssbos[&first_elem.ssbo_id];
    let info_elem_ptr_ty = first_elem.elem_ptr_ty;

    // ID allocator starting from the module's current bound.
    let mut next_id = code[3];

    // Prepare new global types/constants to insert right before the first `OpFunction`.
    let mut globals_add: Vec<u32> = Vec::new();
    let bool_ty = match bool_ty {
        Some(id) => id,
        None => {
            let id = next_id;
            next_id += 1;
            push_inst(&mut globals_add, OP_TYPE_BOOL, &[id]);
            id
        }
    };
    let ulong_ty = match ulong_ty {
        Some(id) => id,
        None => {
            let id = next_id;
            next_id += 1;
            push_inst(&mut globals_add, OP_TYPE_INT, &[id, 64, 0]);
            id
        }
    };
    let uvec2_ty = match uvec2_ty {
        Some(id) => id,
        None => {
            let id = next_id;
            next_id += 1;
            push_inst(&mut globals_add, OP_TYPE_VECTOR, &[id, uint_ty, 2]);
            id
        }
    };
    let psb_uint_ptr_ty = match psb_uint_ptr_ty {
        Some(id) => id,
        None => {
            let id = next_id;
            next_id += 1;
            push_inst(&mut globals_add, OP_TYPE_POINTER, &[id, SC_PHYSICAL_STORAGE_BUFFER, uint_ty]);
            id
        }
    };

    let get_u32 = |v: u32, buf: &mut Vec<u32>, next_id: &mut u32, map: &mut HashMap<u32, u32>| -> u32 {
        if let Some(&id) = map.get(&v) {
            return id;
        }
        let id = *next_id;
        *next_id += 1;
        push_inst(buf, OP_CONSTANT, &[uint_ty, id, v]);
        map.insert(v, id);
        id
    };
    let get_u64 = |v: u64, buf: &mut Vec<u32>, next_id: &mut u32, map: &mut HashMap<u64, u32>| -> u32 {
        if let Some(&id) = map.get(&v) {
            return id;
        }
        let id = *next_id;
        *next_id += 1;
        push_inst(buf, OP_CONSTANT, &[ulong_ty, id, v as u32, (v >> 32) as u32]);
        map.insert(v, id);
        id
    };

    let c_u0 = get_u32(0, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_u1 = get_u32(1, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_u2 = get_u32(2, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_u3 = get_u32(3, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_flat_views = get_u32(FLAT_VIEWS, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_direct_hi_lim = get_u32(DIRECT_HI_LIMIT, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_u_not3 = get_u32(!3u32, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_bda_slot = get_u32(FLAT_BDA_INFO, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_heap_max = get_u32(HEAP_MAX, &mut globals_add, &mut next_id, &mut u32_const_by_val);
    let c_ul2 = get_u64(2, &mut globals_add, &mut next_id, &mut u64_const_by_val);
    let c_ul31 = get_u64(31, &mut globals_add, &mut next_id, &mut u64_const_by_val);
    for off in extra_u64_offsets {
        let _ = get_u64(off, &mut globals_add, &mut next_id, &mut u64_const_by_val);
    }

    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    let need_full_da = !use_aligned_4g || ssbo_mode.values().any(|m| matches!(m, DirectMode::SliceFallback));

    // Pre-allocate IDs for the hoisted `FlatBdaInfo` load (`win_lo/hi`, `null_lo/hi`,
    // `win_da`, `null_da`) and per-ssbo bounds-selected `slice_base`.
    let win_lo_id = alloc();
    let win_hi_id = alloc();
    let win_da_id = alloc();
    let null_lo_id = alloc();
    let null_hi_id = alloc();
    let null_da_id = alloc();
    let mut slice_base_of: HashMap<u32, u32> = HashMap::with_capacity(cand_ssbos.len());
    for &sid in cand_ssbos.keys() {
        slice_base_of.insert(sid, alloc());
    }

    // Drop `NonUniform` on rewritten ssbos, elems, and single-use hidxs; drop OpName/OpDecorate on
    // removed ssbo IDs so `spirv-val` sees zero dangling decoration targets.
    let mut drop_nonu: HashSet<u32> = HashSet::new();
    for fs in cand_ssbos.values() {
        drop_nonu.insert(fs.ssbo_id);
        if !hidx_other_uses.contains(&fs.hidx_id) {
            drop_nonu.insert(fs.hidx_id);
        }
    }
    for &eid in cand_elems.keys() {
        drop_nonu.insert(eid);
    }

    // Pass 4: emit rewritten SPIR-V.
    let mut out: Vec<u32> = Vec::with_capacity(code.len() + cand_elems.len() * 32 + 96);
    out.extend_from_slice(&code[..5]);

    let mut inserted_int64 = has_int64;
    let mut inserted_globals = false;
    let mut inserted_info_load = false;
    let mut stats = Stats { ssbos_rewritten: cand_ssbos.len(), ..Stats::default() };

    let emit_u64_pair = |out: &mut Vec<u32>,
                         alloc: &mut dyn FnMut() -> u32,
                         info_ssbo_id: u32,
                         c_lo: u32,
                         c_hi: u32,
                         v_lo: u32,
                         v_hi: u32,
                         dst_id: u32| {
        let p_lo = alloc();
        let p_hi = alloc();
        let vec_id = alloc();
        push_inst(out, OP_ACCESS_CHAIN, &[info_elem_ptr_ty, p_lo, info_ssbo_id, c_u0, c_lo]);
        push_inst(out, OP_LOAD, &[uint_ty, v_lo, p_lo]);
        push_inst(out, OP_ACCESS_CHAIN, &[info_elem_ptr_ty, p_hi, info_ssbo_id, c_u0, c_hi]);
        push_inst(out, OP_LOAD, &[uint_ty, v_hi, p_hi]);
        push_inst(out, OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, vec_id, v_lo, v_hi]);
        push_inst(out, OP_BITCAST, &[ulong_ty, dst_id, vec_id]);
    };

    let mem_base_si = defs[&mem_base_id];
    for (si, &(s, len, op)) in spans.iter().enumerate() {
        let ws = &code[s..s + len];

        // Insert OpCapability Int64 right after existing capabilities if absent.
        if !inserted_int64 && op != OP_CAPABILITY {
            push_inst(&mut out, OP_CAPABILITY, &[CAP_INT64]);
            inserted_int64 = true;
        }
        // Insert new types & constants right before the first OpFunction.
        if !inserted_globals && op == OP_FUNCTION {
            out.extend_from_slice(&globals_add);
            inserted_globals = true;
        }
        // Drop OpName / OpDecorate targeting removed flat_ssbo IDs, and NonUniform on rewritten IDs.
        if op == OP_NAME && len >= 2 && cand_ssbos.contains_key(&ws[1]) {
            continue;
        }
        if op == OP_DECORATE && len >= 3 {
            if cand_ssbos.contains_key(&ws[1]) {
                continue;
            }
            if ws[2] == DEC_NON_UNIFORM && drop_nonu.contains(&ws[1]) {
                continue;
            }
        }

        // Replace flat_ssbo OpAccessChain once per flat lookup with bounds-selected `sbase`.
        if op == OP_ACCESS_CHAIN && len == 5 && cand_ssbos.contains_key(&ws[2]) {
            let fs = cand_ssbos[&ws[2]];
            let sbase = slice_base_of[&fs.ssbo_id];
            match ssbo_mode[&fs.ssbo_id] {
                DirectMode::HiBaseOnly { hi8, .. } if use_aligned_4g => {
                    // INVARIANT (#228): `window_da` and `null_da_4g` both have low 32 bits == 0,
                    // so `sbase` is just the selected high 32-bit dword (`in_win ? win_hi + hi8 :
                    // null_hi`); each element packs `uvec2(lo & !3, sbase)` directly with zero
                    // 64-bit carry-add (`v_add_co_u32` / `v_add_co_ci_u32`).
                    let in_win = alloc();
                    let w_hi = alloc();
                    push_inst(&mut out, OP_ULESS_THAN, &[bool_ty, in_win, hi8, c_direct_hi_lim]);
                    push_inst(&mut out, OP_IADD, &[uint_ty, w_hi, win_hi_id, hi8]);
                    push_inst(&mut out, OP_SELECT, &[uint_ty, sbase, in_win, w_hi, null_hi_id]);
                }
                DirectMode::HiBaseOnly { hi8, .. } => {
                    // `in_win ? pack64(win_lo, win_hi + hi8) : pack64(null_lo, null_hi)`.
                    // Adding `hi8 << 32` only touches the high 32 bits (zero carry from low),
                    // eliminating the 64-bit shift and carry-add chain on RADV ACO.
                    let in_win = alloc();
                    let w_hi = alloc();
                    let b_lo = alloc();
                    let b_hi = alloc();
                    let b_vec = alloc();
                    push_inst(&mut out, OP_ULESS_THAN, &[bool_ty, in_win, hi8, c_direct_hi_lim]);
                    push_inst(&mut out, OP_IADD, &[uint_ty, w_hi, win_hi_id, hi8]);
                    push_inst(&mut out, OP_SELECT, &[uint_ty, b_lo, in_win, win_lo_id, null_lo_id]);
                    push_inst(&mut out, OP_SELECT, &[uint_ty, b_hi, in_win, w_hi, null_hi_id]);
                    push_inst(&mut out, OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, b_vec, b_lo, b_hi]);
                    push_inst(&mut out, OP_BITCAST, &[ulong_ty, sbase, b_vec]);
                }
                DirectMode::FullBase { hi8, lo, lo_aligned } if use_aligned_4g => {
                    // INVARIANT (#228): `window_da` and `null_da_4g` both have low 32 bits == 0,
                    // and `null_buf` is `8 GiB + 64 KiB` so `pack64(lo & !3, null_hi) + off`
                    // (`off < 64 KiB`) stays strictly inside `null_buf` with zero 64-bit carry-add
                    // on the base address.
                    let in_win = alloc();
                    let w_hi = alloc();
                    let hi_sel = alloc();
                    let b_vec = alloc();
                    push_inst(&mut out, OP_ULESS_THAN, &[bool_ty, in_win, hi8, c_direct_hi_lim]);
                    push_inst(&mut out, OP_IADD, &[uint_ty, w_hi, win_hi_id, hi8]);
                    push_inst(&mut out, OP_SELECT, &[uint_ty, hi_sel, in_win, w_hi, null_hi_id]);
                    let lo_al = if lo_aligned {
                        lo
                    } else {
                        let id = alloc();
                        push_inst(&mut out, OP_BITWISE_AND, &[uint_ty, id, lo, c_u_not3]);
                        id
                    };
                    push_inst(&mut out, OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, b_vec, lo_al, hi_sel]);
                    push_inst(&mut out, OP_BITCAST, &[ulong_ty, sbase, b_vec]);
                }
                DirectMode::FullBase { hi8, lo, lo_aligned } => {
                    // `in_win ? (pack64(win_lo, win_hi + hi8) + u64(lo & !3)) : null_slice_da`.
                    let in_win = alloc();
                    let w_hi = alloc();
                    let w_vec = alloc();
                    let w_hi64 = alloc();
                    let lo64 = alloc();
                    let w_ptr = alloc();
                    push_inst(&mut out, OP_ULESS_THAN, &[bool_ty, in_win, hi8, c_direct_hi_lim]);
                    push_inst(&mut out, OP_IADD, &[uint_ty, w_hi, win_hi_id, hi8]);
                    push_inst(&mut out, OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, w_vec, win_lo_id, w_hi]);
                    push_inst(&mut out, OP_BITCAST, &[ulong_ty, w_hi64, w_vec]);
                    let lo_al = if lo_aligned {
                        lo
                    } else {
                        let id = alloc();
                        push_inst(&mut out, OP_BITWISE_AND, &[uint_ty, id, lo, c_u_not3]);
                        id
                    };
                    push_inst(&mut out, OP_UCONVERT, &[ulong_ty, lo64, lo_al]);
                    push_inst(&mut out, OP_IADD, &[ulong_ty, w_ptr, w_hi64, lo64]);
                    push_inst(&mut out, OP_SELECT, &[ulong_ty, sbase, in_win, w_ptr, null_da_id]);
                }
                DirectMode::SliceFallback => {
                    // `in_win ? (win_da + (u64(slice) << 31)) : null_slice_da`.
                    let in_win = alloc();
                    let sl64 = alloc();
                    let sl_off = alloc();
                    let w_base = alloc();
                    push_inst(&mut out, OP_ULESS_THAN, &[bool_ty, in_win, fs.slice_id, c_flat_views]);
                    push_inst(&mut out, OP_UCONVERT, &[ulong_ty, sl64, fs.slice_id]);
                    push_inst(&mut out, OP_SHIFT_LEFT_LOGICAL, &[ulong_ty, sl_off, sl64, c_ul31]);
                    push_inst(&mut out, OP_IADD, &[ulong_ty, w_base, win_da_id, sl_off]);
                    push_inst(&mut out, OP_SELECT, &[ulong_ty, sbase, in_win, w_base, null_da_id]);
                }
            }
            continue;
        }

        // Replace elem OpAccessChain with purely linear PhysicalStorageBuffer pointer.
        if op == OP_ACCESS_CHAIN && len == 6 && cand_elems.contains_key(&ws[2]) {
            let eid = ws[2];
            let elem = cand_elems[&eid];
            let sbase = slice_base_of[&elem.ssbo_id];
            match ssbo_mode[&elem.ssbo_id] {
                DirectMode::HiBaseOnly { lo, lo_aligned, .. } if use_aligned_4g => {
                    let lo_al = if lo_aligned {
                        lo
                    } else {
                        let id = alloc();
                        push_inst(&mut out, OP_BITWISE_AND, &[uint_ty, id, lo, c_u_not3]);
                        id
                    };
                    let vec_id = alloc();
                    let addr = alloc();
                    push_inst(&mut out, OP_COMPOSITE_CONSTRUCT, &[uvec2_ty, vec_id, lo_al, sbase]);
                    push_inst(&mut out, OP_BITCAST, &[ulong_ty, addr, vec_id]);
                    push_inst(&mut out, OP_CONVERT_UTOPTR, &[psb_uint_ptr_ty, eid, addr]);
                }
                DirectMode::HiBaseOnly { lo, lo_aligned, .. } => {
                    let lo_al = if lo_aligned {
                        lo
                    } else {
                        let id = alloc();
                        push_inst(&mut out, OP_BITWISE_AND, &[uint_ty, id, lo, c_u_not3]);
                        id
                    };
                    let lo64 = alloc();
                    let addr = alloc();
                    push_inst(&mut out, OP_UCONVERT, &[ulong_ty, lo64, lo_al]);
                    push_inst(&mut out, OP_IADD, &[ulong_ty, addr, sbase, lo64]);
                    push_inst(&mut out, OP_CONVERT_UTOPTR, &[psb_uint_ptr_ty, eid, addr]);
                }
                DirectMode::FullBase { .. } => {
                    let off = elem.direct_byte_off.unwrap_or(0);
                    let base_addr = if let Some(dyn_id) = elem.direct_dyn_off {
                        let dyn64 = alloc();
                        let a = alloc();
                        push_inst(&mut out, OP_UCONVERT, &[ulong_ty, dyn64, dyn_id]);
                        push_inst(&mut out, OP_IADD, &[ulong_ty, a, sbase, dyn64]);
                        a
                    } else {
                        sbase
                    };
                    let addr = if off == 0 {
                        base_addr
                    } else {
                        let a = alloc();
                        let c_off = u64_const_by_val[&u64::from(off)];
                        push_inst(&mut out, OP_IADD, &[ulong_ty, a, base_addr, c_off]);
                        a
                    };
                    push_inst(&mut out, OP_CONVERT_UTOPTR, &[psb_uint_ptr_ty, eid, addr]);
                }
                DirectMode::SliceFallback => {
                    let dw64 = alloc();
                    let bo = alloc();
                    let addr = alloc();
                    push_inst(&mut out, OP_UCONVERT, &[ulong_ty, dw64, elem.dw_id]);
                    push_inst(&mut out, OP_SHIFT_LEFT_LOGICAL, &[ulong_ty, bo, dw64, c_ul2]);
                    push_inst(&mut out, OP_IADD, &[ulong_ty, addr, sbase, bo]);
                    push_inst(&mut out, OP_CONVERT_UTOPTR, &[psb_uint_ptr_ty, eid, addr]);
                }
            }
            continue;
        }

        // Add `Aligned 4` to rewritten OpLoad / OpStore instructions (required for PhysicalStorageBuffer).
        if op == OP_LOAD && len >= 4 && cand_elems.contains_key(&ws[3]) {
            stats.loads_rewritten += 1;
            emit_with_aligned4(&mut out, ws, 4);
            continue;
        }
        if op == OP_STORE && len >= 3 && cand_elems.contains_key(&ws[1]) {
            stats.stores_rewritten += 1;
            emit_with_aligned4(&mut out, ws, 3);
            continue;
        }

        // Copy instruction as-is.
        out.extend_from_slice(ws);

        // Immediately after `%mem_base`'s defining instruction in `main`'s entry block, emit the
        // single uniform `FlatBdaInfo` load from `mem_base + FLAT_BDA_INFO`.
        if si == mem_base_si && !inserted_info_load {
            inserted_info_load = true;
            let info_slot = alloc();
            let info_idx = alloc();
            let info_ssbo_id = alloc();
            push_inst(&mut out, OP_IADD, &[uint_ty, info_slot, mem_base_id, c_bda_slot]);
            push_inst(&mut out, OP_EXT_INST, &[uint_ty, info_idx, glsl_ext, GLSL_UMIN, info_slot, c_heap_max]);
            push_inst(&mut out, OP_ACCESS_CHAIN, &[info_ssbo.ssbo_ptr_ty, info_ssbo_id, info_ssbo.var_id, info_idx]);
            if need_full_da {
                emit_u64_pair(&mut out, &mut alloc, info_ssbo_id, c_u0, c_u1, win_lo_id, win_hi_id, win_da_id);
                emit_u64_pair(&mut out, &mut alloc, info_ssbo_id, c_u2, c_u3, null_lo_id, null_hi_id, null_da_id);
            } else {
                let p_win_hi = alloc();
                let p_null_hi = alloc();
                push_inst(&mut out, OP_ACCESS_CHAIN, &[info_elem_ptr_ty, p_win_hi, info_ssbo_id, c_u0, c_u1]);
                push_inst(&mut out, OP_LOAD, &[uint_ty, win_hi_id, p_win_hi]);
                push_inst(&mut out, OP_ACCESS_CHAIN, &[info_elem_ptr_ty, p_null_hi, info_ssbo_id, c_u0, c_u3]);
                push_inst(&mut out, OP_LOAD, &[uint_ty, null_hi_id, p_null_hi]);
            }
        }
    }

    out[3] = next_id;
    *code = Cow::Owned(out);
    stats
}

/// Emits an `OpLoad` (`fixed_words = 4`) or `OpStore` (`fixed_words = 3`) with `Aligned 4`
/// inserted in SPIR-V 3.26 bit order (right after the `MemoryAccess` mask, before any scope IDs).
fn emit_with_aligned4(out: &mut Vec<u32>, ws: &[u32], fixed_words: usize) {
    let op = ws[0] & 0xffff;
    if ws.len() == fixed_words {
        let mut ops = Vec::with_capacity(fixed_words + 1);
        ops.extend_from_slice(&ws[1..]);
        ops.push(MEM_ACCESS_ALIGNED);
        ops.push(4);
        push_inst(out, op, &ops);
    } else if ws[fixed_words] & MEM_ACCESS_ALIGNED != 0 {
        out.extend_from_slice(ws);
    } else {
        let mut ops = Vec::with_capacity(ws.len());
        ops.extend_from_slice(&ws[1..fixed_words]);
        ops.push(ws[fixed_words] | MEM_ACCESS_ALIGNED);
        ops.push(4);
        ops.extend_from_slice(&ws[fixed_words + 1..]);
        push_inst(out, op, &ops);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![((operands.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(operands);
        v
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    }

    /// Builds a minimal synthetic SPIR-V module matching `dxil-spirv`'s `memory_flat` lowering
    /// (including `MakePointerVisible | NonPrivatePointer` on load and `MakePointerAvailable |
    /// NonPrivatePointer` on store) and verifies that `apply` rewrites both, preserves coherent
    /// flags for `coherent::device_scope`, and removes `NonUniform`.
    #[test]
    fn rewrites_flat_load_and_store_and_preserves_coherent_flags() {
        let mut words: Vec<u32> = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        let mut add = |op: u32, ops: &[u32]| words.extend(inst(op, ops));

        // Capabilities & memory model (no Int64 yet — tests Int64 insertion too).
        add(OP_CAPABILITY, &[1]); // Shader
        add(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        let mut ext_ops = vec![10];
        ext_ops.extend(encode_str("GLSL.std.450"));
        add(OP_EXT_INST_IMPORT, &ext_ops);
        add(OP_MEMORY_MODEL, &[ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_VULKAN]);

        // Decorations: NonUniform on hidx (45), ssbo (46), elem_load (47), elem_store (48).
        for id in [45, 46, 47, 48] {
            add(OP_DECORATE, &[id, DEC_NON_UNIFORM]);
        }

        // Types & constants.
        add(OP_TYPE_INT, &[1, 32, 0]); // %1 = uint
        add(29, &[2, 1]); // %2 = runtimearr uint
        add(30, &[3, 2]); // %3 = struct { runtimearr uint }
        add(OP_TYPE_POINTER, &[4, SC_STORAGE_BUFFER, 3]); // %4 = ptr SB SSBO
        add(OP_TYPE_POINTER, &[5, SC_STORAGE_BUFFER, 1]); // %5 = ptr SB uint
        add(OP_CONSTANT, &[1, 20, 0]);
        add(OP_CONSTANT, &[1, 21, 1]);
        add(OP_CONSTANT, &[1, 22, 31]);
        add(OP_CONSTANT, &[1, 23, FLAT_VIEWS]); // 64
        add(OP_CONSTANT, &[1, 24, HEAP_MAX]); // 2097151
        add(OP_CONSTANT, &[1, 25, 5]); // scope = QueueFamily

        // Function body.
        add(OP_FUNCTION, &[90, 91, 0, 92]);
        add(OP_LABEL, &[30]);
        add(OP_LOAD, &[1, 31, 93]); // %31 = mem_base (in entry block)
        add(OP_LOAD, &[1, 32, 94]); // %32 = lo
        add(OP_LOAD, &[1, 33, 95]); // %33 = hi
        add(OP_SHIFT_LEFT_LOGICAL, &[1, 40, 33, 21]); // hi << 1
        add(OP_SHIFT_RIGHT_LOGICAL, &[1, 41, 32, 22]); // lo >> 31
        add(OP_BITWISE_OR, &[1, 42, 40, 41]); // slice
        add(OP_EXT_INST, &[1, 43, 10, GLSL_UMIN, 42, 23]); // clamped = UMin(slice, 64)
        add(OP_IADD, &[1, 44, 31, 43]); // slot = mem_base + clamped
        add(OP_EXT_INST, &[1, 45, 10, GLSL_UMIN, 44, 24]); // hidx = UMin(slot, 2097151)
        add(OP_ACCESS_CHAIN, &[4, 46, 96, 45]); // ssbo = var[hidx]
        add(OP_ACCESS_CHAIN, &[5, 47, 46, 20, 32]); // elem_load
        add(OP_LOAD, &[1, 50, 47, 0x30, 25]); // MakePointerVisible | NonPrivatePointer %25
        add(OP_ACCESS_CHAIN, &[5, 48, 46, 20, 32]); // elem_store
        add(OP_STORE, &[48, 50, 0x28, 25]); // MakePointerAvailable | NonPrivatePointer %25
        add(253, &[]); // OpReturn
        add(OP_FUNCTION_END, &[]);

        let mut cow = Cow::Owned(words);
        let st = apply(&mut cow);
        assert_eq!(st, Stats { ssbos_rewritten: 1, loads_rewritten: 1, stores_rewritten: 1 });

        // Running coherent::device_scope afterwards must still mark the BDA load Volatile (0x1).
        let marked = crate::spv_pass::coherent::device_scope(&mut cow);
        assert_eq!(marked, 1, "coherent::device_scope must still mark BDA load Volatile");

        // Scan output: verify Int64 inserted, NonUniform dropped, Aligned 4 before scope ID.
        let mut saw_int64 = false;
        let mut saw_nonu = false;
        let mut saw_aligned_coherent_load = false;
        let mut saw_aligned_coherent_store = false;
        let mut i = 5;
        while i < cow.len() {
            let op = cow[i] & 0xffff;
            let len = (cow[i] >> 16) as usize;
            let ws = &cow[i..i + len];
            if op == OP_CAPABILITY && ws[1] == CAP_INT64 {
                saw_int64 = true;
            }
            if op == OP_DECORATE && ws[2] == DEC_NON_UNIFORM {
                saw_nonu = true;
            }
            if op == OP_LOAD && ws[2] == 50 {
                // Volatile (0x1) | Aligned (0x2) | MakePointerVisible (0x10) | NonPrivatePointer (0x20) = 0x33
                assert_eq!(ws, &[((7u32 << 16) | OP_LOAD), 1, 50, 47, 0x33, 4, 25]);
                saw_aligned_coherent_load = true;
            }
            if op == OP_STORE && ws[1] == 48 {
                // Aligned (0x2) | MakePointerAvailable (0x8) | NonPrivatePointer (0x20) = 0x2a
                assert_eq!(ws, &[((6u32 << 16) | OP_STORE), 48, 50, 0x2a, 4, 25]);
                saw_aligned_coherent_store = true;
            }
            i += len;
        }
        assert!(saw_int64);
        assert!(!saw_nonu);
        assert!(saw_aligned_coherent_load);
        assert!(saw_aligned_coherent_store);
    }

    /// An SSBO whose element pointer is used by an atomic op must be left untouched.
    #[test]
    fn skips_ssbo_with_atomic_user() {
        let mut words: Vec<u32> = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        let mut add = |op: u32, ops: &[u32]| words.extend(inst(op, ops));
        add(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        let mut ext_ops = vec![10];
        ext_ops.extend(encode_str("GLSL.std.450"));
        add(OP_EXT_INST_IMPORT, &ext_ops);
        add(OP_MEMORY_MODEL, &[ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_VULKAN]);
        add(OP_TYPE_INT, &[1, 32, 0]);
        add(OP_TYPE_POINTER, &[4, SC_STORAGE_BUFFER, 3]);
        add(OP_TYPE_POINTER, &[5, SC_STORAGE_BUFFER, 1]);
        add(OP_CONSTANT, &[1, 20, 0]);
        add(OP_CONSTANT, &[1, 21, 1]);
        add(OP_CONSTANT, &[1, 22, 31]);
        add(OP_CONSTANT, &[1, 23, FLAT_VIEWS]);
        add(OP_CONSTANT, &[1, 24, HEAP_MAX]);
        add(OP_FUNCTION, &[90, 91, 0, 92]);
        add(OP_LABEL, &[30]);
        add(OP_LOAD, &[1, 31, 93]);
        add(OP_LOAD, &[1, 32, 94]);
        add(OP_LOAD, &[1, 33, 95]);
        add(OP_SHIFT_LEFT_LOGICAL, &[1, 40, 33, 21]);
        add(OP_SHIFT_RIGHT_LOGICAL, &[1, 41, 32, 22]);
        add(OP_BITWISE_OR, &[1, 42, 40, 41]);
        add(OP_EXT_INST, &[1, 43, 10, GLSL_UMIN, 42, 23]);
        add(OP_IADD, &[1, 44, 31, 43]);
        add(OP_EXT_INST, &[1, 45, 10, GLSL_UMIN, 44, 24]);
        add(OP_ACCESS_CHAIN, &[4, 46, 96, 45]);
        add(OP_ACCESS_CHAIN, &[5, 47, 46, 20, 32]);
        add(234, &[1, 50, 47, 20, 20, 21]); // OpAtomicIAdd
        add(253, &[]);
        add(OP_FUNCTION_END, &[]);

        let before = words.clone();
        let mut cow = Cow::Owned(words);
        let st = apply(&mut cow);
        assert_eq!(st, Stats::default());
        assert_eq!(&*cow, &before);
    }

    /// Validates a complete SPIR-V 1.6 / Vulkan 1.3 compute shader before and after `flatbda::apply`
    /// + `coherent::device_scope` through `spirv-val --target-env vulkan1.3`.
    #[test]
    fn flatbda_compute_module_passes_spirv_val() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 120, 0];
        let mut add = |op: u32, ops: &[u32]| m.extend(inst(op, ops));

        add(OP_CAPABILITY, &[1]); // Shader
        add(OP_CAPABILITY, &[5301]); // ShaderNonUniform
        add(OP_CAPABILITY, &[5302]); // RuntimeDescriptorArray
        add(OP_CAPABILITY, &[5305]); // StorageBufferArrayNonUniformIndexing
        add(OP_CAPABILITY, &[5345]); // VulkanMemoryModel
        add(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        let mut ext_ops = vec![10];
        ext_ops.extend(encode_str("GLSL.std.450"));
        add(OP_EXT_INST_IMPORT, &ext_ops);
        add(OP_MEMORY_MODEL, &[ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_VULKAN]);

        let mut ep = vec![5, 1]; // GLCompute, %main
        ep.extend(encode_str("main"));
        ep.push(14); // %heap
        ep.push(15); // %pc
        add(15, &ep); // OpEntryPoint
        add(16, &[1, 17, 1, 1, 1]); // OpExecutionMode LocalSize 1 1 1

        // Decorations
        add(OP_DECORATE, &[5, 6, 4]); // ArrayStride 4 on runtimearr uint
        add(OP_DECORATE, &[6, 2]); // Block on SSBO struct
        add(72, &[6, 0, 35, 0]); // MemberDecorate SSBO 0 Offset 0
        add(OP_DECORATE, &[14, 34, 0]); // DescriptorSet 0
        add(OP_DECORATE, &[14, 33, 4]); // Binding 4
        add(OP_DECORATE, &[11, 2]); // Block on PC struct
        add(72, &[11, 0, 35, 0]); // MemberDecorate PC 0 Offset 0
        add(72, &[11, 1, 35, 4]); // MemberDecorate PC 1 Offset 4
        add(72, &[11, 2, 35, 8]); // MemberDecorate PC 2 Offset 8
        for id in [45, 46, 47, 48] {
            add(OP_DECORATE, &[id, DEC_NON_UNIFORM]);
        }

        // Types & constants
        add(19, &[2]); // %2 = void
        add(33, &[3, 2]); // %3 = fn () -> void
        add(OP_TYPE_INT, &[4, 32, 0]); // %4 = uint
        add(29, &[5, 4]); // %5 = runtimearr uint
        add(30, &[6, 5]); // %6 = struct { runtimearr uint }
        add(29, &[7, 6]); // %7 = runtimearr SSBO
        add(OP_TYPE_POINTER, &[8, SC_STORAGE_BUFFER, 7]); // ptr SB runtimearr SSBO
        add(OP_TYPE_POINTER, &[9, SC_STORAGE_BUFFER, 6]); // ptr SB SSBO
        add(OP_TYPE_POINTER, &[16, SC_STORAGE_BUFFER, 4]); // ptr SB uint
        add(30, &[11, 4, 4, 4]); // %11 = struct { uint, uint, uint } (PushConstant)
        add(OP_TYPE_POINTER, &[12, 9, 11]); // ptr PushConstant struct
        add(OP_TYPE_POINTER, &[13, 9, 4]); // ptr PushConstant uint
        add(OP_CONSTANT, &[4, 20, 0]);
        add(OP_CONSTANT, &[4, 21, 1]);
        add(OP_CONSTANT, &[4, 22, 2]);
        add(OP_CONSTANT, &[4, 26, 31]);
        add(OP_CONSTANT, &[4, 23, FLAT_VIEWS]);
        add(OP_CONSTANT, &[4, 24, HEAP_MAX]);
        add(OP_CONSTANT, &[4, 25, 5]); // QueueFamily scope
        add(59, &[8, 14, SC_STORAGE_BUFFER]); // %14 = heap
        add(59, &[12, 15, 9]); // %15 = pc

        // Function body
        add(OP_FUNCTION, &[2, 1, 0, 3]);
        add(OP_LABEL, &[30]);
        add(OP_ACCESS_CHAIN, &[13, 60, 15, 20]);
        add(OP_LOAD, &[4, 31, 60]); // mem_base
        add(OP_ACCESS_CHAIN, &[13, 61, 15, 21]);
        add(OP_LOAD, &[4, 32, 61]); // lo
        add(OP_ACCESS_CHAIN, &[13, 62, 15, 22]);
        add(OP_LOAD, &[4, 33, 62]); // hi
        add(OP_SHIFT_LEFT_LOGICAL, &[4, 40, 33, 21]);
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 41, 32, 26]);
        add(OP_BITWISE_OR, &[4, 42, 40, 41]);
        add(OP_EXT_INST, &[4, 43, 10, GLSL_UMIN, 42, 23]);
        add(OP_IADD, &[4, 44, 31, 43]);
        add(OP_EXT_INST, &[4, 45, 10, GLSL_UMIN, 44, 24]);
        add(OP_ACCESS_CHAIN, &[9, 46, 14, 45]);
        add(OP_ACCESS_CHAIN, &[16, 47, 46, 20, 32]);
        add(OP_LOAD, &[4, 50, 47, 0x30, 25]);
        add(OP_ACCESS_CHAIN, &[16, 48, 46, 20, 32]);
        add(OP_STORE, &[48, 50, 0x28, 25]);
        add(253, &[]);
        add(OP_FUNCTION_END, &[]);

        let validate = |words: &[u32]| {
            let strict = std::env::var("VKB_STRICT").is_ok_and(|v| v == "1");
            let mut child = match Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => return,
                Err(e) => panic!("failed to spawn spirv-val: {e}"),
            };
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
        };

        validate(&m);
        let mut cow = Cow::Borrowed(&m[..]);
        let st = apply(&mut cow);
        assert_eq!(st, Stats { ssbos_rewritten: 1, loads_rewritten: 1, stores_rewritten: 1 });
        assert_eq!(crate::spv_pass::coherent::device_scope(&mut cow), 1);
        validate(&cow);
    }

    /// Validates direct-VA `HiBaseOnly` (`byte_off == 0`) and `FullBase` (multi-load run with
    /// constant byte and dword offsets) lowering through `spirv-val --target-env vulkan1.3`,
    /// asserting zero `OpShiftLeftLogical(..., 31)` slice-reconstruction shifts are emitted.
    #[test]
    fn direct_va_hi_base_and_full_base_pass_spirv_val_228() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 160, 0];
        let mut add = |op: u32, ops: &[u32]| m.extend(inst(op, ops));

        add(OP_CAPABILITY, &[1]); // Shader
        add(OP_CAPABILITY, &[5301]); // ShaderNonUniform
        add(OP_CAPABILITY, &[5302]); // RuntimeDescriptorArray
        add(OP_CAPABILITY, &[5305]); // StorageBufferArrayNonUniformIndexing
        add(OP_CAPABILITY, &[5345]); // VulkanMemoryModel
        add(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        let mut ext_ops = vec![10];
        ext_ops.extend(encode_str("GLSL.std.450"));
        add(OP_EXT_INST_IMPORT, &ext_ops);
        add(OP_MEMORY_MODEL, &[ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_VULKAN]);

        let mut ep = vec![5, 1];
        ep.extend(encode_str("main"));
        ep.push(14);
        ep.push(15);
        add(15, &ep);
        add(16, &[1, 17, 1, 1, 1]);

        add(OP_DECORATE, &[5, 6, 4]);
        add(OP_DECORATE, &[6, 2]);
        add(72, &[6, 0, 35, 0]);
        add(OP_DECORATE, &[14, 34, 0]);
        add(OP_DECORATE, &[14, 33, 4]);
        add(OP_DECORATE, &[11, 2]);
        add(72, &[11, 0, 35, 0]);
        add(72, &[11, 1, 35, 4]);
        add(72, &[11, 2, 35, 8]);

        add(19, &[2]); // void
        add(33, &[3, 2]); // fn () -> void
        add(OP_TYPE_INT, &[4, 32, 0]); // uint
        add(29, &[5, 4]); // runtimearr uint
        add(30, &[6, 5]); // SSBO struct
        add(29, &[7, 6]); // runtimearr SSBO
        add(OP_TYPE_POINTER, &[8, SC_STORAGE_BUFFER, 7]);
        add(OP_TYPE_POINTER, &[9, SC_STORAGE_BUFFER, 6]);
        add(OP_TYPE_POINTER, &[16, SC_STORAGE_BUFFER, 4]);
        add(30, &[11, 4, 4, 4]);
        add(OP_TYPE_POINTER, &[12, 9, 11]);
        add(OP_TYPE_POINTER, &[13, 9, 4]);
        add(OP_CONSTANT, &[4, 20, 0]);
        add(OP_CONSTANT, &[4, 21, 1]);
        add(OP_CONSTANT, &[4, 22, 2]);
        add(OP_CONSTANT, &[4, 26, 31]);
        add(OP_CONSTANT, &[4, 23, FLAT_VIEWS]);
        add(OP_CONSTANT, &[4, 24, HEAP_MAX]);
        add(OP_CONSTANT, &[4, 25, 0xff]); // hi8 mask
        add(OP_CONSTANT, &[4, 27, LO_SLICE_MASK]); // 0x7fff_ffff
        add(OP_CONSTANT, &[4, 28, 16]); // +16 byte offset
        add(59, &[8, 14, SC_STORAGE_BUFFER]);
        add(59, &[12, 15, 9]);

        add(OP_FUNCTION, &[2, 1, 0, 3]);
        add(OP_LABEL, &[30]);
        add(OP_ACCESS_CHAIN, &[13, 60, 15, 20]);
        add(OP_LOAD, &[4, 31, 60]); // mem_base
        add(OP_ACCESS_CHAIN, &[13, 61, 15, 21]);
        add(OP_LOAD, &[4, 32, 61]); // lo
        add(OP_ACCESS_CHAIN, &[13, 62, 15, 22]);
        add(OP_LOAD, &[4, 33, 62]); // hi
        add(OP_BITWISE_AND, &[4, 34, 33, 25]); // hi8 = hi & 0xff
        add(OP_SHIFT_LEFT_LOGICAL, &[4, 40, 34, 21]); // hi8 << 1
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 41, 32, 26]); // lo >> 31
        add(OP_BITWISE_OR, &[4, 42, 40, 41]); // slice
        add(OP_EXT_INST, &[4, 43, 10, GLSL_UMIN, 42, 23]);
        add(OP_IADD, &[4, 44, 31, 43]);
        add(OP_EXT_INST, &[4, 45, 10, GLSL_UMIN, 44, 24]);

        // SSBO #1 (HiBaseOnly): single load at dw = (lo & 0x7fffffff) >> 2.
        add(OP_ACCESS_CHAIN, &[9, 46, 14, 45]);
        add(OP_BITWISE_AND, &[4, 70, 32, 27]); // lo & 0x7fffffff
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 71, 70, 22]); // dw0 = (lo & 0x7fffffff) >> 2
        add(OP_ACCESS_CHAIN, &[16, 47, 46, 20, 71]);
        add(OP_LOAD, &[4, 50, 47]);

        // SSBO #2 (FullBase): multi-load run at +0, +16, +20 bytes.
        add(OP_ACCESS_CHAIN, &[9, 80, 14, 45]);
        add(OP_ACCESS_CHAIN, &[16, 81, 80, 20, 71]); // +0
        add(OP_LOAD, &[4, 82, 81]);
        add(OP_IADD, &[4, 83, 70, 28]); // (lo & 0x7fffffff) + 16
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 84, 83, 22]); // >> 2
        add(OP_ACCESS_CHAIN, &[16, 85, 80, 20, 84]); // +16
        add(OP_LOAD, &[4, 86, 85]);
        add(OP_IADD, &[4, 87, 84, 21]); // +1 dword (+20 bytes)
        add(OP_ACCESS_CHAIN, &[16, 88, 80, 20, 87]);
        add(OP_STORE, &[88, 50]);
        add(253, &[]);
        add(OP_FUNCTION_END, &[]);

        let validate = |words: &[u32]| {
            let strict = std::env::var("VKB_STRICT").is_ok_and(|v| v == "1");
            let mut child = match Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => return,
                Err(e) => panic!("failed to spawn spirv-val: {e}"),
            };
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
        };

        validate(&m);
        let mut cow_4g = Cow::Borrowed(&m[..]);
        let st_4g = apply_with_aligned_4g(&mut cow_4g, true);
        assert_eq!(st_4g, Stats { ssbos_rewritten: 2, loads_rewritten: 3, stores_rewritten: 1 });
        validate(&cow_4g);

        let mut cow_unaligned = Cow::Borrowed(&m[..]);
        let st_unaligned = apply_with_aligned_4g(&mut cow_unaligned, false);
        assert_eq!(st_unaligned, Stats { ssbos_rewritten: 2, loads_rewritten: 3, stores_rewritten: 1 });
        validate(&cow_unaligned);

        // Count 64-bit OpIAdd instructions and verify pack64 + zero u64(slice) << 31 on both modes.
        let count_u64_iadd = |words: &[u32]| -> (bool, usize) {
            let mut saw_pack = false;
            let mut u64_iadds = 0usize;
            let mut u64_consts = HashMap::new();
            let mut ulong_ty = None;
            let mut i = 5;
            while i < words.len() {
                let op = words[i] & 0xffff;
                let len = (words[i] >> 16) as usize;
                let ws = &words[i..i + len];
                if op == OP_TYPE_INT && len == 4 && ws[2] == 64 {
                    ulong_ty = Some(ws[1]);
                }
                if op == OP_CONSTANT && len == 5 && Some(ws[1]) == ulong_ty {
                    u64_consts.insert(ws[2], u64::from(ws[3]) | (u64::from(ws[4]) << 32));
                }
                if op == OP_COMPOSITE_CONSTRUCT {
                    saw_pack = true;
                }
                if op == OP_IADD && len == 5 && Some(ws[1]) == ulong_ty {
                    u64_iadds += 1;
                }
                if op == OP_SHIFT_LEFT_LOGICAL && len == 5 && u64_consts.get(&ws[4]) == Some(&31) {
                    panic!("direct-VA path must not emit u64(slice) << 31");
                }
                i += len;
            }
            (saw_pack, u64_iadds)
        };
        let (saw_pack_4g, u64_iadds_4g) = count_u64_iadd(&cow_4g);
        let (saw_pack_un, u64_iadds_un) = count_u64_iadd(&cow_unaligned);
        assert!(saw_pack_4g && saw_pack_un, "expected pack64 OpCompositeConstruct on both direct-VA modes");
        // 4G-aligned mode eliminates the 2 base 64-bit OpIAdds (HiBaseOnly elem + FullBase base),
        // keeping only the 2 non-zero constant element offsets (+16 and +20 bytes).
        assert_eq!(u64_iadds_4g, 2);
        assert_eq!(u64_iadds_un, 4);
    }

    /// Verifies that provably 4-byte-aligned `lo` skips `OpBitwiseAnd(..., !3)`, that disjoint
    /// `OpBitwiseOr(aligned_base, 52)` peels `+52` into `FullBase` (passing `spirv-val` in both
    /// 4 GiB-aligned and unaligned modes), and that non-disjoint `OpBitwiseOr(unknown, 52)` is
    /// not peeled and retains `OpBitwiseAnd(..., !3)`.
    #[test]
    fn bitor_offset_peeling_and_aligned_lo_elide_mask_and_pass_spirv_val_228() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 140, 0];
        let mut add = |op: u32, ops: &[u32]| m.extend(inst(op, ops));

        add(OP_CAPABILITY, &[1]); // Shader
        add(OP_CAPABILITY, &[5301]);
        add(OP_CAPABILITY, &[5302]);
        add(OP_CAPABILITY, &[5305]);
        add(OP_CAPABILITY, &[5345]);
        add(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        let mut ext_ops = vec![10];
        ext_ops.extend(encode_str("GLSL.std.450"));
        add(OP_EXT_INST_IMPORT, &ext_ops);
        add(OP_MEMORY_MODEL, &[ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_VULKAN]);

        let mut ep = vec![5, 1];
        ep.extend(encode_str("main"));
        ep.push(14);
        ep.push(15);
        add(15, &ep);
        add(16, &[1, 17, 1, 1, 1]);

        add(OP_DECORATE, &[5, 6, 4]);
        add(OP_DECORATE, &[6, 2]);
        add(72, &[6, 0, 35, 0]);
        add(OP_DECORATE, &[14, 34, 0]);
        add(OP_DECORATE, &[14, 33, 4]);
        add(OP_DECORATE, &[11, 2]);
        add(72, &[11, 0, 35, 0]);
        add(72, &[11, 1, 35, 4]);
        add(72, &[11, 2, 35, 8]);

        add(19, &[2]); // void
        add(33, &[3, 2]); // fn () -> void
        add(OP_TYPE_INT, &[4, 32, 0]); // uint
        add(29, &[5, 4]);
        add(30, &[6, 5]);
        add(29, &[7, 6]);
        add(OP_TYPE_POINTER, &[8, SC_STORAGE_BUFFER, 7]);
        add(OP_TYPE_POINTER, &[9, SC_STORAGE_BUFFER, 6]);
        add(OP_TYPE_POINTER, &[16, SC_STORAGE_BUFFER, 4]);
        add(30, &[11, 4, 4, 4]);
        add(OP_TYPE_POINTER, &[12, 9, 11]);
        add(OP_TYPE_POINTER, &[13, 9, 4]);
        add(OP_CONSTANT, &[4, 20, 0]);
        add(OP_CONSTANT, &[4, 21, 1]);
        add(OP_CONSTANT, &[4, 22, 2]);
        add(OP_CONSTANT, &[4, 26, 31]);
        add(OP_CONSTANT, &[4, 23, FLAT_VIEWS]);
        add(OP_CONSTANT, &[4, 24, HEAP_MAX]);
        add(OP_CONSTANT, &[4, 25, 0xff]);
        add(OP_CONSTANT, &[4, 27, LO_SLICE_MASK]);
        add(OP_CONSTANT, &[4, 28, 0xffff_ff00]); // 256-byte alignment mask
        add(OP_CONSTANT, &[4, 29, 52]); // +52 byte offset (0x34, disjoint from 0xffff_ff00)
        add(59, &[8, 14, SC_STORAGE_BUFFER]);
        add(59, &[12, 15, 9]);

        add(OP_FUNCTION, &[2, 1, 0, 3]);
        add(OP_LABEL, &[30]);
        add(OP_ACCESS_CHAIN, &[13, 60, 15, 20]);
        add(OP_LOAD, &[4, 31, 60]); // mem_base
        add(OP_ACCESS_CHAIN, &[13, 61, 15, 21]);
        add(OP_LOAD, &[4, 32, 61]); // raw_lo (unknown bits)
        add(OP_ACCESS_CHAIN, &[13, 62, 15, 22]);
        add(OP_LOAD, &[4, 33, 62]); // hi
        add(OP_BITWISE_AND, &[4, 34, 33, 25]); // hi8 = hi & 0xff
        add(OP_SHIFT_LEFT_LOGICAL, &[4, 40, 34, 21]); // hi8 << 1

        // SSBO #1 (peelable): lo1 = (raw_lo & 0xffffff00) | 52
        add(OP_BITWISE_AND, &[4, 35, 32, 28]); // base_lo = raw_lo & 0xffffff00
        add(OP_BITWISE_OR, &[4, 36, 35, 29]); // lo1 = base_lo | 52
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 41, 36, 26]);
        add(OP_BITWISE_OR, &[4, 42, 40, 41]);
        add(OP_EXT_INST, &[4, 43, 10, GLSL_UMIN, 42, 23]);
        add(OP_IADD, &[4, 44, 31, 43]);
        add(OP_EXT_INST, &[4, 45, 10, GLSL_UMIN, 44, 24]);
        add(OP_ACCESS_CHAIN, &[9, 46, 14, 45]);
        add(OP_BITWISE_AND, &[4, 70, 36, 27]);
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 71, 70, 22]);
        add(OP_ACCESS_CHAIN, &[16, 47, 46, 20, 71]);
        add(OP_LOAD, &[4, 50, 47]);

        // SSBO #2 (non-peelable, unaligned): lo2 = raw_lo | 52
        add(OP_BITWISE_OR, &[4, 80, 32, 29]); // lo2 = raw_lo | 52
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 81, 80, 26]);
        add(OP_BITWISE_OR, &[4, 82, 40, 81]);
        add(OP_EXT_INST, &[4, 83, 10, GLSL_UMIN, 82, 23]);
        add(OP_IADD, &[4, 84, 31, 83]);
        add(OP_EXT_INST, &[4, 85, 10, GLSL_UMIN, 84, 24]);
        add(OP_ACCESS_CHAIN, &[9, 86, 14, 85]);
        add(OP_BITWISE_AND, &[4, 87, 80, 27]);
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 88, 87, 22]);
        add(OP_ACCESS_CHAIN, &[16, 89, 86, 20, 88]);
        add(OP_STORE, &[89, 50]);
        add(253, &[]);
        add(OP_FUNCTION_END, &[]);

        let validate = |words: &[u32]| {
            let strict = std::env::var("VKB_STRICT").is_ok_and(|v| v == "1");
            let mut child = match Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => return,
                Err(e) => panic!("failed to spawn spirv-val: {e}"),
            };
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
        };

        validate(&m);
        for aligned in [true, false] {
            let mut cow = Cow::Borrowed(&m[..]);
            let st = apply_with_aligned_4g(&mut cow, aligned);
            assert_eq!(st, Stats { ssbos_rewritten: 2, loads_rewritten: 1, stores_rewritten: 1 });
            validate(&cow);

            // Verify: exactly ONE `& !3` mask emitted (for unaligned SSBO #2, NOT for aligned SSBO #1),
            // and `+52_u64` OpIAdd emitted (for peeled SSBO #1).
            let mut u32_c = HashMap::new();
            let mut u64_c = HashMap::new();
            let mut u32_ty = None;
            let mut u64_ty = None;
            let mut not3_masks = 0usize;
            let mut peeled_52_adds = 0usize;
            let mut i = 5;
            while i < cow.len() {
                let op = cow[i] & 0xffff;
                let len = (cow[i] >> 16) as usize;
                let ws = &cow[i..i + len];
                if op == OP_TYPE_INT && len == 4 && ws[3] == 0 {
                    if ws[2] == 32 { u32_ty = Some(ws[1]); }
                    if ws[2] == 64 { u64_ty = Some(ws[1]); }
                }
                if op == OP_CONSTANT && len == 4 && Some(ws[1]) == u32_ty {
                    u32_c.insert(ws[2], ws[3]);
                }
                if op == OP_CONSTANT && len == 5 && Some(ws[1]) == u64_ty {
                    u64_c.insert(ws[2], u64::from(ws[3]) | (u64::from(ws[4]) << 32));
                }
                if op == OP_BITWISE_AND && len == 5 && (u32_c.get(&ws[3]) == Some(&!3u32) || u32_c.get(&ws[4]) == Some(&!3u32)) {
                    not3_masks += 1;
                }
                if op == OP_IADD && len == 5 && Some(ws[1]) == u64_ty && (u64_c.get(&ws[3]) == Some(&52) || u64_c.get(&ws[4]) == Some(&52)) {
                    peeled_52_adds += 1;
                }
                i += len;
            }
            assert_eq!(not3_masks, 1, "aligned={aligned}: expected exactly 1 & !3 mask (unaligned SSBO #2 only)");
            assert_eq!(peeled_52_adds, 1, "aligned={aligned}: expected peeled +52_u64 OpIAdd for SSBO #1");
        }
    }

    /// Regression test (#228): verifies that a `memory_flat` SSBO mixing constant offsets (`+60`)
    /// with a 4-byte-aligned bounded dynamic byte offset (`(v & 15) * 12 <= 180`, matching
    /// `bvh_triangle` vertex loads) upgrades to `DirectMode::FullBase` with zero `SliceFallback`
    /// (`slice << 31`), while an unbounded dynamic byte offset stays safely on `SliceFallback`,
    /// and both pass `spirv-val --target-env vulkan1.3` in 4 GiB-aligned and unaligned modes.
    #[test]
    fn bounded_dynamic_offset_uses_full_base_and_unbounded_stays_slice_fallback_228() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 120, 0];
        let mut add = |op: u32, ops: &[u32]| push_inst(&mut m, op, ops);

        add(OP_CAPABILITY, &[1]); // Shader
        add(OP_CAPABILITY, &[5301]);
        add(OP_CAPABILITY, &[5302]); // RuntimeDescriptorArray
        add(OP_CAPABILITY, &[5305]); // StorageBufferArrayNonUniformIndexing
        add(OP_CAPABILITY, &[5345]); // VulkanMemoryModel
        add(OP_CAPABILITY, &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES]);
        let mut ext_ops = vec![10];
        ext_ops.extend(encode_str("GLSL.std.450"));
        add(OP_EXT_INST_IMPORT, &ext_ops);
        add(OP_MEMORY_MODEL, &[ADDR_PHYSICAL_STORAGE_BUFFER64, MEM_VULKAN]);

        let mut ep = vec![5, 1];
        ep.extend(encode_str("main"));
        ep.push(14);
        ep.push(15);
        add(15, &ep);
        add(16, &[1, 17, 1, 1, 1]);

        add(OP_DECORATE, &[5, 6, 4]);
        add(OP_DECORATE, &[6, 2]);
        add(72, &[6, 0, 35, 0]);
        add(OP_DECORATE, &[14, 34, 0]);
        add(OP_DECORATE, &[14, 33, 4]);
        add(OP_DECORATE, &[11, 2]);
        add(72, &[11, 0, 35, 0]);
        add(72, &[11, 1, 35, 4]);
        add(72, &[11, 2, 35, 8]);

        add(19, &[2]); // void
        add(33, &[3, 2]); // fn () -> void
        add(OP_TYPE_INT, &[4, 32, 0]); // uint
        add(29, &[5, 4]);
        add(30, &[6, 5]);
        add(29, &[7, 6]);
        add(OP_TYPE_POINTER, &[8, SC_STORAGE_BUFFER, 7]);
        add(OP_TYPE_POINTER, &[9, SC_STORAGE_BUFFER, 6]);
        add(OP_TYPE_POINTER, &[16, SC_STORAGE_BUFFER, 4]);
        add(30, &[11, 4, 4, 4]);
        add(OP_TYPE_POINTER, &[12, 9, 11]);
        add(OP_TYPE_POINTER, &[13, 9, 4]);
        add(OP_CONSTANT, &[4, 20, 0]);
        add(OP_CONSTANT, &[4, 21, 1]);
        add(OP_CONSTANT, &[4, 22, 2]);
        add(OP_CONSTANT, &[4, 26, 31]);
        add(OP_CONSTANT, &[4, 23, FLAT_VIEWS]);
        add(OP_CONSTANT, &[4, 24, HEAP_MAX]);
        add(OP_CONSTANT, &[4, 25, 0xff]);
        add(OP_CONSTANT, &[4, 27, LO_SLICE_MASK]);
        add(OP_CONSTANT, &[4, 28, 15]);
        add(OP_CONSTANT, &[4, 29, 12]);
        add(OP_CONSTANT, &[4, 90, 60]);
        add(59, &[8, 14, SC_STORAGE_BUFFER]);
        add(59, &[12, 15, 9]);

        add(OP_FUNCTION, &[2, 1, 0, 3]);
        add(OP_LABEL, &[30]);
        add(OP_ACCESS_CHAIN, &[13, 60, 15, 20]);
        add(OP_LOAD, &[4, 31, 60]); // mem_base
        add(OP_ACCESS_CHAIN, &[13, 61, 15, 21]);
        add(OP_LOAD, &[4, 32, 61]); // lo
        add(OP_ACCESS_CHAIN, &[13, 62, 15, 22]);
        add(OP_LOAD, &[4, 33, 62]); // hi
        add(OP_BITWISE_AND, &[4, 34, 33, 25]); // hi8 = hi & 0xff
        add(OP_SHIFT_LEFT_LOGICAL, &[4, 40, 34, 21]); // hi8 << 1
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 41, 32, 26]); // lo >> 31
        add(OP_BITWISE_OR, &[4, 42, 40, 41]); // slice
        add(OP_EXT_INST, &[4, 43, 10, GLSL_UMIN, 42, 23]);
        add(OP_IADD, &[4, 44, 31, 43]);
        add(OP_EXT_INST, &[4, 45, 10, GLSL_UMIN, 44, 24]);

        // SSBO #1 (bounded dynamic offset `(lo & 15) * 12` + const `+60` -> FullBase).
        add(OP_ACCESS_CHAIN, &[9, 46, 14, 45]);
        add(OP_BITWISE_AND, &[4, 70, 32, 27]); // lo & 0x7fffffff
        add(OP_IADD, &[4, 71, 70, 90]); // +60
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 72, 71, 22]); // >> 2
        add(OP_ACCESS_CHAIN, &[16, 47, 46, 20, 72]);
        add(OP_LOAD, &[4, 50, 47]);
        add(OP_BITWISE_AND, &[4, 73, 32, 28]); // vertex = lo & 15 (<= 15)
        add(OP_IMUL, &[4, 74, 73, 29]); // byte = vertex * 12 (<= 180, aligned 4)
        add(OP_IADD, &[4, 75, 70, 74]); // (lo & 0x7fffffff) + byte
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 76, 75, 22]); // dw0
        add(OP_IADD, &[4, 77, 76, 21]); // dw0 + 1 (+4 bytes)
        add(OP_ACCESS_CHAIN, &[16, 48, 46, 20, 77]);
        add(OP_LOAD, &[4, 51, 48]);

        // SSBO #2 (unbounded dynamic offset `lo * 12` -> must remain SliceFallback).
        add(OP_ACCESS_CHAIN, &[9, 80, 14, 45]);
        add(OP_IMUL, &[4, 81, 32, 29]); // unbounded lo * 12
        add(OP_IADD, &[4, 82, 70, 81]);
        add(OP_SHIFT_RIGHT_LOGICAL, &[4, 83, 82, 22]);
        add(OP_ACCESS_CHAIN, &[16, 84, 80, 20, 83]);
        add(OP_IADD, &[4, 85, 50, 51]);
        add(OP_STORE, &[84, 85]);
        add(253, &[]);
        add(OP_FUNCTION_END, &[]);

        let validate = |words: &[u32]| {
            let strict = std::env::var("VKB_STRICT").is_ok_and(|v| v == "1");
            let mut child = match Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => return,
                Err(e) => panic!("failed to spawn spirv-val: {e}"),
            };
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success(), "spirv-val failed:\n{}", String::from_utf8_lossy(&out.stderr));
        };

        validate(&m);
        for aligned in [true, false] {
            let mut cow = Cow::Borrowed(&m[..]);
            let st = apply_with_aligned_4g(&mut cow, aligned);
            assert_eq!(st, Stats { ssbos_rewritten: 2, loads_rewritten: 2, stores_rewritten: 1 });
            validate(&cow);

            // Exactly ONE `<< 31_u64` (SliceFallback for SSBO #2) and one `+60_u64` (FullBase for SSBO #1).
            let mut u64_c = HashMap::new();
            let mut u64_ty = None;
            let mut slice_shl31 = 0usize;
            let mut full_base_60 = 0usize;
            let mut i = 5;
            while i < cow.len() {
                let op = cow[i] & 0xffff;
                let len = (cow[i] >> 16) as usize;
                let ws = &cow[i..i + len];
                if op == OP_TYPE_INT && len == 4 && ws[2] == 64 && ws[3] == 0 {
                    u64_ty = Some(ws[1]);
                }
                if op == OP_CONSTANT && len == 5 && Some(ws[1]) == u64_ty {
                    u64_c.insert(ws[2], u64::from(ws[3]) | (u64::from(ws[4]) << 32));
                }
                if op == OP_SHIFT_LEFT_LOGICAL && len == 5 && Some(ws[1]) == u64_ty && u64_c.get(&ws[4]) == Some(&31) {
                    slice_shl31 += 1;
                }
                if op == OP_IADD && len == 5 && Some(ws[1]) == u64_ty && (u64_c.get(&ws[3]) == Some(&60) || u64_c.get(&ws[4]) == Some(&60)) {
                    full_base_60 += 1;
                }
                i += len;
            }
            assert_eq!(slice_shl31, 1, "aligned={aligned}: expected exactly 1 SliceFallback (SSBO #2 only)");
            assert_eq!(full_base_60, 1, "aligned={aligned}: expected FullBase +60_u64 OpIAdd for SSBO #1");
        }
    }
}

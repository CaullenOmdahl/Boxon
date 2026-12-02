//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};

pub(crate) mod batch;
pub(crate) mod merge;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    uint has_count;
    uint count_offset;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
// Vertices or indices per instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Coalesce each 64-thread workgroup into a single atomic budget update.
groupshared uint costs[64];
groupshared uint fits[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf.Load(count_offset));
    }
    bool active = id.x < eff_count;
    uint src_at = args_offset + id.x * stride;
    // Gathered records (`has_count & 4`): each thread fetches its record
    // offset from the upload table bound to `count_buf`.
    [branch]
    if (active && (has_count & 4u) != 0) {
        src_at = count_buf.Load(count_offset + id.x * 4u);
        // A slot no draw has taken: the table of a run is filled while
        // the list is recorded, after this pass was (`gather_runs`).
        if (src_at == 0xffffffffu) {
            active = false;
        }
    }
    uint dst_at = id.x * stride;
    uint cost = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    if (active && kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint count = min(src_args.Load(src_at), 1u << 24);
        uint instances = min(src_args.Load(src_at + 4), (1u << 26) / max(count, 1u));
        cost = count * instances;
        if (count >= MOST_DRAW) {
            count = 0;
            instances = 0;
            cost = 0;
        }
        draw_counts = uint2(count, instances);
    } else if (active && kind == 2) {
        uint3 g = min(src_args.Load3(src_at), uint3(65535u, 65535u, 65535u));
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: linearize consecutive 3D groups into [x*y*z, 1, 1]
        // within the 65,535 host 1D group limit without dropping Y/Z tiles.
        uint3 g = src_args.Load3(src_at);
        if (g.x > 65535u || g.x == 0u || g.y == 0u || g.z == 0u) {
            g = uint3(0u, 0u, 0u);
        } else {
            uint y = min(g.y, 65535u);
            uint z = min(g.z, 65535u);
            uint xy = (g.x > 65535u / y) ? 65535u : (g.x * y);
            uint total = (xy > 65535u / z) ? 65535u : (xy * z);
            g = uint3(total, 1u, 1u);
        }
        cost = g.x * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint group_or = 0u;
        for (uint q = 0u; q < n; q++) {
            group_or |= costs[q];
        }
        if (group_or == 0u) {
            for (uint k = 0u; k < n; k++) {
                fits[k] = 1u;
            }
        } else {
            uint before;
            budget.InterlockedOr(0, 0, before);
            bool settled = false;
            [allow_uav_condition]
            for (uint tries = 0; tries < 256 && before < BUDGET; tries++) {
                uint next = before;
                for (uint j = 0; j < n; j++) {
                    uint c = costs[j];
                    if (c > 0 && next < BUDGET) {
                        next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                    }
                }
                if (next == before) { settled = true; break; }
                uint prev;
                budget.InterlockedCompareExchange(0, before, next, prev);
                if (prev == before) { settled = true; break; }
                before = prev;
            }
            uint at = before;
            for (uint k = 0; k < n; k++) {
                uint c = costs[k];
                uint fit = 1;
                if (c > 0) {
                    fit = (settled && at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                    at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                }
                fits[k] = fit;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!active) return;
    bool over = fits[gi] == 0;
    if (kind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args.Store2(dst_at, draw_counts);
        for (uint off = 8; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        dst_args.Store3(dst_at, groups);
        for (uint off = 12; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn rest() -> u32 {
    u32::from(boxon_core::env::var_result("BOXON_INDIRECT_REST").map_or(true, |v| v != "0"))
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, &format!("#define REST {}\n{SOURCE}", rest()))
}

fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("argument clamp: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// Records, in `list`, the non-destructive clamp of up to `records` records of
/// `kind` (PC argument numbering) `stride` bytes apart from `src` (and bounded
/// by the 32-bit count in `count` when given) into a device-local scratch
/// buffer, leaving that scratch buffer in `INDIRECT_ARGUMENT` at offset `0`.
/// Replaces the list's compute root signature and pipeline (callers bind
/// theirs after). `None` if the clamp or alignment is not available.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    clamp_into(list, c, &dst, budget, src, count, spec).then_some(dst)
}

/// [`record_clamp_as`] into `list`'s scratch buffer `dst`, from the state
/// the list left it in; afterwards the list knows it is readable as
/// indirect arguments.
fn clamp_into(
    list: &HostList,
    c: &Clamp,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> bool {
    list.flush_barriers();
    let before = list.indirect_state(dst);
    let taken = if crate::list::uav_elide() {
        list.take_uav_dirty_for_global(true, false)
    } else {
        crate::host::UAV_DIRTY_ALL
    };
    let recorded = record_clamp_as(
        c,
        &list.list,
        list.list7.as_ref(),
        (dst, before),
        budget,
        src,
        count,
        spec,
        taken,
    );
    if recorded {
        list.indirect_readable(dst);
    } else if crate::list::uav_elide() {
        list.restore_uav_dirty(taken);
    }
    recorded
}

#[cfg(test)]
fn record_clamp(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
) -> bool {
    record_clamp_as(
        c,
        l,
        None,
        (dst, D3D12_RESOURCE_STATE_COMMON),
        budget,
        src,
        count,
        spec,
        crate::host::UAV_DIRTY_ALL,
    )
}

fn record_clamp_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    taken: u8,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [kind, stride, records, args_offset, has_count, count_offset];
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion while `dst`
    // transitions `before -> UNORDERED_ACCESS -> INDIRECT_ARGUMENT`.
    unsafe {
        emit_pre_clamp_barriers(l, list7, dst, before, taken);
        if records > 0 {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
        l.ResourceBarrier(&[transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        )]);
    }
    true
}

/// How clamps of indirect draws are recorded: 0 each before its draw; 1 in
/// a list of their own before the list that draws, so that a run of draws
/// is not interleaved with our dispatches (the default); 2 as 1, with a
/// barrier for shader writes before each draw as the clamps had.
/// To find faults: 3 as 1 for mesh dispatches only, 4 as 1 for draws only,
/// 5 as 1 with a new list for the clamps always, 6 the lists cut as for 1
/// with each clamp before its draw all the same.
/// 7 as 1 with the clamps run one after another (a barrier between them):
/// the default. Without it whole mesh objects flickered (leaves, chairs,
/// clothes: seen by the user, 2026-11-25), as records past the list's budget
/// were not the same ones from frame to frame.
/// `BOXON_HOIST_CLAMPS=<n>` sets it; diagnostics builds read it again
/// every half second from the file `BOXON_HOIST_FILE` names, if any.
pub(crate) fn hoist_mode() -> u8 {
    use std::sync::atomic::{AtomicU8, Ordering};
    static MODE: AtomicU8 = AtomicU8::new(u8::MAX);
    let mode = MODE.load(Ordering::Relaxed);
    if mode == u8::MAX {
        let set = boxon_core::env::var_result("BOXON_HOIST_CLAMPS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
        MODE.store(set, Ordering::Relaxed);
        if cfg!(feature = "diagnostics")
            && let Some(file) = boxon_core::env::var_os("BOXON_HOIST_FILE")
        {
            let _ = std::thread::Builder::new().name("boxon-hoist".into()).spawn(move || {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    let read = std::fs::read_to_string(&file).ok().and_then(|t| t.trim().parse::<u8>().ok());
                    let cuts = CUTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
                    if cuts != [0, 0] {
                        tracing::info!(cuts = cuts[0], queries = cuts[1], "lists cut for hoisted clamps");
                    }
                    if let Some(n) = read.filter(|&n| n < 8 && n != MODE.load(Ordering::Relaxed)) {
                        MODE.store(n, Ordering::Relaxed);
                        tracing::info!(mode = n, "clamps of indirect draws: mode changed");
                    }
                }
            });
        }
        return set;
    }
    mode
}

/// Cuts made for hoisted clamps, and those not made for queries that run.
pub(crate) static CUTS: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Whether clamps of indirect draws go to a list before the one that draws.
pub(crate) fn hoisting() -> bool {
    hoist_mode() != 0
}

/// As [`bound`], recorded in `clamps`, a list that runs before the one that
/// executes: the buffer and the offset of the clamped records, readable as
/// indirect arguments once `clamps` ended ([`HostList::clamp_end`]).
pub(crate) fn bound_before(
    clamps: &HostList,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
) -> Option<(ID3D12Resource, u64)> {
    let bytes = validate_layout((kind, stride, records), src_offset, count.map(|(_, off)| off))?;
    if records == 0 {
        return None;
    }
    let (c, budget) = (clamp()?, clamps.budget()?);
    // SAFETY: live buffers.
    let (src_base, count_base) =
        unsafe { (src.GetGPUVirtualAddress(), count.map(|(b, _)| b.GetGPUVirtualAddress())) };
    // Addresses the shader's offsets (32 bits) reach, as in `record_clamp`.
    let fits = |offset: u64, len: u64| offset.checked_add(len).is_some_and(|end| end <= u64::from(u32::MAX));
    let (src_gpu, args_offset) = if fits(src_offset, bytes) {
        (src_base, src_offset as u32)
    } else {
        (src_base.checked_add(src_offset)?, 0)
    };
    let (count_gpu, has_count, count_offset) = match (count, count_base) {
        (Some((_, off)), Some(base)) if fits(off, 4) => (base, 1u32, off as u32),
        (Some((_, off)), Some(base)) => (base.checked_add(off)?, 1, 0),
        _ => (src_gpu, 0, 0),
    };
    if !src_gpu.is_multiple_of(4) || !count_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return None;
    }
    let (dst, at, dst_gpu, unbound, serialize) = clamps.clamp_room_and_state(bytes)?;
    let constants = [kind, stride, records, args_offset, has_count, count_offset];
    let l = &clamps.list;
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, destination (writable: `clamp_room_and_state`) and budget buffers.
    // The clamps write apart and charge the budget atomically.
    // Only clamps record compute state in `clamps`, and they all bind the
    // same signature, pipeline and budget.
    unsafe {
        if unbound {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRootUnorderedAccessView(4, budget);
        }
        // Mode 7: serialize multiple clamps so budget saturation stays deterministic,
        // without wasting a barrier on single-clamp lists or after the final clamp.
        if hoist_mode() == 7 && serialize {
            cs_uav_barrier(l, clamps.list7.as_ref());
        }
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, count_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_gpu);
        l.Dispatch(records.div_ceil(64), 1, 1);
    }
    Some((dst, at))
}

#[cfg(test)]
fn done_on(list: &ID3D12GraphicsCommandList, scratch: &ID3D12Resource) {
    // SAFETY: an open list and a live scratch buffer in INDIRECT_ARGUMENT.
    unsafe {
        list.ResourceBarrier(&[transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        )])
    };
}

/// The batched clamp's pipeline ([`batch`]).
fn batch_clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| {
            let made = host()
                .ok_or_else(windows::core::Error::empty)
                .and_then(|h| {
                    make_from(
                        &h.device,
                        &format!("#define REST {}\n{}", rest(), batch::SOURCE),
                    )
                });
            match made {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "no batched argument clamp: records are clamped one at a time"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Opens a batch in `list` ([`batch`]): a pass that clamps the records of
/// the executions recorded after it, of `source` (a host copy's number and
/// buffer) and of the `recent` ones after it. The table to add them to,
/// and the scratch buffer its places are in. Replaces the list's compute
/// root signature and pipeline (callers bind theirs after). `None` if the
/// clamp is not available.
pub(crate) fn open_batch(
    list: &HostList,
    source: (u64, &ID3D12Resource),
    recent: &[(u64, ID3D12Resource)],
    recycle: Option<batch::Table>,
) -> Option<(batch::Table, ID3D12Resource)> {
    let c = batch_clamp()?;
    let budget = list.budget()?;
    let (jobs, at) = list.scratch(batch::TABLE)?;
    let (dst, base, before) = list.batch_place()?;
    let gpu = |b: &ID3D12Resource| {
        // SAFETY: a live buffer.
        Some(unsafe { b.GetGPUVirtualAddress() }).filter(|at| at.is_multiple_of(4))
    };
    // A source there is none of is the first again, which no job names.
    let mut ids = [0u64; batch::SOURCES];
    let mut sources = [gpu(source.1)?; batch::SOURCES];
    ids[0] = source.0;
    let others = recent
        .iter()
        .filter(|r| r.0 != source.0)
        .take(batch::SOURCES - 1);
    for (i, (id, buffer)) in others.enumerate() {
        if let Some(at) = gpu(buffer) {
            // Bound, and read only if a job names it: kept alive like the
            // copies draws read (`Shadow::refresh`).
            list.keep(buffer);
            (ids[i + 1], sources[i + 1]) = (*id, at);
        }
    }
    let taken = if crate::list::uav_elide() {
        list.take_uav_dirty_for_global(true, false)
    } else {
        crate::host::UAV_DIRTY_ALL
    };
    batch::record(
        c,
        &list.list,
        list.list7.as_ref(),
        (&dst, before),
        budget,
        sources,
        jobs,
        taken,
    );
    // SAFETY: the list's own upload memory of that many bytes, 256-byte
    // aligned, until it is reset.
    let table = match recycle {
        Some(mut t) => {
            // SAFETY: same as `Table::new`.
            unsafe { t.reset(at, base, ids) };
            t
        }
        // SAFETY: same as above.
        None => unsafe { batch::Table::new(at, base, ids) },
    };
    Some((table, dst))
}

/// The batched clamp's root signature and pipeline on `device`, for the
/// replayer.
#[cfg(feature = "diagnostics")]
#[allow(dead_code)]
pub(crate) fn batch_for(
    device: &ID3D12Device,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    make_from(
        device,
        &format!("#define REST {}\n{}", rest(), batch::SOURCE),
    )
    .map(|c| (c.root, c.pso))
}

/// The most records of one argument buffer gathered for a list (`gather`):
/// a multiple of the clamp's 64 threads per group.
pub(crate) const GATHER_MOST: u32 = 4096;
/// The widest record gathered: its slot stride in the scratch buffer.
pub(crate) const GATHER_STRIDE: u32 = 32;
/// Source argument buffers a single `GatherSet` can bind (`t0..t7`).
pub(crate) const GATHER_SOURCES: usize = 8;

const GATHER_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), SRV(t5), SRV(t6), SRV(t7), SRV(t8), UAV(u0), UAV(u1)"
cbuffer Gather : register(b0) {
    uint records;
};
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
ByteAddressBuffer src4 : register(t4);
ByteAddressBuffer src5 : register(t5);
ByteAddressBuffer src6 : register(t6);
ByteAddressBuffer src7 : register(t7);
// Each 8-byte entry:
//   word0: src_idx (bits 0..2), kind (3..6), stride_words (7..10), dst_words (11..31)
//   word1: src_offset in bytes
ByteAddressBuffer table : register(t8);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint MOST_DRAW = 1u << 23;
static const uint GROUPS = 1u << 20;
groupshared uint costs[64];
groupshared uint fits[64];
uint load1(uint s, uint at) {
    [branch] switch (s) {
        case 0u: return src0.Load(at);
        case 1u: return src1.Load(at);
        case 2u: return src2.Load(at);
        case 3u: return src3.Load(at);
        case 4u: return src4.Load(at);
        case 5u: return src5.Load(at);
        case 6u: return src6.Load(at);
        default: return src7.Load(at);
    }
}
uint3 load3(uint s, uint at) {
    [branch] switch (s) {
        case 0u: return src0.Load3(at);
        case 1u: return src1.Load3(at);
        case 2u: return src2.Load3(at);
        case 3u: return src3.Load3(at);
        case 4u: return src4.Load3(at);
        case 5u: return src5.Load3(at);
        case 6u: return src6.Load3(at);
        default: return src7.Load3(at);
    }
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    bool active = id.x < records;
    uint2 entry = uint2(0xffffffffu, 0u);
    if (active) {
        entry = table.Load2(id.x * 8u);
        if (entry.x == 0xffffffffu) {
            active = false;
        }
    }
    uint src_idx = entry.x & 7u;
    uint kind = (entry.x >> 3) & 15u;
    uint words = min((entry.x >> 7) & 15u, 8u);
    uint dst_at = (entry.x >> 11) * 4u;
    uint src_at = entry.y;
    uint cost = 0u;
    uint2 draw_counts = uint2(0u, 0u);
    uint3 groups = uint3(0u, 0u, 0u);
    if (active && kind <= 1u) {
        uint count = min(load1(src_idx, src_at), 1u << 24);
        uint instances = min(load1(src_idx, src_at + 4u), (1u << 26) / max(count, 1u));
        cost = count * instances;
        if (count >= MOST_DRAW) {
            count = 0u;
            instances = 0u;
            cost = 0u;
        }
        draw_counts = uint2(count, instances);
    } else if (active && kind == 2u) {
        uint3 g = min(load3(src_idx, src_at), uint3(65535u, 65535u, 65535u));
        if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
            g = uint3(0u, 0u, 0u);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        uint3 g = load3(src_idx, src_at);
        if (g.x > 65535u || g.x == 0u || g.y == 0u || g.z == 0u) {
            g = uint3(0u, 0u, 0u);
        } else {
            uint y = min(g.y, 65535u);
            uint z = min(g.z, 65535u);
            uint xy = (g.x > 65535u / y) ? 65535u : (g.x * y);
            uint total = (xy > 65535u / z) ? 65535u : (xy * z);
            g = uint3(total, 1u, 1u);
        }
        cost = g.x * 128u;
        groups = g;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    uint first = id.x - gi;
    uint n = records > first ? min(64u, records - first) : 0u;
    if (gi == 0u && n > 0u) {
        uint group_or = 0u;
        for (uint q = 0u; q < n; q++) {
            group_or |= costs[q];
        }
        if (group_or == 0u) {
            for (uint k = 0u; k < n; k++) {
                fits[k] = 1u;
            }
        } else {
            uint before;
            budget.InterlockedOr(0, 0, before);
            bool settled = false;
            [allow_uav_condition]
            for (uint tries = 0u; tries < 256u && before < BUDGET; tries++) {
                uint next = before;
                for (uint j = 0u; j < n; j++) {
                    uint c = costs[j];
                    if (c > 0u && next < BUDGET) {
                        next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                    }
                }
                if (next == before) { settled = true; break; }
                uint prev;
                budget.InterlockedCompareExchange(0, before, next, prev);
                if (prev == before) { settled = true; break; }
                before = prev;
            }
            uint at = before;
            for (uint k = 0u; k < n; k++) {
                uint c = costs[k];
                uint fit = 1u;
                if (c > 0u) {
                    fit = (settled && at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                    at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                }
                fits[k] = fit;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!active) return;
    bool over = fits[gi] == 0u;
    if (kind <= 1u) {
        if (over) {
            draw_counts = uint2(0u, 0u);
        }
        dst_args.Store2(dst_at, draw_counts);
        for (uint w = 2u; w < words; w++) {
            dst_args.Store(dst_at + w * 4u, load1(src_idx, src_at + w * 4u));
        }
    } else {
        if (over) {
            groups = uint3(0u, 0u, 0u);
        }
        dst_args.Store3(dst_at, groups);
        for (uint w = 3u; w < words; w++) {
            dst_args.Store(dst_at + w * 4u, load1(src_idx, src_at + w * 4u));
        }
    }
}
"#;

fn gather_clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| {
            let made = host()
                .ok_or_else(windows::core::Error::empty)
                .and_then(|h| {
                    make_from(
                        &h.device,
                        &format!("#define REST {}\n{GATHER_SOURCE}", rest()),
                    )
                });
            match made {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no multi-source gather clamp");
                    None
                }
            }
        })
        .as_ref()
}

/// Scattered records across up to [`GATHER_SOURCES`] argument buffers and mixed
/// indirect kinds (`DRAW`, `INDEXED`, `DISPATCH`, `MESH`) clamped in a single
/// compute dispatch.
pub(crate) struct GatherSet {
    pub(crate) sources: Vec<(u64, ID3D12Resource, u64)>,
    pub(crate) scratch: ID3D12Resource,
    scratch_gpu: u64,
    table_gpu: u64,
    table: usize,
    most: u32,
    cap: u32,
    next_dst: u32,
    fixed_sources: bool,
    slots: crate::fx::Map<u64, u32>,
}

#[inline]
fn slot_key(src_idx: u8, kind: u32, stride: u32, offset: u32) -> u64 {
    (u64::from(offset) << 16)
        | u64::from(src_idx)
        | (u64::from(kind & 15) << 3)
        | (u64::from((stride / 4) & 15) << 7)
}

// SAFETY: D3D12 objects are free-threaded; `table` is list upload memory
// written under the list's gather mutex before submission.
unsafe impl Send for GatherSet {}

impl GatherSet {
    pub(crate) fn new(
        src: ID3D12Resource,
        src_id: u64,
        src_gpu: u64,
        scratch: ID3D12Resource,
        (table_gpu, table): (u64, *mut u8),
    ) -> Self {
        // SAFETY: live D3D12 buffer resource.
        let scratch_gpu = unsafe { scratch.GetGPUVirtualAddress() };
        Self {
            sources: vec![(src_id, src, src_gpu)],
            scratch,
            scratch_gpu,
            table_gpu,
            table: table as usize,
            most: GATHER_MOST,
            cap: GATHER_MOST * GATHER_STRIDE,
            next_dst: 0,
            fixed_sources: false,
            slots: Default::default(),
        }
    }

    /// A set of one run inside a list ([`gather_runs`]): `most` slots,
    /// its 8-byte table initialized to "no record" (`0xff`) until later calls
    /// take slots.
    pub(crate) fn new_run(
        sources: Vec<(u64, ID3D12Resource, u64)>,
        scratch: ID3D12Resource,
        (table_gpu, table): (u64, *mut u8),
        most: u32,
    ) -> Self {
        let most = most.clamp(RUN_MIN, RUN_MOST);
        // SAFETY: the table holds `most` 8-byte entries of upload memory.
        unsafe { std::ptr::write_bytes(table, 0xff, most as usize * 8) };
        // SAFETY: live D3D12 buffer resource.
        let scratch_gpu = unsafe { scratch.GetGPUVirtualAddress() };
        Self {
            sources,
            scratch,
            scratch_gpu,
            table_gpu,
            table: table as usize,
            most,
            cap: most * GATHER_STRIDE,
            next_dst: 0,
            fixed_sources: true,
            slots: Default::default(),
        }
    }

    pub(crate) fn most(&self) -> u32 {
        self.most
    }

    pub(crate) fn records(&self) -> u32 {
        self.slots.len() as u32
    }

    pub(crate) fn clear_sources(&mut self) {
        self.sources.clear();
        self.slots.clear();
        self.next_dst = 0;
    }

    pub(crate) fn reset(
        &mut self,
        src: ID3D12Resource,
        src_id: u64,
        src_gpu: u64,
        (table_gpu, table): (u64, *mut u8),
    ) {
        self.sources.clear();
        self.sources.push((src_id, src, src_gpu));
        self.table_gpu = table_gpu;
        self.table = table as usize;
        self.next_dst = 0;
        self.fixed_sources = false;
        self.slots.clear();
    }

    pub(crate) fn reset_run(&mut self, (table_gpu, table): (u64, *mut u8), most: u32) {
        let most = most.clamp(RUN_MIN, RUN_MOST);
        // SAFETY: the table holds `most` 8-byte entries of upload memory.
        unsafe { std::ptr::write_bytes(table, 0xff, most as usize * 8) };
        self.table_gpu = table_gpu;
        self.table = table as usize;
        self.most = most;
        self.cap = most * GATHER_STRIDE;
        self.next_dst = 0;
        self.fixed_sources = true;
        self.slots.clear();
    }

    pub(crate) fn slot(
        &mut self,
        src: &ID3D12Resource,
        src_id: u64,
        offset: u32,
        (kind, stride): (u32, u32),
    ) -> Option<u32> {
        use windows::core::Interface;
        let src_idx = match self
            .sources
            .iter()
            .position(|(id, res, _)| *id == src_id && res.as_raw() == src.as_raw())
        {
            Some(i) => i as u8,
            None if !self.fixed_sources && self.sources.len() < GATHER_SOURCES => {
                let i = self.sources.len() as u8;
                // SAFETY: live D3D12 buffer resource.
                let gpu = unsafe { src.GetGPUVirtualAddress() };
                self.sources.push((src_id, src.clone(), gpu));
                i
            }
            None => return None,
        };
        let key = slot_key(src_idx, kind, stride, offset);
        let slot = self.slots.len() as u32;
        match self.slots.entry(key) {
            std::collections::hash_map::Entry::Occupied(o) => Some(*o.get()),
            std::collections::hash_map::Entry::Vacant(v) => {
                let end_dst = self.next_dst.checked_add(stride)?;
                if slot >= self.most || end_dst > self.cap {
                    return None;
                }
                let dst_at = self.next_dst;
                let word0 = u32::from(src_idx)
                    | ((kind & 15) << 3)
                    | (((stride / 4) & 15) << 7)
                    | ((dst_at / 4) << 11);
                let packed = u64::from(word0) | (u64::from(offset) << 32);
                // SAFETY: `self.table` is 256-byte aligned upload memory holding `self.most` u64 entries.
                unsafe { (self.table as *mut u64).add(slot as usize).write_volatile(packed) };
                self.next_dst = end_dst;
                v.insert(dst_at);
                Some(dst_at)
            }
        }
    }
}

/// Initial and maximum slots of a run's set ([`gather_runs`]): 1..=8 groups of 64 threads.
pub(crate) const RUN_MIN: u32 = 64;
pub(crate) const RUN_MOST: u32 = 512;
pub(crate) static GATHER_RUN_STATS: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Whether records are also gathered by runs inside a list after `gather_close`
/// (`BOXON_INDIRECT_GATHER_RUNS=0` disables it).
pub(crate) fn gather_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| boxon_core::env::var_os("BOXON_INDIRECT_GATHER_RUNS").is_none_or(|v| v != "0"))
}

fn source_gpus(set: &GatherSet) -> Option<[u64; GATHER_SOURCES]> {
    let first = set.sources.first()?;
    let gpu0 = first.2;
    if !gpu0.is_multiple_of(4) {
        return None;
    }
    let mut gpus = [gpu0; GATHER_SOURCES];
    for (i, &(_, _, gpu)) in set.sources.iter().enumerate().take(GATHER_SOURCES).skip(1) {
        if !gpu.is_multiple_of(4) {
            return None;
        }
        gpus[i] = gpu;
    }
    Some(gpus)
}

/// Records in `l`, where it stands, the clamp pass for a run's set `set`.
pub(crate) fn record_run(
    l: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    set: &GatherSet,
    before: D3D12_RESOURCE_STATES,
    budget: u64,
    taken: u8,
) -> bool {
    let (Some(c), Some(srcs)) = (gather_clamp(), source_gpus(set)) else {
        return false;
    };
    let dst_gpu = set.scratch_gpu;
    if !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) || !set.table_gpu.is_multiple_of(4) {
        return false;
    }
    let after = transition(
        &set.scratch,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our multi-source root signature and pipeline; live
    // source, table, scratch destination and budget buffers.
    unsafe {
        emit_pre_clamp_barriers(l, list7, &set.scratch, before, taken);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRoot32BitConstant(0, set.most, 0);
        for (i, &gpu) in srcs.iter().enumerate() {
            l.SetComputeRootShaderResourceView((1 + i) as u32, gpu);
        }
        l.SetComputeRootShaderResourceView(9, set.table_gpu);
        l.SetComputeRootUnorderedAccessView(10, dst_gpu);
        l.SetComputeRootUnorderedAccessView(11, budget);
        l.Dispatch(set.most.div_ceil(64), 1, 1);
        l.ResourceBarrier(&[after]);
    }
    true
}

pub(crate) fn gatherable(src_gpu: u64, offset: u64, (kind, stride): (u32, u32)) -> Option<u32> {
    let min = min_stride(kind)?;
    if stride < min
        || stride > GATHER_STRIDE
        || !stride.is_multiple_of(4)
        || !offset.is_multiple_of(4)
        || !src_gpu.is_multiple_of(4)
    {
        return None;
    }
    u32::try_from(offset)
        .ok()
        .filter(|o| o.checked_add(stride).is_some())
}

/// Whether single-record indirect dispatches between two title waits are
/// clamped in one pass (`BOXON_DISPATCH_RUNS=1`; `BOXON_INDIRECT_BATCH=2`):
/// the title runs its tile-class
/// dispatches side by side, and a clamp of their own put two full waits
/// between every two of them.
///
/// `1`: a run ends at every title wait (barrier, pipeline sync, memory
/// wait), draw, copy and plain dispatch: only indirect dispatches recorded
/// one after another share a pass. `2`: as mode `2`
/// (`BOXON_INDIRECT_BATCH=2`), plain dispatches do not end it either.
pub(crate) fn dispatch_runs() -> bool {
    dispatch_runs_mode() > 0
}

pub(crate) fn dispatch_runs_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match boxon_core::env::var_result("BOXON_DISPATCH_RUNS").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => 2,
    })
}

/// Dispatch runs opened, and records that joined one ([`dispatch_runs`]).
pub(crate) static DISPATCH_RUNS: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Gathers a single scattered indirect record (draw, mesh, or dispatch) for
/// `list`'s prelude or current run to clamp in one batched multi-source pass.
/// The third return value is `true` if a clamp pass was recorded inline now
/// (requiring compute root/pipeline cache invalidation).
pub(crate) fn gather(
    list: &HostList,
    (src, src_id, src_gpu): (&ID3D12Resource, u64, u64),
    offset: u64,
    spec: (u32, u32),
) -> Option<(ID3D12Resource, u64, bool)> {
    gather_clamp()?;
    let offset = gatherable(src_gpu, offset, spec)?;
    list.gather_slot(src, src_id, src_gpu, offset, spec)
}

#[cfg(test)]
fn record_gather_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    src: &ID3D12Resource,
    table_gpu: u64,
    (kind, stride, records): (u32, u32, u32),
    emit_uav: bool,
) -> bool {
    // SAFETY: live D3D12 buffer resources.
    let (src_gpu, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if gatherable(src_gpu, 0, (kind, stride)).is_none()
        || records == 0
        || records > GATHER_MOST
        || !dst_gpu.is_multiple_of(4)
        || !budget.is_multiple_of(4)
        || !table_gpu.is_multiple_of(4)
    {
        return false;
    }
    let constants = [kind, stride, records, 0u32, 4u32, 0u32];
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our root signature and pipeline; live source,
    // table, scratch destination and budget buffers.
    unsafe {
        if emit_uav {
            l.ResourceBarrier(&[
                uav_barrier(),
                transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
        } else if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            l.ResourceBarrier(&[transition(
                dst,
                before,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, table_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_gpu);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.Dispatch(records.div_ceil(64), 1, 1);
        l.ResourceBarrier(&[after]);
    }
    true
}

#[allow(dead_code)]
pub(crate) fn record_gathers(
    l: &ID3D12GraphicsCommandList,
    sets: &[GatherSet],
    budget: &ID3D12Resource,
) -> bool {
    use windows::core::Interface;
    let l2 = l.cast::<ID3D12GraphicsCommandList2>().ok();
    record_gathers_with(l, l2.as_ref(), sets, budget, None)
}

/// Records batched gather clamps into `list` (the host list's prelude), zeroing
/// `budget` (and optional `card_budget`) first.
pub(crate) fn record_gathers_with(
    l: &ID3D12GraphicsCommandList,
    l2: Option<&ID3D12GraphicsCommandList2>,
    sets: &[GatherSet],
    budget: &ID3D12Resource,
    card_budget: Option<&ID3D12Resource>,
) -> bool {
    let (Some(c), Some(l2)) = (gather_clamp(), l2) else {
        return false;
    };
    let mut active_count = 0usize;
    for s in sets {
        if s.records() > 0 {
            active_count += 1;
        }
    }
    if active_count == 0 && card_budget.is_none() {
        return true;
    }
    // SAFETY: a live buffer.
    let at = unsafe { budget.GetGPUVirtualAddress() };
    if !at.is_multiple_of(4) {
        return false;
    }
    let mut start_buf = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() }; 2];
    let mut start_len = 0usize;
    let mut zero_buf =
        [const { std::mem::MaybeUninit::<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER>::uninit() }; 6];
    let mut zero_len = 0usize;
    if let Some(cb) = card_budget {
        // SAFETY: a live card budget buffer.
        let cb_at = unsafe { cb.GetGPUVirtualAddress() };
        start_buf[start_len].write(transition(
            cb,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        start_len += 1;
        for offset in [0u64, 4, 8] {
            zero_buf[zero_len].write(D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: cb_at + offset,
                Value: 0,
            });
            zero_len += 1;
        }
    }
    if active_count > 0 {
        start_buf[start_len].write(transition(
            budget,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        start_len += 1;
        for offset in [0u64, 4, 8] {
            zero_buf[zero_len].write(D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                Dest: at + offset,
                Value: 0,
            });
            zero_len += 1;
        }
    }
    // SAFETY: `start_buf[..start_len]` and `zero_buf[..zero_len]` were initialized above.
    let start_barriers = unsafe { std::slice::from_raw_parts(start_buf.as_ptr().cast(), start_len) };
    // SAFETY: initialized above.
    let zeros = unsafe { std::slice::from_raw_parts(zero_buf.as_ptr().cast(), zero_len) };
    let mut pre_buf = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() };
        crate::host::GATHER_SETS + 2];
    let mut pre_len = 0usize;
    if let Some(cb) = card_budget {
        pre_buf[pre_len].write(transition(
            cb,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        ));
        pre_len += 1;
    }
    if active_count == 0 {
        // SAFETY: `start_barriers`, `zeros`, and `pre_buf[..pre_len]` are initialized.
        unsafe {
            l.ResourceBarrier(start_barriers);
            l2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            l.ResourceBarrier(std::slice::from_raw_parts(pre_buf.as_ptr().cast(), pre_len));
        }
        return true;
    }
    pre_buf[pre_len].write(transition(
        budget,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ));
    pre_len += 1;
    for set in sets.iter().filter(|s| s.records() > 0) {
        pre_buf[pre_len].write(transition(
            &set.scratch,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
        pre_len += 1;
    }
    // SAFETY: `pre_buf[..pre_len]` was initialized above.
    let pre_barriers = unsafe { std::slice::from_raw_parts(pre_buf.as_ptr().cast(), pre_len) };
    // SAFETY: an open prelude list; `budget` and each `set.scratch` belong to this list.
    unsafe {
        l.ResourceBarrier(start_barriers);
        l2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
        l.ResourceBarrier(pre_barriers);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootUnorderedAccessView(11, at);
    }
    let mut all = true;
    let mut post_buf = [const { std::mem::MaybeUninit::<D3D12_RESOURCE_BARRIER>::uninit() };
        crate::host::GATHER_SETS + 1];
    let mut post_len = 0usize;
    for set in sets.iter().filter(|s| s.records() > 0) {
        let records = set.records();
        let Some(srcs) = source_gpus(set) else {
            all = false;
            continue;
        };
        if records == 0 || records > GATHER_MOST || !set.table_gpu.is_multiple_of(4) {
            all = false;
            continue;
        }
        let dst_gpu = set.scratch_gpu;
        if !dst_gpu.is_multiple_of(4) {
            all = false;
            continue;
        }
        // SAFETY: compute root signature, PSO, and slot 11 bound above; independent scratch buffers.
        unsafe {
            l.SetComputeRoot32BitConstant(0, records, 0);
            for (i, &gpu) in srcs.iter().enumerate() {
                l.SetComputeRootShaderResourceView((1 + i) as u32, gpu);
            }
            l.SetComputeRootShaderResourceView(9, set.table_gpu);
            l.SetComputeRootUnorderedAccessView(10, dst_gpu);
            l.Dispatch(records.div_ceil(64), 1, 1);
        }
        post_buf[post_len].write(transition(
            &set.scratch,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ));
        post_len += 1;
    }
    post_buf[post_len].write(transition(
        budget,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    ));
    post_len += 1;
    // SAFETY: `post_buf[..post_len]` was initialized above.
    let post_barriers = unsafe { std::slice::from_raw_parts(post_buf.as_ptr().cast(), post_len) };
    // SAFETY: as above.
    unsafe {
        l.ResourceBarrier(post_barriers);
    }
    all
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

fn cs_uav_barrier(
    list: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
) {
    if let Some(l7) = list7 {
        let global = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pGlobalBarriers: &global,
            },
        };
        // SAFETY: `l7` is open and `group` points to a live stack `D3D12_GLOBAL_BARRIER`.
        unsafe { l7.Barrier(&[group]) };
    } else {
        // SAFETY: an open list; the barrier names no resource.
        unsafe { list.ResourceBarrier(&[uav_barrier()]) };
    }
}

/// Emits pre-clamp barriers for `dst` (`before -> UNORDERED_ACCESS`):
/// - When `taken == UAV_DIRTY_BUF` (pure compute buffer UAV writes), uses a
///   compute-scoped Enhanced Barrier (`cs_uav_barrier`) so graphics stages are
///   not stalled.
/// - Whenever `UAV_DIRTY_TEX` or `UAV_DIRTY_GFX_BUF` was cleared, preserves the
///   legacy `UAV(NULL)` barrier.
pub(super) unsafe fn emit_pre_clamp_barriers(
    l: &ID3D12GraphicsCommandList,
    list7: Option<&ID3D12GraphicsCommandList7>,
    dst: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    taken: u8,
) {
    unsafe {
        if taken == 0 {
            if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                l.ResourceBarrier(&[transition(
                    dst,
                    before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
        } else if taken == crate::host::UAV_DIRTY_BUF {
            cs_uav_barrier(l, list7);
            if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                l.ResourceBarrier(&[transition(
                    dst,
                    before,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
        } else if before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            l.ResourceBarrier(&[
                uav_barrier(),
                transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            ]);
        } else {
            l.ResourceBarrier(&[uav_barrier()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const WORKER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer hits : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint prev;
    hits.InterlockedAdd(0, 1, prev);
}
"#;

    struct WarpHarness {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        clamp: Clamp,
        worker: Clamp,
    }

    impl WarpHarness {
        fn new() -> Option<Self> {
            // SAFETY: plain DXGI WARP query and D3D12 test harness setup.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                    return None;
                }
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                let clamp = make_for(&device).expect("clamp shader must compile on WARP");
                let worker = compile_cs(&device, WORKER_CS).expect("worker shader must compile");
                Some(Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    clamp,
                    worker,
                })
            }
        }

        /// CPU-mapped L0 write-back buffer matching `Shadow`'s heap type.
        fn shared_buffer(&self, size: u64) -> (ID3D12Resource, *mut u8, u64) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain buffer creation and persistent CPU mapping.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                let gpu = buffer.GetGPUVirtualAddress();
                (buffer, data.cast(), gpu)
            }
        }

        /// Device-local `DEFAULT`-heap UAV scratch buffer.
        fn default_uav(&self, size: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(64 << 10),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain device-local buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        }

        fn signature(&self, kind: u32, stride: u32) -> ID3D12CommandSignature {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: valid single-argument command signature description.
            unsafe {
                self.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        }

        fn submit_and_wait(&mut self) {
            self.submitted += 1;
            // SAFETY: closing, executing, waiting on fence, and resetting our list.
            unsafe {
                self.list.Close().unwrap();
                let cmd: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }
    }

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: source and entry names outlive `D3DCompile`.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("worker"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(Clamp { root, pso })
        }
    }

    /// The clamp compiles with the system's compiler and the host takes it.
    #[test]
    fn argument_clamp_builds() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        assert!(super::clamp().is_some());
    }

    #[test]
    fn rejects_unaligned_or_undersized_layouts() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 64, Some(128)), Some(80));
        assert_eq!(validate_layout((2, 12, 0), 0, Some(0)), Some(0));
        assert_eq!(validate_layout((10, 16, 2), 8, None), Some(32));
        // Undersized strides for each kind.
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((10, 8, 1), 0, None), None);
        // Unknown kind.
        assert_eq!(validate_layout((3, 16, 1), 0, None), None);
        // Unaligned stride, source offset, or count offset.
        assert_eq!(validate_layout((0, 18, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(6)), None);
        // Total byte size exceeding 32-bit ByteAddressBuffer indexing.
        assert_eq!(validate_layout((1, 20, u32::MAX), 0, None), None);
    }

    /// WARP D3D12 execution test proving:
    /// (a) `countBuffer` with a small count (`3`) and `4,093` garbage tail slots
    ///     (`max = 4096`) does NOT blow `BUDGET` or zero valid dispatches in
    ///     this or subsequent `ExecuteIndirect` calls in the same list,
    /// (b) `src_args` (and `count_buf`) are NOT mutated in-place, and
    /// (c) full `stride` bytes (`stride = 24` > `12`) are copied for active
    ///     records into `dst_args` at offset `0`.
    #[test]
    fn warp_count_buffer_ignores_garbage_tail_and_preserves_source() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 24; // 6 dwords: 3 dispatch group counts + 3 extra payload dwords
        const MAX: u32 = 4096;
        const ARGS_OFFSET: usize = 64; // non-zero offset with sentinel prefix
        const COUNT_OFFSET_1: usize = 128;
        const COUNT_OFFSET_2: usize = 192;

        let src_bytes = ARGS_OFFSET + (STRIDE as usize) * (MAX as usize) + 64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(src_bytes as u64);
        let (count_buf, count_ptr, _) = warp.shared_buffer(512);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer((STRIDE * 8) as u64);
        let dst_buf = warp.default_uav(u64::from(STRIDE) * u64::from(MAX));
        let sig = warp.signature(KIND_DISPATCH, STRIDE);

        // Fill the entire source buffer with non-zero sentinel bytes, then
        // populate 3 valid records at `ARGS_OFFSET` and 4,093 huge garbage
        // records in `3..MAX` that would exhaust `BUDGET` ~2,000x over if read.
        let mut initial_src = vec![0xA5u8; src_bytes];
        let write_record = |buf: &mut [u8], idx: usize, words: [u32; 6]| {
            let base = ARGS_OFFSET + idx * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                buf[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        };
        write_record(
            &mut initial_src,
            0,
            [3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666],
        );
        write_record(
            &mut initial_src,
            1,
            [5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC],
        );
        // Record 2 exceeds 65,535 in X -> clamped to (65535, 1, 1).
        write_record(
            &mut initial_src,
            2,
            [100_000, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567],
        );
        for slot in 3..MAX as usize {
            // Each garbage slot would clamp to 65535 * 16 * 1 = 1,048,560 groups
            // (`cost = 67,107,840 ~= BUDGET / 2`), exhausting `BUDGET` immediately!
            write_record(
                &mut initial_src,
                slot,
                [0xFFFF_FFFF, 16, 1, 0xDEAD_BEEF, 0xBAD0_C0DE, slot as u32],
            );
        }

        // Second indirect call's source records (at offset 0 of a second buffer,
        // or later in `count_buf`): put 2 active records + garbage tail in a
        // second range to run back-to-back in the SAME command list.
        let mut initial_count = vec![0x5Au8; 512];
        initial_count[COUNT_OFFSET_1..COUNT_OFFSET_1 + 4].copy_from_slice(&3u32.to_le_bytes());
        initial_count[COUNT_OFFSET_2..COUNT_OFFSET_2 + 4].copy_from_slice(&2u32.to_le_bytes());

        // SAFETY: buffers are mapped with exact capacities above.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, src_bytes);
            std::ptr::copy_nonoverlapping(initial_count.as_ptr(), count_ptr, 512);
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, (STRIDE * 8) as usize);
        }

        // Record Call #1 (`eff_count = 3` out of `MAX = 4096`), copy the first
        // 5 records of `dst_buf` out for inspection, then record Call #2
        // (`eff_count = 2` out of `MAX = 4096`) reusing `dst_buf` in the same list!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_1 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_1 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        // Snapshot `dst_buf` after Call #1 (from `COMMON`, copy 5 * STRIDE bytes,
        // then return `dst_buf` to `COMMON` before Call #2).
        // SAFETY: open command list; `dst_buf` returned to `COMMON` by `done_on`.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, u64::from(STRIDE * 5));
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }

        // Call #2 in the SAME command list (`eff_count = 2` -> records 0 and 1:
        // 6 + 5 = 11 groups). Would run empty if Call #1's tail blew `BUDGET`!
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_2 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_2 as u64,
            );
        }
        done_on(&warp.list, &dst_buf);

        warp.submit_and_wait();

        // SAFETY: GPU execution finished; read mapped host results.
        let (hits, spent, after_src, after_count, clamped_words) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), src_bytes).to_vec();
            let after_count = std::slice::from_raw_parts(count_ptr.cast_const(), 512).to_vec();
            let words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                (STRIDE as usize / 4) * 5,
            )
            .to_vec();
            (hits, spent, after_src, after_count, words)
        };

        // Call #1: (3*2*1) + (5*1*1) + (65535*1*1) = 65,546 groups.
        // Call #2: (3*2*1) + (5*1*1) = 11 groups.
        let expected_groups = (6 + 5 + 65_535) + (6 + 5);
        assert_eq!(
            hits, expected_groups,
            "valid indirect dispatches must all execute"
        );
        assert_eq!(
            spent,
            expected_groups * 64,
            "budget must reflect only active records below countBuffer"
        );
        assert_eq!(
            after_src, initial_src,
            "src_args must never be mutated in-place"
        );
        assert_eq!(
            after_count, initial_count,
            "count_buf must never be mutated"
        );

        // Check `dst_args` records 0..3: clamped group counts + preserved extra stride words.
        assert_eq!(
            &clamped_words[0..6],
            &[3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666]
        );
        assert_eq!(
            &clamped_words[6..12],
            &[5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC]
        );
        assert_eq!(
            &clamped_words[12..18],
            &[65_535, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567]
        );
        // Inactive slot 3 was never copied from `src_args`.
        assert_ne!(clamped_words[21], 0xDEAD_BEEF);
    }

    /// WARP D3D12 test proving `BUDGET` saturates without 32-bit unsigned
    /// wraparound across >64 huge indexed-draw records (`count = None`), while
    /// preserving `StartIndexLocation`, `BaseVertexLocation`,
    /// `StartInstanceLocation`, and custom stride padding, and leaving
    /// `src_args` untouched.
    #[test]
    fn warp_budget_saturates_without_wraparound_and_preserves_draw_fields() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_INDEXED: u32 = 1;
        const STRIDE: u32 = 24; // 5 indexed-draw words + 1 trailing custom word
        const RECORDS: u32 = 128; // 2 waves of 64: old InterlockedAdd wrapped 2^32 at 64!
        const BUDGET_CAP: u32 = 1 << 27;

        let total_bytes = (STRIDE * RECORDS) as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let dst_buf = warp.default_uav(total_bytes as u64);

        let mut initial_src = vec![0u8; total_bytes];
        for i in 0..RECORDS as usize {
            let words: [u32; 6] = [
                1 << 22,                     // IndexCount (< MOST_DRAW)
                u32::MAX,                    // InstanceCount -> clamps to 16 (cost = 1 << 26)
                1000 + i as u32,             // StartIndexLocation
                (-200i32 + i as i32) as u32, // BaseVertexLocation
                5000 + i as u32,             // StartInstanceLocation
                0xCAFE_0000 | (i as u32),    // Extra stride word
            ];
            let base = i * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                initial_src[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, total_bytes);
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, total_bytes);
        }

        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_INDEXED, STRIDE, RECORDS),
        ));
        done_on(&warp.list, &dst_buf);

        // SAFETY: open command list; copy clamped scratch buffer for verification.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total_bytes as u64);
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        warp.submit_and_wait();

        // SAFETY: GPU work completed.
        let (spent, after_src, out_words) = unsafe {
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), total_bytes).to_vec();
            let out_words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                total_bytes / 4,
            )
            .to_vec();
            (spent, after_src, out_words)
        };

        assert_eq!(
            spent, BUDGET_CAP,
            "budget must saturate at BUDGET without wrapping"
        );
        assert_eq!(after_src, initial_src, "src_args must remain untouched");

        let mut kept = 0usize;
        let mut zeroed = 0usize;
        for i in 0..RECORDS as usize {
            let rec = &out_words[i * 6..(i + 1) * 6];
            if rec[0] == (1 << 22) && rec[1] == 16 {
                kept += 1;
            } else {
                assert_eq!((rec[0], rec[1]), (0, 0), "excess draw must be zeroed");
                zeroed += 1;
            }
            assert_eq!(rec[2], 1000 + i as u32);
            assert_eq!(rec[3], (-200i32 + i as i32) as u32);
            assert_eq!(rec[4], 5000 + i as u32);
            assert_eq!(rec[5], 0xCAFE_0000 | (i as u32));
        }
        assert_eq!((kept, zeroed), (2, (RECORDS as usize) - 2));
    }

    /// Exercises `HostList::indirect_scratch`, `bound`, `done`, `Host::execute`,
    /// and `HostList::reset` end-to-end on the host device.
    #[test]
    fn host_list_reuses_and_grows_scratch_across_submissions() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((src_buf, src_ptr)) = host.shared_buffer(256 << 10) else {
            return;
        };
        let Some((count_buf, count_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped host buffers.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0x7F, 256 << 10);
            (count_ptr as *mut u32).write_volatile(2);
        }

        // First two calls fit inside the initial 64 KiB scratch buffer and
        // must reuse the exact same `ID3D12Resource`.
        let b1 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (0, 16, 64)).unwrap();
        assert_eq!(
            list.indirect_state(&b1),
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        );
        let b2 = bound(&list, (&src_buf, 64), Some((&count_buf, 0)), (1, 20, 128)).unwrap();
        assert_eq!(
            list.indirect_state(&b2),
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        );
        assert_eq!(
            b1.as_raw(),
            b2.as_raw(),
            "scratch buffer within capacity must be reused"
        );

        // A call needing >64 KiB grows the scratch buffer mid-list while keeping
        // `b1` alive until reset.
        let b3 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 5000)).unwrap();
        assert_eq!(
            list.indirect_state(&b3),
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        );
        assert_ne!(
            b3.as_raw(),
            b1.as_raw(),
            "larger request must grow scratch buffer"
        );

        list.close();
        host.execute(&[&list]);
        list.reset();

        // After reset, requests up to the grown high-water mark reuse `b3` with
        // zero new allocations.
        let b4 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 4096)).unwrap();
        assert_eq!(
            list.indirect_state(&b4),
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        );
        assert_eq!(
            b4.as_raw(),
            b3.as_raw(),
            "grown scratch buffer must persist across reset"
        );
        list.close();
        host.execute(&[&list]);
        list.reset();
    }

    #[test]
    fn gathered_records_must_fit_the_clamp() {
        assert_eq!(gatherable(0x1000, 0x6d7_1550, (10, 12)), Some(0x6d7_1550));
        assert_eq!(gatherable(0x1000, 0, (1, 20)), Some(0));
        assert_eq!(gatherable(0x1000, 0x6d7_1552, (10, 12)), None);
        assert_eq!(gatherable(0x1002, 0x40, (10, 12)), None);
        assert_eq!(gatherable(0x1000, 0x40, (10, 8)), None);
        assert_eq!(gatherable(0x1000, 0x40, (10, GATHER_STRIDE + 4)), None);
        assert_eq!(gatherable(0x1000, 0x40, (7, 12)), None);
        assert_eq!(gatherable(0x1000, 1 << 32, (10, 12)), None);
        assert_eq!(gatherable(0x1000, u64::from(u32::MAX) - 3, (10, 12)), None);
    }

    #[test]
    fn warp_gathered_records_come_out_as_if_clamped_one_by_one() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 12;
        let records: [(u32, [u32; 3]); 7] = [
            (0x3350, [5, 1, 1]),
            (0x0040, [519, 1, 1]),
            (0x0050, [0, 1, 1]),
            (0x7ff0, [70_000, 1, 1]),
            (0x1230, [u32::MAX, u32::MAX, u32::MAX]),
            (0x0010, [9, 7, 3]),
            (0x2000, [1, 0, 0]),
        ];
        let total = 0x8000usize;
        let mut src = vec![0x5Au8; total];
        for (at, words) in records {
            for (w, word) in words.into_iter().enumerate() {
                let i = at as usize + w * 4;
                src[i..i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let slots = u64::from(GATHER_MOST * STRIDE);
        let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
        let (_table_buf, table_ptr, table_gpu) = warp.shared_buffer(u64::from(GATHER_MOST) * 4);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(slots);
        let dst_buf = warp.default_uav(slots);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
            std::ptr::write_bytes(table_ptr, 0, GATHER_MOST as usize * 4);
            for (i, (at, _)) in records.into_iter().enumerate() {
                (table_ptr as *mut u32).add(i).write_volatile(at);
            }
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(readback_ptr, 0xEE, slots as usize);
        }
        assert!(record_gather_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            &src_buf,
            table_gpu,
            (KIND_MESH, STRIDE, records.len() as u32),
            true,
        ));
        // SAFETY: an open list; the scratch buffer, left in INDIRECT_ARGUMENT, is
        // transitioned for readback verification.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, slots);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (spent, out) = unsafe {
            (
                (budget_ptr as *const u32).read_volatile(),
                std::slice::from_raw_parts(
                    readback_ptr.cast::<u32>().cast_const(),
                    records.len() * 3,
                )
                .to_vec(),
            )
        };
        let want: Vec<[u32; 3]> = records
            .iter()
            .map(|(_, w)| {
                if w[0] > 65_535 || w[0] == 0 || w[1] == 0 || w[2] == 0 {
                    [0, 0, 0]
                } else {
                    let y = w[1].min(65_535);
                    let z = w[2].min(65_535);
                    let xy = if w[0] > 65_535 / y { 65_535 } else { w[0] * y };
                    let total = if xy > 65_535 / z { 65_535 } else { xy * z };
                    [total, 1, 1]
                }
            })
            .collect();
        for (i, want) in want.iter().enumerate() {
            assert_eq!(
                &out[i * 3..i * 3 + 3],
                want,
                "slot {i} (the record at {:#x})",
                records[i].0
            );
        }
        let charged: u32 = want.iter().map(|w| w[0] * w[1] * w[2] * 128).sum();
        assert_eq!(spent, charged, "each record charged once, as clamped alone");
        // SAFETY: a mapped buffer.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(src_ptr.cast_const(), total) },
            &src[..]
        );
    }

    #[test]
    fn warp_most_draw_empties_oversized_records_without_charging_budget() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DRAW: u32 = 0;
        const STRIDE: u32 = 16;
        const RECORDS: u32 = 4;
        let total = (STRIDE * RECORDS) as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
        let dst_buf = warp.default_uav(total as u64);

        let inputs: [[u32; 4]; 4] = [
            [1 << 23, 1, 0, 0],   // exactly MOST_DRAW -> zeroed
            [u32::MAX, 2, 1, 1],  // >= MOST_DRAW -> zeroed
            [1024, 3, 2, 4],      // small valid draw -> kept (cost = 3072)
            [1 << 24, 1, 3, 5],   // >= MOST_DRAW -> zeroed
        ];
        // SAFETY: mapped buffers.
        unsafe {
            for (i, w) in inputs.iter().enumerate() {
                for (k, val) in w.iter().enumerate() {
                    (src_ptr as *mut u32).add(i * 4 + k).write(*val);
                }
            }
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0xCC, total);
        }
        assert!(record_clamp(
            &warp.clamp,
            &warp.list,
            &dst_buf,
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_DRAW, STRIDE, RECORDS),
        ));
        done_on(&warp.list, &dst_buf);
        // SAFETY: open list.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
        }
        warp.submit_and_wait();

        // SAFETY: finished work; mapped buffers.
        let (spent, out) = unsafe {
            (
                (budget_ptr as *const u32).read_volatile(),
                std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), 16).to_vec(),
            )
        };
        assert_eq!(spent, 1024 * 3);
        assert_eq!(&out[0..2], &[0, 0]);
        assert_eq!(&out[4..6], &[0, 0]);
        assert_eq!(&out[8..12], &[1024, 3, 2, 4]);
        assert_eq!(&out[12..14], &[0, 0]);
    }

    #[test]
    fn warp_indirect_rest_zero_preserves_remaining_budget_for_later_records() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DRAW: u32 = 0;
        const STRIDE: u32 = 16;
        const RECORDS: u32 = 4;
        const BUDGET_CAP: u32 = 1 << 27;
        let run = |warp: &mut WarpHarness, rest: u32| -> (u32, Vec<u32>) {
            let clamp =
                make_from(&warp.device, &format!("#define REST {rest}\n{SOURCE}")).expect("clamp");
            let total = (STRIDE * RECORDS) as usize;
            let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
            let dst_buf = warp.default_uav(total as u64);
            let inputs: [[u32; 4]; 4] = [
                [100, 1, 7, 9],
                [250, 1, 7, 9],
                [50, 1, 7, 9],
                [100, 1, 7, 9],
            ];
            // SAFETY: mapped buffers sized for 4 * 16 bytes + 256-byte budget.
            unsafe {
                for (i, w) in inputs.iter().enumerate() {
                    for (k, val) in w.iter().enumerate() {
                        (src_ptr as *mut u32).add(i * 4 + k).write(*val);
                    }
                }
                (budget_ptr as *mut u32).write_volatile(BUDGET_CAP - 300);
                std::ptr::write_bytes(readback_ptr, 0, total);
            }
            assert!(record_clamp(
                &clamp,
                &warp.list,
                &dst_buf,
                budget_gpu,
                (&src_buf, 0),
                None,
                (KIND_DRAW, STRIDE, RECORDS),
            ));
            done_on(&warp.list, &dst_buf);
            // SAFETY: open command list.
            unsafe {
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list
                    .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
            }
            warp.submit_and_wait();
            // SAFETY: GPU finished.
            unsafe {
                (
                    (budget_ptr as *const u32).read_volatile(),
                    std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), 16)
                        .to_vec(),
                )
            }
        };

        let (spent_one, out_one) = run(&mut warp, 1);
        assert_eq!(spent_one, BUDGET_CAP);
        assert_eq!(&out_one[0..4], &[100, 1, 7, 9]);
        for i in 1..4 {
            assert_eq!(&out_one[i * 4..i * 4 + 4], &[0, 0, 7, 9]);
        }

        let (spent_zero, out_zero) = run(&mut warp, 0);
        assert_eq!(spent_zero, BUDGET_CAP - 50);
        assert_eq!(&out_zero[0..4], &[100, 1, 7, 9]);
        assert_eq!(&out_zero[4..8], &[0, 0, 7, 9]);
        assert_eq!(&out_zero[8..12], &[50, 1, 7, 9]);
        assert_eq!(&out_zero[12..16], &[100, 1, 7, 9]);
    }
}

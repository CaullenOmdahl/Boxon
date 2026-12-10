//! Every intermediate value of one pixel shader at a few screen texels, in one probe frame.
//!
//! `VKB_VALDUMP=<pixel shader hash prefix>[:<w>x<h>]`: the pipelines with that fragment shader get a
//! copy of their module that stores every 32-bit scalar result of `main` (floats as their bits) to a
//! host-visible buffer through a baked-in device address. Only invocations inside a WIN x WIN square
//! of the render target (`<w>x<h>`, default 2560x1440) land in the buffer, one slice per arrival at a
//! texel (two draws of the pipeline, overdraw: up to LAYERS); the rest write to a shared dummy slice.
//! The square is the first point of the frame's `<shot>.probe` (pixprobe.rs), armed with the probe
//! frame; at its end the buffer goes to `<shot>.valdump.bin`. The module before patching and the slot
//! table (`slot -> SPIR-V id`) are written once next to the shot as `valdump-<hash>.spv/.slots`, so a
//! script reads each value with the instruction that made it (`<scratch>/jar/valdump.py`).
//!
//! This replaces a bisect over output swaps with one frame: the first value that goes out of range is
//! found offline, with its inputs.
//!
//! Owner jar (greenfield/jar); reason: which value of the glass pixel shader b37565055f2f7d3b exceeds
//! 65504 at the jar's candy texels, and from which input; remove when the jar speckles are explained
//! and no other shader needs it, or when a RenderDoc world replay fits in RAM.
//!
//! Threads: the patch runs on the pipeline workers (it writes the two small files there, once per
//! shader); arming and the dump run on the renderer inside the per-op probe frame it already stalls
//! (debug frames only, as pixprobe). Every non-window invocation still stores to the dummy slice, so
//! the patched pipeline is slower in every frame: a debug run only.
use std::sync::OnceLock;

/// Side of the square of texels dumped.
pub const WIN: u32 = 32;
/// Arrivals kept per texel.
pub const LAYERS: u32 = 3;
/// Header words: [0] x0, [1] y0, [2] dummy counter, [3] slots (N), [4] magic, [5] the largest |SV_Target|
/// component's bits of the frame, [6] its texel (y << 16 | x), [7] scratch, [8] re-arms left.
const HDR: u32 = 16;
const MAGIC: u32 = 0x5644_4d50;
/// Buffer size: N * (1 + LAYERS * WIN * WIN) words fit for N up to ~13k.
const BYTES: u64 = 160 << 20;

struct Dump {
    addr: u64,
    ptr: usize,
    size: (u32, u32),
    prefix: &'static str,
}

static DUMP: OnceLock<Option<Dump>> = OnceLock::new();
/// Slots of the patched module (the same for every pipeline of the shader).
static SLOTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn spec() -> Option<(&'static str, (u32, u32))> {
    let v = crate::envc!("VKB_VALDUMP").ok()?;
    let (h, size) = match v.split_once(':') {
        Some((h, s)) => {
            let (w, hh) = s.split_once('x')?;
            (h, (w.parse().ok()?, hh.parse().ok()?))
        }
        None => (v, (2560, 1440)),
    };
    (!h.is_empty()).then_some((h, size))
}

fn config_salt(prefix: &str, (w, h): (u32, u32)) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for b in prefix
        .as_bytes()
        .iter()
        .copied()
        .chain([0])
        .chain(w.to_le_bytes())
        .chain(h.to_le_bytes())
    {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    if hash == 0 { 1 } else { hash }
}

/// Returns `0` when `VKB_VALDUMP` is inactive, or a deterministic non-zero 32-bit FNV-1a hash
/// of the active `VKB_VALDUMP` configuration (`prefix` and render target size) so pipeline caches
/// stay isolated from valdump-patched modules (#196).
pub(crate) fn active_cache_salt() -> u32 {
    spec().map_or(0, |(prefix, size)| config_salt(prefix, size))
}

/// At device creation: the buffer, when `VKB_VALDUMP` is set.
pub fn init(d: &crate::dev::Dev) {
    DUMP.get_or_init(|| {
        let (prefix, size) = spec()?;
        let b = match d.buffer_readback(BYTES, ash::vk::BufferUsageFlags::STORAGE_BUFFER) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("vkback valdump: no buffer ({e}), off");
                return None;
            }
        };
        let w = unsafe { std::slice::from_raw_parts_mut(b.ptr as *mut u32, HDR as usize) };
        w.fill(0);
        w[0] = u32::MAX;
        w[1] = u32::MAX;
        w[4] = MAGIC;
        let r = Dump { addr: b.addr, ptr: b.ptr as usize, size, prefix };
        // The buffer lives as long as the process (debug run).
        // reason: `b` has no `Drop` today; the call states the intent that this buffer is never released.
        #[allow(clippy::forget_non_drop)]
        std::mem::forget(b);
        Some(r)
    });
}

fn words() -> Option<&'static mut [u32]> {
    let d = DUMP.get()?.as_ref()?;
    Some(unsafe { std::slice::from_raw_parts_mut(d.ptr as *mut u32, (BYTES / 4) as usize) })
}

fn used(n: u32) -> usize {
    (HDR + WIN * WIN + n * (1 + LAYERS * WIN * WIN)) as usize
}

/// Probe frame armed: the square around the first point (0..1 of the target), counters and data zeroed.
pub fn arm(x: f32, y: f32) -> Option<String> {
    let d = DUMP.get()?.as_ref()?;
    let n = SLOTS.load(std::sync::atomic::Ordering::Relaxed);
    let w = words()?;
    let cx = (x * d.size.0 as f32) as u32;
    let cy = (y * d.size.1 as f32) as u32;
    let (x0, y0) = (cx.saturating_sub(WIN / 2), cy.saturating_sub(WIN / 2));
    let u = used(n).min(w.len());
    w[HDR as usize..u].fill(0);
    w[2] = 0;
    w[5] = 0;
    w[6] = 0;
    w[1] = y0;
    w[0] = x0;
    Some(format!("vkback valdump: armed at {x0},{y0} ({WIN}x{WIN}, {n} slots)"))
}

/// Probe frame done: the buffer to `<shot>.valdump.bin`; the square off again. When no invocation landed in
/// the square, a new probe is asked for (`<shot>.probe`) at the texel with the frame's largest source-0 value
/// (header [5]/[6]), at most twice per run: the next frame has the target surface about where it was.
pub fn take(base: &std::path::Path) -> Option<String> {
    let d = DUMP.get()?.as_ref()?;
    let w = words()?;
    w[0] = u32::MAX;
    w[1] = u32::MAX;
    let n = SLOTS.load(std::sync::atomic::Ordering::Relaxed);
    w[3] = n;
    let u = used(n).min(w.len());
    let hits = w[HDR as usize..(HDR + WIN * WIN) as usize].iter().filter(|&&c| c > 0).count();
    let (mx, at) = (f32::from_bits(w[5]), w[6]);
    let (ax, ay) = (at & 0xffff, at >> 16);
    let bytes: Vec<u8> = w[..u].iter().flat_map(|x| x.to_le_bytes()).collect();
    let path = base.with_extension("valdump.bin");
    let r = std::fs::write(&path, &bytes);
    let mut line = format!("vkback valdump: {u} words -> {} ({r:?}); texels hit {hits}, dummy arrivals {}, largest source 0 {mx} at {ax},{ay}", path.display(), w[2]);
    static REARMS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2);
    if hits == 0 && w[2] == 0 {
        // The shader did not draw in this frame (another scene): the caller looks again.
        line += "; valdump empty";
    } else if hits == 0 && w[5] != 0 && REARMS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) > 0 {
        let (x, y) = ((ax as f32 + 0.5) / d.size.0 as f32, (ay as f32 + 0.5) / d.size.1 as f32);
        let req = base.with_extension("probe");
        let r = std::fs::write(&req, format!("{x:.5} {y:.5} 24\n"));
        line += &format!("; re-armed at {x:.4} {y:.4} ({r:?})");
    } else {
        line += "; valdump done";
    }
    Some(line)
}

/// The pipeline worker's hook: patches `code` when `hash` is the one asked for.
pub fn maybe_patch(code: &mut std::borrow::Cow<'_, [u32]>, hash: &str) {
    let Some(Some(d)) = DUMP.get() else { return };
    if !hash.starts_with(d.prefix) {
        return;
    }
    let orig: Vec<u32> = code.to_vec();
    match patch(&orig, d.addr) {
        Ok((out, slots)) => {
            let n = slots.len() as u32;
            if used(n) as u64 * 4 > BYTES {
                eprintln!("vkback valdump: {hash}: {n} slots do not fit, not patched");
                return;
            }
            SLOTS.store(n, std::sync::atomic::Ordering::Relaxed);
            if let Some(shot) = crate::envc!("VKB_LIVE_SHOT").ok().map(std::path::PathBuf::from) {
                let dir = shot.parent().map(|p| p.to_path_buf()).unwrap_or_default();
                let spv: Vec<u8> = orig.iter().flat_map(|x| x.to_le_bytes()).collect();
                let _ = std::fs::write(dir.join(format!("valdump-{hash}.spv")), spv);
                let table: String = slots.iter().map(|s| format!("{s}\n")).collect();
                let _ = std::fs::write(dir.join(format!("valdump-{hash}.slots")), table);
            }
            eprintln!("vkback valdump: {hash}: {n} values stored per invocation");
            *code = std::borrow::Cow::Owned(out);
        }
        Err(e) => eprintln!("vkback valdump: {hash}: not patched: {e}"),
    }
}

/// SPIR-V opcodes used (SPIR-V 1.6, 3.52).
mod op {
    pub const ENTRY_POINT: u32 = 15;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const CONSTANT: u32 = 43;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const CONVERT_F_TO_U: u32 = 109;
    pub const CONVERT_U_TO_PTR: u32 = 120;
    pub const BITCAST: u32 = 124;
    pub const I_ADD: u32 = 128;
    pub const I_SUB: u32 = 130;
    pub const I_MUL: u32 = 132;
    pub const LOGICAL_AND: u32 = 167;
    pub const SELECT: u32 = 169;
    pub const U_LESS_THAN: u32 = 176;
    pub const PHI: u32 = 245;
    pub const LABEL: u32 = 248;
    pub const LINE: u32 = 8;
    pub const NO_LINE: u32 = 317;
    pub const ATOMIC_I_ADD: u32 = 234;
    pub const ATOMIC_U_MAX: u32 = 239;
    pub const U_GREATER_THAN: u32 = 172;
    pub const SHIFT_LEFT_LOGICAL: u32 = 196;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_AND: u32 = 199;
}
const STORAGE_INPUT: u32 = 1;
const STORAGE_PSB: u32 = 5349;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;
const STORAGE_OUTPUT: u32 = 3;
const BUILTIN_FRAG_COORD: u32 = 15;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_OFFSET: u32 = 35;
const MEM_ALIGNED: u32 = 2;
/// QueueFamily: Device would need VulkanMemoryModelDeviceScope (spirv-val).
const SCOPE_QUEUE_FAMILY: u32 = 5;

fn ins(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = vec![((operands.len() as u32 + 1) << 16) | op];
    v.extend_from_slice(operands);
    v
}

/// Whether an instruction at module level belongs before the types (debug and annotation sections).
fn preamble(op: u32) -> bool {
    matches!(op, 2..=8 | 10 | 11 | 14..=17 | 71..=75 | 317 | 330..=332 | 5632 | 5633)
}

/// The patched module and its slots (the SPIR-V id stored in each).
pub fn patch(code: &[u32], addr: u64) -> Result<(Vec<u32>, Vec<u32>), String> {
    if code.len() < 5 || code[0] != 0x0723_0203 {
        return Err("not SPIR-V".into());
    }
    let bound = std::cell::Cell::new(code[3]);
    let fresh = || {
        bound.set(bound.get() + 1);
        bound.get() - 1
    };
    let (mut u32_t, mut u64_t, mut f32_t, mut i32_t, mut bool_t) = (None, None, None, None, None);
    let mut vec4f = None;
    let mut input_ptrs = std::collections::HashMap::new();
    let mut frag_coord_id = None;
    let mut main = None;
    let mut annot_end = None;
    let mut types_end = None;
    let mut frag_coord_var = None;
    let mut at = 5;
    let mut insts = vec![];
    let (mut loc0, mut indexed, mut outputs) = (std::collections::HashSet::new(), std::collections::HashSet::new(), std::collections::HashSet::new());
    while at < code.len() {
        let (o, len) = (code[at] & 0xffff, (code[at] >> 16) as usize);
        if len == 0 || at + len > code.len() {
            return Err(format!("bad instruction at word {at}"));
        }
        let w = &code[at..at + len];
        if annot_end.is_none() && !preamble(o) {
            annot_end = Some(at);
        }
        match o {
            op::ENTRY_POINT => main = Some(w[2]),
            op::TYPE_INT if w[2] == 32 && w[3] == 0 => u32_t = Some(w[1]),
            op::TYPE_INT if w[2] == 32 && w[3] == 1 => i32_t = Some(w[1]),
            op::TYPE_INT if w[2] == 64 && w[3] == 0 => u64_t = Some(w[1]),
            op::TYPE_FLOAT if w[2] == 32 => f32_t = Some(w[1]),
            op::TYPE_BOOL => bool_t = Some(w[1]),
            op::TYPE_VECTOR if Some(w[2]) == f32_t && w[3] == 4 => vec4f = Some(w[1]),
            op::TYPE_POINTER if w[2] == STORAGE_INPUT => {
                input_ptrs.insert(w[1], w[3]);
            }
            op::DECORATE if w.len() >= 4 && w[2] == DEC_BUILTIN && w[3] == BUILTIN_FRAG_COORD => frag_coord_id = Some(w[1]),
            op::DECORATE if w.len() >= 4 && w[2] == DEC_LOCATION && w[3] == 0 => {
                loc0.insert(w[1]);
            }
            op::DECORATE if w.len() >= 4 && w[2] == DEC_INDEX => {
                indexed.insert(w[1]);
            }
            op::VARIABLE if types_end.is_none() && w.len() >= 4 && w[3] == STORAGE_OUTPUT => {
                outputs.insert(w[2]);
            }
            op::VARIABLE if types_end.is_none() && Some(w[2]) == frag_coord_id => frag_coord_var = Some((w[1], w[2])),
            op::FUNCTION if types_end.is_none() => types_end = Some(at),
            _ => {}
        }
        insts.push((at, len));
        at += len;
    }
    let (Some(main), Some(annot_end), Some(types_end)) = (main, annot_end, types_end) else { return Err("no entry point or function".into()) };
    let (Some(f32_t), Some(bool_t), Some(vec4f)) = (f32_t, bool_t, vec4f) else { return Err("no float, bool or vec4 type".into()) };
    let Some((fc_ptr_t, fc_var)) = frag_coord_var else { return Err("no FragCoord input".into()) };
    if input_ptrs.get(&fc_ptr_t) != Some(&vec4f) {
        return Err("FragCoord is not a vec4 input".into());
    }
    let mut decos = vec![];
    let mut types = vec![];
    let u32_t = u32_t.unwrap_or_else(|| {
        let id = fresh();
        types.extend(ins(op::TYPE_INT, &[id, 32, 0]));
        id
    });
    let u64_t = u64_t.ok_or("no 64-bit integer type (Int64)")?;
    let arr = fresh();
    let st = fresh();
    let pst = fresh();
    let pu = fresh();
    types.extend(ins(op::TYPE_RUNTIME_ARRAY, &[arr, u32_t]));
    types.extend(ins(op::TYPE_STRUCT, &[st, arr]));
    types.extend(ins(op::TYPE_POINTER, &[pst, STORAGE_PSB, st]));
    types.extend(ins(op::TYPE_POINTER, &[pu, STORAGE_PSB, u32_t]));
    decos.extend(ins(op::DECORATE, &[arr, DEC_ARRAY_STRIDE, 4]));
    decos.extend(ins(op::DECORATE, &[st, DEC_BLOCK]));
    decos.extend(ins(op::MEMBER_DECORATE, &[st, 0, DEC_OFFSET, 0]));
    let mut kconst = std::collections::HashMap::new();
    let mut k = |types: &mut Vec<u32>, v: u32| -> u32 {
        *kconst.entry(v).or_insert_with(|| {
            let id = fresh();
            types.extend(ins(op::CONSTANT, &[u32_t, id, v]));
            id
        })
    };
    let kaddr = fresh();
    types.extend(ins(op::CONSTANT, &[u64_t, kaddr, addr as u32, (addr >> 32) as u32]));

    // The values: every 32-bit scalar result in `main` (word 1 a result type of those).
    let scalar = |t: u32| t == f32_t || t == u32_t || Some(t) == i32_t;
    let mut out: Vec<u32> = Vec::with_capacity(code.len() * 3);
    let mut slots = vec![];
    // The entry code's results.
    let (fc, fx, fy, xu, yu, hdr, p0, x0, p1, y0, dx, dy, inx, iny, inw, pixm, pix, cidxa, cidx, pc, layer, inl, ok, lw, lp, bm, base_real, base) = (
        fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(),
        fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh(),
    );
    let mut next_slot = 0u32;
    let dummy = HDR + WIN * WIN;
    // Count all slots first.
    let mut total = 0u32;
    {
        let mut in_m = false;
        for &(at, len) in &insts {
            let w = &code[at..at + len];
            let o = w[0] & 0xffff;
            if !in_m {
                in_m = o == op::FUNCTION && w[2] == main;
                continue;
            }
            if o == op::FUNCTION_END {
                break;
            }
            if len >= 3 && o != op::VARIABLE && scalar(w[1]) {
                total += 1;
            }
        }
    }
    let data0 = dummy + total;
    let (k0, k1, k2, kw, kl, kn, kdummy, kdata, kcnt, kdev, ww) = (
        k(&mut types, 0), k(&mut types, 1), k(&mut types, 2), k(&mut types, WIN), k(&mut types, LAYERS), k(&mut types, total),
        k(&mut types, dummy), k(&mut types, data0), k(&mut types, HDR), k(&mut types, SCOPE_QUEUE_FAMILY), k(&mut types, WIN * WIN),
    );
    // Memory semantics None (0).
    let ksem = k0;
    let entry_code = {
        let mut e = vec![];
        e.extend(ins(op::LOAD, &[vec4f, fc, fc_var]));
        e.extend(ins(op::COMPOSITE_EXTRACT, &[f32_t, fx, fc, 0]));
        e.extend(ins(op::COMPOSITE_EXTRACT, &[f32_t, fy, fc, 1]));
        e.extend(ins(op::CONVERT_F_TO_U, &[u32_t, xu, fx]));
        e.extend(ins(op::CONVERT_F_TO_U, &[u32_t, yu, fy]));
        e.extend(ins(op::CONVERT_U_TO_PTR, &[pst, hdr, kaddr]));
        e.extend(ins(op::ACCESS_CHAIN, &[pu, p0, hdr, k0, k0]));
        e.extend(ins(op::LOAD, &[u32_t, x0, p0, MEM_ALIGNED, 4]));
        e.extend(ins(op::ACCESS_CHAIN, &[pu, p1, hdr, k0, k1]));
        e.extend(ins(op::LOAD, &[u32_t, y0, p1, MEM_ALIGNED, 4]));
        e.extend(ins(op::I_SUB, &[u32_t, dx, xu, x0]));
        e.extend(ins(op::I_SUB, &[u32_t, dy, yu, y0]));
        e.extend(ins(op::U_LESS_THAN, &[bool_t, inx, dx, kw]));
        e.extend(ins(op::U_LESS_THAN, &[bool_t, iny, dy, kw]));
        e.extend(ins(op::LOGICAL_AND, &[bool_t, inw, inx, iny]));
        e.extend(ins(op::I_MUL, &[u32_t, pixm, dy, kw]));
        e.extend(ins(op::I_ADD, &[u32_t, pix, pixm, dx]));
        e.extend(ins(op::I_ADD, &[u32_t, cidxa, pix, kcnt]));
        e.extend(ins(op::SELECT, &[u32_t, cidx, inw, cidxa, k2]));
        e.extend(ins(op::ACCESS_CHAIN, &[pu, pc, hdr, k0, cidx]));
        e.extend(ins(op::ATOMIC_I_ADD, &[u32_t, layer, pc, kdev, ksem, k1]));
        e.extend(ins(op::U_LESS_THAN, &[bool_t, inl, layer, kl]));
        e.extend(ins(op::LOGICAL_AND, &[bool_t, ok, inw, inl]));
        e.extend(ins(op::I_MUL, &[u32_t, lw, layer, ww]));
        e.extend(ins(op::I_ADD, &[u32_t, lp, lw, pix]));
        e.extend(ins(op::I_MUL, &[u32_t, bm, lp, kn]));
        e.extend(ins(op::I_ADD, &[u32_t, base_real, bm, kdata]));
        e.extend(ins(op::SELECT, &[u32_t, base, ok, base_real, kdummy]));
        e
    };
    // The frame's largest |source 0| component and its texel (header [5], [6]; [7] takes the losers' stores).
    let target0: std::collections::HashSet<u32> = outputs.iter().copied().filter(|v| loc0.contains(v) && !indexed.contains(v)).collect();
    let (k16, kabs, k5, k6, k7) = (k(&mut types, 16), k(&mut types, 0x7fff_ffff), k(&mut types, 5), k(&mut types, 6), k(&mut types, 7));
    let (ysh, coords) = (fresh(), fresh());
    let entry_code = {
        let mut e = entry_code;
        e.extend(ins(op::SHIFT_LEFT_LOGICAL, &[u32_t, ysh, yu, k16]));
        e.extend(ins(op::BITWISE_OR, &[u32_t, coords, ysh, xu]));
        e
    };
    let track = |out: &mut Vec<u32>, v: u32| {
        let (b, a, pm, old, gt, ci, pcrd) = (fresh(), fresh(), fresh(), fresh(), fresh(), fresh(), fresh());
        out.extend(ins(op::BITCAST, &[u32_t, b, v]));
        out.extend(ins(op::BITWISE_AND, &[u32_t, a, b, kabs]));
        out.extend(ins(op::ACCESS_CHAIN, &[pu, pm, hdr, k0, k5]));
        out.extend(ins(op::ATOMIC_U_MAX, &[u32_t, old, pm, kdev, ksem, a]));
        out.extend(ins(op::U_GREATER_THAN, &[bool_t, gt, a, old]));
        out.extend(ins(op::SELECT, &[u32_t, ci, gt, k6, k7]));
        out.extend(ins(op::ACCESS_CHAIN, &[pu, pcrd, hdr, k0, ci]));
        out.extend(ins(op::STORE, &[pcrd, coords, MEM_ALIGNED, 4]));
    };
    let mut chains0 = std::collections::HashSet::new();
    let mut float_ids = std::collections::HashSet::new();
    let mut tracked = 0;
    let mut store_code = |types: &mut Vec<u32>, out: &mut Vec<u32>, v: u32, is_f: bool, slot: u32| {
        let bits = if is_f {
            let b = fresh();
            out.extend(ins(op::BITCAST, &[u32_t, b, v]));
            b
        } else {
            v
        };
        let ks = k(types, slot);
        let (i, p) = (fresh(), fresh());
        out.extend(ins(op::I_ADD, &[u32_t, i, base, ks]));
        out.extend(ins(op::ACCESS_CHAIN, &[pu, p, hdr, k0, i]));
        out.extend(ins(op::STORE, &[p, bits, MEM_ALIGNED, 4]));
    };
    let mut in_m = false;
    let mut label_seen = false;
    let mut entry_emitted = false;
    let mut phis: Vec<(u32, bool, u32)> = vec![];
    let mut body_out = vec![];
    for &(at, len) in &insts {
        let w = &code[at..at + len];
        let o = w[0] & 0xffff;
        if !in_m {
            body_out.extend_from_slice(w);
            in_m = o == op::FUNCTION && w[2] == main;
            continue;
        }
        if o == op::FUNCTION_END {
            in_m = false;
            body_out.extend_from_slice(w);
            continue;
        }
        if o == op::LABEL {
            label_seen = true;
            body_out.extend_from_slice(w);
            continue;
        }
        if label_seen && !entry_emitted && !matches!(o, op::VARIABLE | op::LINE | op::NO_LINE) {
            entry_emitted = true;
            body_out.extend_from_slice(&entry_code);
        }
        if o != op::PHI && !phis.is_empty() {
            for (v, f, s) in std::mem::take(&mut phis) {
                store_code(&mut types, &mut body_out, v, f, s);
            }
        }
        body_out.extend_from_slice(w);
        if len >= 3 && w[1] == f32_t && o != op::VARIABLE {
            float_ids.insert(w[2]);
        }
        if o == op::ACCESS_CHAIN && len >= 4 && target0.contains(&w[3]) {
            chains0.insert(w[2]);
        }
        if o == op::STORE && len >= 3 && (chains0.contains(&w[1]) || target0.contains(&w[1])) && float_ids.contains(&w[2]) {
            track(&mut body_out, w[2]);
            tracked += 1;
        }
        if len >= 3 && o != op::VARIABLE && scalar(w[1]) {
            let s = next_slot;
            next_slot += 1;
            slots.push(w[2]);
            if o == op::PHI {
                phis.push((w[2], w[1] == f32_t, s));
            } else {
                store_code(&mut types, &mut body_out, w[2], w[1] == f32_t, s);
            }
        }
    }
    if tracked == 0 {
        return Err("no scalar store to source 0 found".into());
    }
    if next_slot != total {
        return Err(format!("slot count {next_slot} != {total}"));
    }
    // Assemble: header (new bound), preamble, our decorations, types up to the first function + ours, rest.
    out.extend_from_slice(&code[..5]);
    out[3] = bound.get();
    let head_end = insts.iter().position(|&(a, _)| a == annot_end).unwrap();
    let types_idx = insts.iter().position(|&(a, _)| a == types_end).unwrap();
    for &(a, l) in &insts[..head_end] {
        out.extend_from_slice(&code[a..a + l]);
    }
    out.extend_from_slice(&decos);
    for &(a, l) in &insts[head_end..types_idx] {
        out.extend_from_slice(&code[a..a + l]);
    }
    out.extend_from_slice(&types);
    // body_out holds every instruction from the first function on, but also the module-level ones
    // before it (emitted while not in main): skip those.
    let pre: usize = insts[..types_idx].iter().map(|&(_, l)| l).sum();
    out.extend_from_slice(&body_out[pre..]);
    Ok((out, slots))
}

#[cfg(test)]
mod tests {
    #[test]
    fn active_cache_salt_hashes_config_deterministically() {
        let a = super::config_salt("b3756505", (2560, 1440));
        let b = super::config_salt("b3756505", (2560, 1440));
        let c = super::config_salt("b3756505", (3840, 2160));
        assert_eq!(a, b);
        assert_ne!(a, 0);
        assert_ne!(a, c);
        if std::env::var_os("VKB_VALDUMP").is_none() {
            assert_eq!(super::active_cache_salt(), 0);
        }
    }

    /// `VALDUMP_SPV=<module.spv> cargo test -p vkback valdump -- --ignored`: patches a real module and
    /// writes `<module>.patched.spv` for spirv-val (the glass module: <scratch>/jar/valdump-*.spv).
    #[test]
    #[ignore]
    fn patches_a_real_module() {
        let Ok(p) = std::env::var("VALDUMP_SPV") else { return };
        let b = std::fs::read(&p).unwrap();
        let w: Vec<u32> = b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (out, slots) = super::patch(&w, 0x1234_5678_9000).unwrap();
        assert!(!slots.is_empty());
        let o: Vec<u8> = out.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{p}.patched.spv"), o).unwrap();
    }
}

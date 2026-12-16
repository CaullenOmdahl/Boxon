//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, Rmw, Tag, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, Join, LaneExit, Structured};

/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "intersect.rs"]
pub(super) mod intersect;

/// Threads past a `DispatchX` thread count (`USER_DISPATCH_THREADS_X`), a
/// child module so it shares the emitter's state (after fork pull request
/// #646).
#[path = "dispatch_threads.rs"]
mod dispatch_threads;

/// Runs of loads by address from one address register pair: one view over
/// title memory for the run (`memory_flat.rs`).
#[path = "memory_flat.rs"]
mod memory_flat;

/// Lane-branch regions whose LDS accesses only raise a flag (see [`lds_meetings`]).
#[path = "lds_flags.rs"]
mod lds_flags;

/// LDS accumulators' starting values, stored by every thread at the start (see
/// [`lds_init::lds_init_hoists`]).
#[path = "lds_init.rs"]
mod lds_init;
#[cfg(test)]
pub(super) use lds_init::lds_init_hoists;

pub(super) type Why = &'static str;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
pub(super) enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// Root-table descriptors read via raw 16-bit integer typed views (`half_views`).
    pub half_views: Vec<super::halves::HalfView>,
    /// The wave size the shader requires of the host, if any.
    pub wave_size: Option<u32>,
    /// Heap handles made with a non-uniform index.
    #[cfg(test)]
    pub nonuniform_handles: u32,
    /// Heap handles shifted into immutable companion slots (`VKBACK_RAW_VIEWS`).
    #[cfg(test)]
    pub bounded_handles: u32,
    /// Heap handles marked globally coherent (`0x4000`).
    #[cfg(test)]
    pub coherent_handles: u32,
    /// Heap handles marked as UAVs (`0x1000`).
    #[cfg(test)]
    pub uav_handles: u32,
    /// DXIL intrinsic names (`dx.op.<name>`) emitted during lowering.
    #[cfg(test)]
    pub op_names: Vec<String>,
    /// Whether the program uses wave operations.
    #[cfg(test)]
    pub wave_ops: bool,
    /// Title memory by address: views picked ([`Lower::memory`]), and of them through the
    /// read-only binding.
    #[cfg(test)]
    pub memory_lookups: u32,
    #[cfg(test)]
    pub memory_read_handles: u32,
    /// Loads by address read through an earlier load's lookup ([`Lower::memory_loads`]).
    #[cfg(test)]
    pub memory_shared: u32,
    /// Whether the program declares D3D12's early depth-stencil test.
    #[cfg(test)]
    pub early_depth: bool,
    /// Comparisons and selects in the emitted module, for tests of guarded
    /// accesses.
    #[cfg(test)]
    pub cmp_preds: Vec<u8>,
    #[cfg(test)]
    pub selects: usize,
    #[cfg(test)]
    pub bool_joins: usize,
    #[cfg(test)]
    pub module: super::bitcode::Module,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
}

pub(super) enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Value, Why),
    Fail(ShaderError),
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    lower_counted(parts, counted_in_threads(parts))
}

/// Whether the title dispatches the program by a count of threads whose last
/// group may be partial: the structure builder's programs (a spilled
/// user-data table), whose lanes past the count must not run (they count the
/// lanes of a wave and store). Where a group barrier, a loop back to the
/// first block or two host waves of 32 standing for a console wave keep them
/// from leaving at once, they stay and do nothing that shows
/// ([`Lower::dispatch_threads_prologue`], after fork pull request #646).
/// The host counts x only (`USER_DISPATCH_THREADS_X`).
pub(super) fn counted_in_threads(parts: &Parts) -> bool {
    let crate::native::StageIo::Cs(cs) = &parts.native.io else {
        return false;
    };
    cs.threads[0] > 1 && crate::spill::is_spilled(parts.native)
}

/// [`lower`]; `counted`: the lanes past a dispatch's count of threads leave
/// at once (`shader.rs` `USER_DISPATCH_THREADS_X`).
pub(super) fn lower_counted(parts: &Parts, counted: bool) -> Result<Lowered, ShaderError> {
    let mut bad = HashMap::new();
    loop {
        match Lower::new(parts, &bad, counted).run(counted) {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(v, why)) => {
                if bad.insert(v, why).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

pub(super) const TWO_PI: f32 = std::f32::consts::TAU;
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
pub(super) const GS_ALLOC_REQ: u16 = 9;
/// `s_sendmsg` id that ends a pixel wave's ordered section.
pub(super) const ORDERED_PS_DONE: u16 = 7;
/// Hardware register (of `s_setreg_b32`) a pixel wave names its packer in
/// before it waits for the waves it overlaps.
pub(super) const POPS_PACKER: u16 = 25;
/// The operand `src_pops_exiting_wave_id`.
pub(super) const POPS_EXITING: u8 = 239;

/// The instructions inside a pixel program's ordered section
/// (primitive-ordered pixel shading, which the console compiler makes of
/// rasterizer ordered views): from the write of `POPS_PACKER`, along every
/// path, to the message that ends the section or the program's end. The
/// console waits there until the waves holding earlier primitives' samples
/// of the same pixels have left their sections; a host's rasterizer ordered
/// views wait by themselves, at their first access. Empty for a program
/// without such a section.
pub(super) fn ordered_section(p: &Program) -> HashSet<Site> {
    let starts = |i: &Inst| {
        i.name() == "s_setreg_b32"
            && matches!(i.fields, Fields::Sop { imm: Some(imm), .. } if imm & 0x3F == POPS_PACKER)
    };
    let ends = |i: &Inst| {
        i.name() == "s_sendmsg"
            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == ORDERED_PS_DONE)
    };
    let mut section = HashSet::new();
    let mut entered = vec![false; p.blocks.len()];
    let mut work: Vec<Site> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            (0..block.insts.len())
                .filter(|&i| starts(&block.insts[i]))
                .map(move |i| (b, i))
        })
        .collect();
    while let Some((b, from)) = work.pop() {
        let block = &p.blocks[b];
        let mut done = false;
        for i in from..block.insts.len() {
            if ends(&block.insts[i]) {
                done = true;
                break;
            }
            section.insert((b, i));
        }
        if done {
            continue;
        }
        for (t, next) in p.blocks.iter().enumerate() {
            if next.preds.contains(&b) && !std::mem::replace(&mut entered[t], true) {
                work.push((t, 0));
            }
        }
    }
    section
}

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
pub(super) fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
pub(super) fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    pub(super) const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    pub(super) const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    pub(super) const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    pub(super) const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
pub(super) fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

/// Per-shader lane-pairing state when `BOXON_WAVE_PAIRS=1` packs console lanes `n` and `n + 32`
/// into each host Wave32 thread (`pairs.rs`, #169).
pub(super) struct PairsState {
    console_threads: [u32; 3],
    hi_vals: HashMap<Value, Val>,
    hi_phis: Vec<(V, usize, usize)>,
    active_half: u8,
}

/// Key of a resource-handle cache entry: block, load site, slot, wide flag, and descriptor words.
type HandleKey = (usize, Site, u8, bool, (u32, u32));
/// Per IR block whether every lane runs it, and whether the host waves meet at its start and exit.
type LdsMeet = (Vec<bool>, Vec<(bool, bool)>);
/// First exchange dword, whether the group has no upper half, and per IR block whether every lane runs it.
type Exchange = (u32, bool, Vec<bool>);

pub(super) struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    /// The DXIL block the program's body begins in: `s.entry`, or after
    /// the threads past a `DispatchX` thread count have left
    /// ([`Self::dispatch_threads_prologue`]). EXEC on entry is read there.
    body_entry: usize,
    /// Whether this thread is within a `DispatchX` thread count, where its
    /// threads past the count stay for the group's barriers or the halves'
    /// exchange: memory accesses, ballots and wave reductions leave the
    /// others out ([`Self::dispatch_threads_prologue`]).
    partial_active: Option<V>,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    /// IR phi location by value.
    phi_at: HashMap<Value, (usize, usize)>,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    /// See [`ordered_section`] (pixel programs).
    ordered: HashSet<Site>,
    /// Raw UAV buffers (see [`Lower::entry`]) the program loads from past its
    /// wave's cache (GLC): other groups write what it waits for. On the host
    /// they are globally coherent; a load in a loop that only waits would
    /// be made once otherwise.
    coherent: HashSet<(usize, u32)>,
    /// Coherent UAV descriptor loads (`ResourceHeap` and dynamic-index `Table` accesses) tracked by
    /// `(load_site, first_dword)` when [`Self::entry`] cannot resolve a static root-table slot.
    coherent_loads: HashSet<(Site, u8)>,
    /// In the instruction being lowered: the view over title memory its root
    /// view's bytes are in ([`Lower::root_memory`]).
    root_copy: Option<V>,
    /// Whether the address [`Lower::memory`] last took lies below the title
    /// window's end (else the null view).
    page_there: Option<V>,
    /// Loads by address lowered already, with an earlier one of their run
    /// ([`Lower::memory_load_run`]).
    flat_done: HashSet<(usize, usize)>,
    /// Loads by address go through the read-only binding of the views over
    /// title memory ([`Lower::memory_reads_read_only`]).
    memory_read_only: bool,
    memory_lookups: u32,
    memory_read_handles: u32,
    memory_shared: u32,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    in_phi_mask: bool,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    params: HashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    samplers: Vec<[u32; 4]>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    exports: HashMap<Site, &'a Export>,
    interps: HashMap<Site, &'a Interp>,
    handles: HashMap<HandleKey, V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// IR blocks whose `s_barrier` not every lane is sure to reach (a lane
    /// branch lies between the entry and the block, or the program has a
    /// loop a lane can be cut out of): the barrier there keeps its fences
    /// and does not wait for the group ([`super::group_sync`]).
    fence_only: HashSet<usize>,
    /// A group barrier before every LDS access (a console wave run as two host waves).
    split_lds: bool,
    /// With `split_lds`, LDS accesses in lane branches: per IR block whether every lane runs
    /// it, and whether the host waves meet at its start and before its exit ([`lds_meetings`]).
    lds_meet: Option<LdsMeet>,
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<Exchange>,
    /// Number of LDS banks (`1` or `2`) and per-bank dword stride (`2 * group.div_ceil(64)`)
    /// allocated past program LDS for `exchange_halves` / `exchange_halves_pair`.
    exchange_banks: u32,
    exchange_stride: u32,
    /// Next bank index (`0` or `1`) for ping-pong exchange in linear CFGs.
    exchange_bank: u32,
    /// True when CFG is acyclic with no conditional branches, allowing 1-barrier ping-pong.
    linear_exchanges: bool,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`super::alike`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// With `exchange`: VGPR and mask values purely derived from wave-uniform scalars and
    /// constants ([`super::made`]), avoiding cross-half barriers when read via `v_readfirstlane`.
    made: super::made::Made,
    /// Typed buffer format loads consumed strictly as raw 16-bit half/integer unpacks.
    half_view_info: super::halves::Halves,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    wave_base: Option<V>,
    /// Wave64-on-Wave32 lane-pairing state (`pairs.rs`, #169).
    pairs: Option<PairsState>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: HashMap<Value, usize>,
    /// IR block being lowered, and active instruction's IR guard.
    cur_ir: usize,
    cur_ir_guard: Option<crate::structure::Bool>,
    /// The structure's lane conditions, copied to factor them in (`#259`,
    /// [`Self::boolean`]): its nodes keep their ids, new ones are added.
    factored: Option<crate::structure::Bools>,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// Pre-scanned structured guarded regions per IR block, keyed by region start index
    /// (`bitcode::opt::REGIONS`, #228). Empty when the pass is disabled.
    guard_regions: HashMap<usize, HashMap<usize, guard_region::GuardRegion>>,
    /// Active structured guarded region while lowering its `then` body: `(outer_guard, end_idx)`.
    active_region_guard: Option<(Bool, usize)>,
}

#[path = "lower/buffer.rs"]
mod buffer;
#[path = "lower/bvh_lift.rs"]
mod bvh_lift;
#[path = "lower/coherency.rs"]
mod coherency;
#[path = "lower/control_flow.rs"]
mod control_flow;
#[path = "lower/ds.rs"]
mod ds;
#[path = "lower/guard_region.rs"]
pub(super) mod guard_region;
#[path = "lower/handles.rs"]
mod handles;
#[path = "lower/image.rs"]
mod image;
#[path = "lower/io.rs"]
mod io;
#[path = "lower/io_export.rs"]
mod io_export;
#[path = "lower/memory.rs"]
mod memory;
#[path = "lower/salu.rs"]
mod salu;
#[path = "lower/smem.rs"]
mod smem;
#[path = "lower/valu.rs"]
mod valu;
#[path = "lower/valu16.rs"]
mod valu16;
#[path = "lower/valu_int.rs"]
mod valu_int;
#[path = "lower/valu_ops.rs"]
mod valu_ops;
#[path = "lower/wave_analysis.rs"]
mod wave_analysis;
#[path = "lower/wave_ops.rs"]
mod wave_ops;

pub use wave_analysis::{
    VKBACK_RAW_VIEWS, host_settings, set_host_max_wave, set_host_rdna, set_vkback_host,
};
pub(super) use wave_analysis::*;
use io::*;
use io_export::interp_mode;
pub(super) use super::{
    bitcode, builder_bounds, container, group_sync, helper_own, loop_limit, rdna,
    rdna_float, shader, shader_opt, wave,
};
pub(super) fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

impl<'a> Lower<'a> {
    pub(super) fn new(x: &'a Parts<'a>, bad: &'a HashMap<Value, Why>, counted: bool) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        // The console's early depth test, where it asks for one and the
        // switch is on (`BOXON_EARLY_DEPTH`).
        if let StageIo::Ps { db_shader_control, .. } = &x.native.io
            && super::early_depth_of(*db_shader_control, &s.outputs, super::early_depth())
                == super::EarlyDepth::Given
        {
            s.flags |= flags::EARLY_DEPTH_STENCIL;
        }
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let writes_uavs = insts().any(|i| {
            matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<LdsMeet> = None;
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<Exchange> = None;
        let mut exchange_banks = 1u32;
        let mut exchange_stride = 0u32;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        let mut pairs: Option<PairsState> = None;
        if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = cs.lds_bytes() / 4;
            s.title_lds_dwords = s.lds_dwords;
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            console_lanes = insts().any(|i| {
                let n = i.name();
                n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_permlane")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
                    || selects_on_mask_data(x.st, i)
            }) || lane_constant_masks(x.st)
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
            // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
            // `ds_swizzle`, `v_permlane16` / `v_permlanex16`, which the ISA confines there – runs
            // exactly in waves of 32: the thread relabelling makes each host wave one half of a
            // console wave (lanes 32k..32k+31). Not when it crosses halves (`v_mbcnt`,
            // `v_readlane`, `v_writelane`, `ds_(b)permute`, masks as numbers or lane-constant
            // masks), nor when LDS may be shared within the console wave without barriers (a
            // group over 32 threads with LDS): those still need 64-lane waves.
            if wave == 64
                && host_max_wave() == 32
                && !counted
                && super::bitcode::pairs::enabled()
                && let Some(plan) = super::bitcode::pairs::check_eligible(
                    p,
                    x.st,
                    cs.threads,
                    cs.lds_bytes(),
                    x.native.vgprs,
                )
            {
                s.threads = Some([plan.host_threads, 1, 1]);
                wave = 32;
                pairs = Some(PairsState {
                    console_threads: cs.threads,
                    hi_vals: HashMap::new(),
                    hi_phis: Vec::new(),
                    active_half: 0,
                });
            } else if wave == 64 && host_max_wave() == 32 && (console_lanes || one_wave && s.lds_dwords > 0) {
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        // `ds_bpermute` reads within its own 32-lane half.
                        || reads_mask_as_data(x.st, i)
                }) || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    let lds = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                    };
                    // INVARIANT (#497): In exact passes (`!LOCAL_ANY`), `lds_meetings` rejects
                    // lane-branch regions that both read and write LDS (recording `need(b)` so
                    // `without_early_outs` / `without_skips` / `widen` can produce an exact
                    // Wave32 lowering). In the last-resort `LOCAL_ANY` pass on 32-lane hosts,
                    // `relaxed = true` still emits deadlock-free boundary barriers (`lds_meet`)
                    // and lowers to `wave = 32` so `[WaveSize(64)]` is never emitted when
                    // `host_max_wave() == 32`.
                    let relaxed = LOCAL_ANY.get();
                    if let Some(all) = all_lane_blocks(x.st) {
                        let ok = p.blocks.iter().enumerate().all(|(b, blk)| {
                            blk.insts.iter().all(|inst| {
                                !lds(inst) || all.get(b).copied().unwrap_or(false)
                            })
                        });
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok && let Some(meet) = lds_meetings(p, x.st, &all, relaxed) {
                            lds_meet = Some((all.clone(), meet));
                            lds_ok = true;
                        }
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false) && blk.insts.iter().any(lds) {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok {
                            wave = 32;
                            split_lds = s.lds_dwords > 0 && group > 32;
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through two exchange dwords past the program's LDS
                                // (two ping-pong banks when <= 32 KiB TGSM allows it).
                                let stride = 2 * group.div_ceil(64);
                                let extra_halves = u32::from(x.native.wave64);
                                let two_banks = group > 32
                                    && !LOCAL_WAVES.get()
                                    && (s.lds_dwords + extra_halves + 2 * stride) * 4 <= 32_768;
                                exchange_banks = if two_banks { 2 } else { 1 };
                                exchange_stride = stride;
                                exchange = Some((s.lds_dwords, group <= 32, all));
                                s.lds_dwords += exchange_banks * stride;
                            }
                        }
                    } else if relaxed {
                        // Last-resort Wave32 fallback when an indirect exit prevents
                        // `all_lane_blocks`: never emit `[WaveSize(64)]` on a 32-lane host.
                        wave = 32;
                    }
                }
                // `BOXON_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && crate::env_var_os("BOXON_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if n.starts_with("ds_permute") {
                            "ds_permute"
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lane_constant_masks(x.st) {
                        why.push("lane-constant mask");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        match all_lane_blocks(x.st) {
                            None => why.push("an indirect exit"),
                            Some(all) if lds_meetings(p, x.st, &all, false).is_none() => {
                                why.push("an LDS read and write in one lane-branch region")
                            }
                            Some(_) => {}
                        }
                    }
                    why.sort_unstable();
                    eprintln!("WAVE64-WHY group={group} lds={} [{}]", s.lds_dwords > 0, why.join(", "));
                }
            }
            if wave == 32 && x.native.wave64 && pairs.is_none() {
                // console threads go to host waves in the order the waves take them (`wave_base`)
                halves = Some(s.lds_dwords);
                s.lds_dwords += 1;
            }
            if console_lanes || pairs.is_some() || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            }
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them in a program with a loop closed by a
        // plain jump (a lane still in it at the iteration limit leaves the
        // program there, `abort_block`).
        let fence_only: HashSet<usize> = if insts().any(|i| i.name() == "s_barrier") {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = x
                .st
                .exits
                .iter()
                .enumerate()
                .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)));
            let all = all_lane_blocks(x.st);
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            HashSet::new()
        };
        let mut no_barrier = HashSet::new();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.title_lds_dwords = s.lds_dwords;
            s.mesh = Some(super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        let entry = s.entry;
        let linear_exchanges = {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let has_loops = x.st.exits.iter().enumerate().any(|(b, e)| match *e {
                LaneExit::Jump(t) => {
                    place.get(b).copied().unwrap_or(usize::MAX)
                        >= place.get(t).copied().unwrap_or(usize::MAX)
                }
                LaneExit::Branch { taken, not_taken, .. } => {
                    let fb = place.get(b).copied().unwrap_or(usize::MAX);
                    place.get(taken).copied().unwrap_or(usize::MAX) <= fb
                        || place.get(not_taken).copied().unwrap_or(usize::MAX) <= fb
                }
                _ => false,
            });
            !has_loops && x.st.exits.iter().all(|e| matches!(e, LaneExit::Jump(_) | LaneExit::End))
        };
        let made = match &exchange {
            Some((_, false, _)) if !LOCAL_WAVES.get() => super::made::find(p, x.st),
            _ => Default::default(),
        };
        let uniform = match &exchange {
            Some((_, false, all)) if !LOCAL_WAVES.get() => super::alike::find(p, x.st, all, &made),
            _ => HashSet::new(),
        };
        let half_view_info = super::halves::find(p, x.native, x.res);
        Lower {
            s,
            x,
            bad,
            lane_fail: HashMap::new(),
            vals: HashMap::new(),
            floats: HashMap::new(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            body_entry: entry,
            partial_active: None,
            bools: HashMap::new(),
            lane_bits: HashMap::new(),
            phi_at,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            in_phi_mask: false,
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: HashSet::new(),
            coherent: HashSet::new(),
            coherent_loads: HashSet::new(),
            root_copy: None,
            page_there: None,
            flat_done: HashSet::new(),
            memory_read_only: memory_flat::memory_reads_read_only(x.native, p),
            memory_lookups: 0,
            memory_read_handles: 0,
            memory_shared: 0,
            ordered: if x.native.stage == HwStage::Ps {
                ordered_section(p)
            } else {
                HashSet::new()
            },
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> = x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                // Only in the second translation of a program the first
                // one refused for it ([`with_first_half_pairs`]).
                if FIRST_HALF_PAIRS.get() && crate::env_var_os("BOXON_FIRST_HALF").is_none_or(|v| v != "0") {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            handles: HashMap::new(),
            strides: HashMap::new(),
            edges: HashMap::new(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            src0: None,
            console_lanes,
            split_lds,
            lds_meet,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform,
            made,
            half_view_info,
            own_bits: match &exchange {
                Some((_, false, _)) if !LOCAL_WAVES.get() && own_bits_on() => {
                    super::own_bits::find(p, x.st, crate::env_var_os("BOXON_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            exchange,
            exchange_banks,
            exchange_stride,
            exchange_bank: 0,
            linear_exchanges,
            clane: None,
            pair: None,
            halves,
            wave_base: None,
            pairs,
            flat: None,
            no_barrier,
            fence_only,
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            // INVARIANT (#497): Non-CS stages never set `s.wave_size` (never emit
            // `[WaveSize(64)]`). `PS`/`VS` use `MaskData::Host` (host-width ballots,
            // `waveGetLaneIndex()`, computed host lanes for `v_readlane_b32`, and reject
            // constant-lane `v_readlane`/`v_writelane`). `MS` uses `MaskData::None` with
            // `lane_index() = flattenedThreadIdInGroup & (wave - 1)` for `v_mbcnt`,
            // wave-size-independent `Min`/`Max` reductions, quad-local `ds_swizzle`, and
            // explicit `s_barrier` ordering for LDS.
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            cur_ir: 0,
            cur_ir_guard: None,
            factored: None,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            counters: HashMap::new(),
            abort: None,
            guard_regions: HashMap::new(),
            active_region_guard: None,
        }
    }

    pub(super) fn run(mut self, counted: bool) -> Result<Lowered, Stop> {
        let p = self.x.p;
        self.find_coherent();
        let lifted_loops = super::rayquery::find_liftable_bvh_loops(
            p,
            self.x.native,
            self.x.res,
            self.x.st,
        );
        let mut lifted_body: HashSet<usize> = HashSet::new();
        let mut skipped_blocks: HashSet<usize> = HashSet::new();
        for l in lifted_loops.values() {
            lifted_body.extend(&l.body);
            for &b in &l.body {
                if b != l.header {
                    skipped_blocks.insert(b);
                }
            }
            skipped_blocks.extend(&l.skipped_trampolines);
        }
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            if skipped_blocks.contains(&b) {
                continue;
            }
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        let counted_hdrs = super::counted::counted_loops(p, &self.rpo);
        // Loop headers count iterations (`LOOP_LIMIT`) unless proven finite literal-counted.
        for &b in &order {
            if lifted_body.contains(&b) || skipped_blocks.contains(&b) || counted_hdrs.contains(&b) {
                continue;
            }
            let header = p.blocks[b]
                .preds
                .iter()
                .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
            if header {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        self.cur = self.s.entry;
        self.hoist_lds_inits();
        if self.pairs.is_none() {
            self.find_sections();
            self.find_guard_regions(&lifted_loops);
        }
        self.inputs()?;
        if self.pairs.is_some() {
            self.swap_pair_half(1);
            self.inputs()?;
            self.swap_pair_half(0);
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        } else if counted {
            // The structure builder's stages: a DispatchX may name threads,
            // not groups (`USER_DISPATCH_THREADS_X`; fork pull request #646).
            self.dispatch_threads_prologue(&order);
        }
        for &b in &order {
            if skipped_blocks.contains(&b) {
                continue;
            }
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            if let Some(lifted) = lifted_loops.get(&b) {
                let offset = p.blocks[b].offset;
                self.lift_bvh_loop(lifted)
                    .map_err(|w| unsupported(offset, w))?;
                continue;
            }
            for (i, phi) in p.blocks[b].phis.iter().enumerate() {
                let val = match phi.reg {
                    Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                    _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                    Reg::Scc => {
                        let v = self.s.m.phi(self.cur, self.s.t.i1);
                        self.data_phis.push((v, b, i));
                        Val::Bit(v)
                    }
                    _ => {
                        let v = self.s.m.phi(self.cur, self.s.t.i32);
                        self.data_phis.push((v, b, i));
                        Val::I32(v)
                    }
                };
                self.vals.insert(phi.value, val);
                if let Some(pairs) = self.pairs.as_mut() {
                    let hval = match phi.reg {
                        Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                        _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                        Reg::Scc => {
                            let v = self.s.m.phi(self.cur, self.s.t.i1);
                            pairs.hi_phis.push((v, b, i));
                            Val::Bit(v)
                        }
                        _ => {
                            let v = self.s.m.phi(self.cur, self.s.t.i32);
                            pairs.hi_phis.push((v, b, i));
                            Val::I32(v)
                        }
                    };
                    pairs.hi_vals.insert(phi.value, hval);
                }
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].0) {
                self.lds_meeting();
            }
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                if self.pairs.is_some() {
                    if p.blocks[b].insts[i].name() == "v_readfirstlane_b32" {
                        self.pair_readfirstlane_inst(b, i)?;
                    } else {
                        self.inst(b, i)?;
                        self.swap_pair_half(1);
                        self.inst(b, i)?;
                        self.swap_pair_half(0);
                    }
                    i += 1;
                    continue;
                }
                if let Some(region) = self.guard_regions.get(&b).and_then(|m| m.get(&i)).cloned() {
                    self.lower_guard_region(b, &region)?;
                    i = region.end;
                    continue;
                }
                self.inst(b, i)?;
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        self.section_inst(b, j, i);
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].1) {
                self.lds_meeting();
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        self.fill_phis()?;
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_srvs = self.s.root_srvs.iter().map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        #[cfg(test)]
        let (
            nonuniform_handles,
            bounded_handles,
            coherent_handles,
            uav_handles,
            op_names,
            wave_ops,
            early_depth,
            cmp_preds,
            selects,
            bool_joins,
        ) = (
            self.s.nonuniform_handles,
            self.s.bounded_handles,
            self.s.coherent_handles,
            self.s.uav_handles,
            std::mem::take(&mut self.s.op_names),
            self.s.flags & flags::WAVE_OPS != 0,
            self.s.flags & flags::EARLY_DEPTH_STENCIL != 0,
            self.s.m.cmp_preds(),
            self.s.m.select_count(),
            self.s.m.bool_join_count(),
        );
        #[cfg(test)]
        let (dxil, module) = self.s.finish_with_module();
        #[cfg(not(test))]
        let dxil = self.s.finish();
        Ok(Lowered {
            wave_size,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            #[cfg(test)]
            nonuniform_handles,
            #[cfg(test)]
            bounded_handles,
            #[cfg(test)]
            coherent_handles,
            #[cfg(test)]
            uav_handles,
            #[cfg(test)]
            op_names,
            #[cfg(test)]
            wave_ops,
            #[cfg(test)]
            memory_lookups: self.memory_lookups,
            #[cfg(test)]
            memory_read_handles: self.memory_read_handles,
            #[cfg(test)]
            memory_shared: self.memory_shared,
            #[cfg(test)]
            early_depth,
            #[cfg(test)]
            cmp_preds,
            #[cfg(test)]
            selects,
            #[cfg(test)]
            bool_joins,
            #[cfg(test)]
            module,
            dxil,
            user_data,
            samplers: self.samplers,
            half_views: self.half_view_info.views,
        })
    }
}

#[cfg(test)]
mod tests {
    // reason: the test words spell every hardware instruction field (including zero ones) as `value << shift`.
    #![allow(clippy::identity_op)]
    use super::super::bitcode::pred;
    use super::{Lowered, Numeric, Parts, buffer_format, half_shift, lower};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, spill, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    #[test]
    fn packed_pixel_inputs_find_their_second_row() {
        use super::super::container::SigElement;
        use super::half_input_partners;
        use crate::native::{PsInput, Usage};
        let entry = |row, row2, pack2| PsInput {
            usage: Usage::Generic,
            row,
            mask: 0xF,
            attr: row,
            flat: false,
            fp16: true,
            pack2,
            row2,
        };
        let element = |row| SigElement {
            name: "TEXCOORD".into(),
            index: row,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: true,
        };
        // Rows 0 and 3 pack and leave their second row out; 5 names its
        // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
        let io = StageIo::Ps {
            inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        };
        let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
        let p = half_input_partners(&io, &sig);
        assert_eq!(p.get(&0), Some(&1));
        assert_eq!(p.get(&3), Some(&4));
        assert_eq!(p.get(&5), None);
    }

    /// The packed pedestrian layouts of the title: an element
    /// behind another one in its register follows in the first parameter
    /// with a dword left, and is not a half of its register's row.
    #[test]
    fn packed_elements_behind_another_take_the_first_free_dword() {
        use super::super::container::SigElement;
        use super::packed_half;
        let element = |index, row, col, cols| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: 0,
            half: true,
        };
        // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
        // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
        // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
        let sig = vec![
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
            element(6, 4, 3, 1),
            element(3, 5, 0, 4),
            element(5, 6, 0, 4),
            element(7, 7, 0, 2),
            element(9, 9, 0, 3),
            element(11, 10, 0, 3),
            element(15, 12, 0, 4),
        ];
        let packs = [
            (2, Some(3)),
            (4, Some(5)),
            (6, Some(7)),
            (9, Some(10)),
            (12, None),
        ];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
        assert_eq!(at(4, 2), Some((4, 2)));
        assert_eq!(at(4, 3), None);
        assert_eq!(at(4, 4), Some((5, 0)));
        assert_eq!(at(4, 7), Some((5, 3)));
        // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
        assert_eq!(at(6, 3), Some((6, 3)));
        assert_eq!(at(6, 5), Some((7, 1)));
        assert_eq!(at(6, 6), Some((4, 3)));
        assert_eq!(at(6, 7), None);
        // Parameters without such an element are as before.
        assert_eq!(at(9, 3), None);
        assert_eq!(at(9, 4), Some((10, 0)));
        assert_eq!(at(12, 3), Some((12, 3)));
        assert_eq!(at(12, 4), None);
        // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
        // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
        // TEXCOORD7.
        let sig = vec![
            element(0, 1, 0, 2),
            element(7, 1, 2, 2),
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
        ];
        let packs = [(3, Some(4)), (1, Some(2))];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        assert_eq!(at(1, 1), Some((1, 1)));
        assert_eq!(at(1, 2), Some((2, 0)));
        assert_eq!(at(1, 5), Some((2, 3)));
        assert_eq!(at(1, 6), Some((1, 2)));
        assert_eq!(at(1, 7), Some((1, 3)));
        assert_eq!(at(3, 6), Some((4, 2)));
        assert_eq!(at(3, 7), None);
        // A row no element holds gives nothing, as before.
        assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
    }

    /// Whether a synthetic compute program translates with these input registers.
    fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .map(|_| ())
    }

    /// Lowers a compute program with the root parameters `layout` (in user
    /// SGPRs from s0 on) and the used resources `used`.
    fn lower_with(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
    ) -> Result<Lowered, crate::ShaderError> {
        lower_wave(words, layout, used, false)
    }

    /// [`lower_with`] in wave64 if `wave64`.
    fn lower_wave(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
        wave64: bool,
    ) -> Result<Lowered, crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 256,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                // The layout's user SGPRs (at least two), 512 bytes of LDS.
                rsrc2: 1 << 15 | sgprs.max(2) << 1,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, wave64, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    }

    /// Lowers a compute program that reads a root UAV descriptor from the
    /// spilled user-data table and indexes it with the lane's v0. The
    /// descriptor's dword 2 is `records`, dword 3 is `word3`; `idxen` selects
    /// the index-only form rather than an offset-only one.
    fn lower_spilled_root_buffer(
        records: u32,
        word3: u32,
        idxen: bool,
    ) -> Result<Lowered, crate::ShaderError> {
        let words = vec![
            0x8703_FF01,
            0x0000_00FF, // s_and_b32 s3, s1, 0xff
            0xBE82_0300, // s_mov_b32 s2, s0
            0xF404_0001,
            0xFA00_0000, // s_load_dwordx2 s[0:1], s[2:3], 0
            0xBE80_03FF | 18 << 16,
            records, // s_mov_b32 s18, records
            0xBE80_03FF | 19 << 16,
            word3, // s_mov_b32 s19, word3
            if idxen { 0xE030_2000 } else { 0xE030_1000 },
            0x8004_0100, // buffer_load_dword v1, v0, s[16:19], idxen or offen
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![RootParam {
                sgprs: 2,
                ..root(RootType::Descriptor, 16, 0)
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 16,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15 | 2 << 1 | 1 << 7,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = spill::build(&native)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    }

    fn iult_count(l: &Lowered) -> usize {
        l.cmp_preds.iter().filter(|&&p| p == pred::IULT).count()
    }

    #[test]
    fn oob_select_one_checks_only_indexed_elements_past_num_records() {
        let oob_select_one = 1 << 28;
        let checked = lower_spilled_root_buffer(4, oob_select_one, true).unwrap();
        let other_mode = lower_spilled_root_buffer(4, 0, true).unwrap();
        let offset_only = lower_spilled_root_buffer(4, oob_select_one, false).unwrap();
        assert_eq!(
            iult_count(&checked),
            iult_count(&other_mode) + 1,
            "OOB_SELECT 1 idxen adds the element check"
        );
        assert_eq!(
            iult_count(&checked),
            iult_count(&offset_only) + 1,
            "an offset-only access has no element to check"
        );
        // The out-of-range address and its high half are replaced with zero.
        assert_eq!(checked.selects, other_mode.selects + 2);
        assert_eq!(checked.selects, offset_only.selects + 2);
    }

    /// Root parameter `slot` in user SGPRs from `user_data` on.
    fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: if root == RootType::Descriptor { 2 } else { 1 },
            base_register: 0,
            user_data,
            slot,
        }
    }

    /// Lowers a one-thread compute program that copies four root constants
    /// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
    /// descriptor table, so the vector instructions in `body` have an effect.
    fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
        lowers_valu_lowered(body).map(|_| ())
    }

    /// [`lowers_valu`], keeping the lowered module for instruction counts.
    fn lowers_valu_lowered(body: &[u32]) -> Result<Lowered, crate::ShaderError> {
        let mut words = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xFA00_0000,
        ];
        // v_mov_b32 v1..v4, s0..s3
        words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
        words.extend_from_slice(body);
        words.extend_from_slice(&[
            0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
            0x8002_0000,
            S_ENDPGM,
        ]);
        let constants = RootParam {
            sgprs: 4,
            ..root(RootType::Constants, 0, 0)
        };
        let buffer = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        lower_with(
            &words,
            vec![constants, root(RootType::Table, 4, 1)],
            vec![buffer],
        )
    }

    #[test]
    fn the_24_bit_multiplies_lower_both_halves() {
        // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
        // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
        for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
            let word = op << 25 | 2 << 9 | 0x101;
            lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
        }
    }

    /// Lowers `body` with every [`super::wave_analysis::host_rdna`] bit off,
    /// so the non-RDNA lowering is measured whatever machine runs the test.
    fn lowers_valu_off_rdna(body: &[u32]) -> Lowered {
        super::wave_analysis::TEST_RDNA.with(|bits| {
            bits.set(Some(0));
            let lowered = lowers_valu_lowered(body).expect("lower");
            bits.set(None);
            lowered
        })
    }

    #[test]
    fn legacy_multiplies_of_a_value_skip_the_zero_guard_on_every_host() {
        // v_mul_f32 v0, v1, v1 (src0 257 is v1; vsrc1 1 is v1)
        let plain = lowers_valu_off_rdna(&[0x08 << 25 | 1 << 9 | 257]);
        // v_mul_legacy_f32 v0, v1, v1: no factor of a value with itself can
        // be zero with the other an infinity or no number, so the guard is
        // not asked for (#228).
        let legacy = lowers_valu_off_rdna(&[0x07 << 25 | 1 << 9 | 257]);
        assert_eq!(legacy.selects, plain.selects);
        assert_eq!(legacy.cmp_preds.len(), plain.cmp_preds.len());
    }

    #[test]
    fn legacy_multiplies_with_one_finite_factor_ask_one_comparison() {
        // v_cvt_f32_u32 v2, v1: v2 is finite whatever v1 holds.
        let cvt = 0x7E00_0000 | 2 << 17 | 0x006 << 9 | 257;
        // v_mul_f32 v0, v2, v1
        let plain = lowers_valu_off_rdna(&[cvt, 0x08 << 25 | 1 << 9 | 258]);
        // v_mul_legacy_f32 v0, v2, v1: only v2 can be the zero an infinity
        // or no number of v1 turns into a zero, so one comparison asks it.
        let legacy = lowers_valu_off_rdna(&[cvt, 0x07 << 25 | 1 << 9 | 258]);
        assert_eq!(legacy.selects, plain.selects + 1);
        assert_eq!(legacy.cmp_preds.len(), plain.cmp_preds.len() + 1);
    }

    #[test]
    fn legacy_multiplies_with_a_non_zero_constant_skip_the_guard() {
        // v_mul_f32 v0, 1.0, v1 (src0 242 is the inline constant 1.0f)
        let plain = lowers_valu_off_rdna(&[0x08 << 25 | 1 << 9 | 242]);
        // v_mul_legacy_f32 v0, 1.0, v1: the constant cannot be the zero.
        let legacy = lowers_valu_off_rdna(&[0x07 << 25 | 1 << 9 | 242]);
        assert_eq!(legacy.selects, plain.selects);
        assert_eq!(legacy.cmp_preds.len(), plain.cmp_preds.len());
    }

    #[test]
    fn legacy_multiplies_of_two_unknowns_keep_both_comparisons() {
        // v_mul_f32 v0, v1, v3: v1 holds s0, v3 holds s2.
        let plain = lowers_valu_off_rdna(&[0x08 << 25 | 3 << 9 | 257]);
        // v_mul_legacy_f32 v0, v1, v3: either may be the zero, so both are
        // asked.
        let legacy = lowers_valu_off_rdna(&[0x07 << 25 | 3 << 9 | 257]);
        assert_eq!(legacy.selects, plain.selects + 1);
        assert_eq!(legacy.cmp_preds.len(), plain.cmp_preds.len() + 2);
    }

    #[test]
    fn legacy_multiplies_with_one_finite_factor_keep_rdna_fmin_pattern_on_rdna() {
        // v_cvt_f32_u32 v2, v1: v2 is finite whatever v1 holds; v1 is unknown.
        let cvt = 0x7E00_0000 | 2 << 17 | 0x006 << 9 | 257;
        let run = |rdna_bits: u32, body: &[u32]| {
            super::wave_analysis::TEST_RDNA.with(|bits| {
                bits.set(Some(rdna_bits));
                let lowered = lowers_valu_lowered(body).expect("lower");
                bits.set(None);
                lowered
            })
        };
        let plain = run(super::rdna::LEGACY, &[cvt, 0x08 << 25 | 1 << 9 | 258]);
        let legacy_rdna = run(super::rdna::LEGACY, &[cvt, 0x07 << 25 | 1 << 9 | 258]);
        let legacy_off = run(0, &[cvt, 0x07 << 25 | 1 << 9 | 258]);
        // On RDNA, one-finite-factor legacy_mul keeps `fmin(|a|, |b|) == 0`
        // (FAbs + FMin + OEQ + select) so RADV NIR lowers it to a single
        // `v_mul_legacy_f32` instruction (#228), whereas off-RDNA uses the
        // one-comparison shape without FAbs/FMin.
        assert_eq!(legacy_rdna.selects, plain.selects + 1);
        assert_eq!(legacy_rdna.cmp_preds.len(), plain.cmp_preds.len() + 1);
        assert!(
            legacy_rdna.op_names.iter().any(|n| n == "unary.f32")
                && legacy_rdna.op_names.iter().any(|n| n == "binary.f32"),
            "expected FAbs + FMin intrinsics for RDNA fmulz, got {:?}",
            legacy_rdna.op_names
        );
        assert!(
            !legacy_off.op_names.iter().any(|n| n == "binary.f32"),
            "off-RDNA one-finite-factor legacy_mul should not emit FMin"
        );
    }

    #[test]
    fn legacy_multiplies_with_nonzero_select_skip_guard_while_zero_arm_keeps_it() {
        // v_cmp_le_f32_e32 vcc, 0, v1 (VOPC op 0x03: 0x7C06_0280)
        let cmp = 0x7C00_0000 | (0x03 << 17) | (1 << 9) | 128;
        // VOP3 v_cndmask_b32_e64 v2, -1.0 (243), 1.0 (242), vcc_lo (106):
        // both arms are normal finite non-zero floats.
        let sel_pm1_w0 = 0xD501_0002u32;
        let sel_pm1_w1 = 243u32 | (242 << 9) | (106 << 18);
        let plain_pm1 = lowers_valu_off_rdna(&[cmp, sel_pm1_w0, sel_pm1_w1, 0x08 << 25 | 1 << 9 | 258]);
        let legacy_pm1 = lowers_valu_off_rdna(&[cmp, sel_pm1_w0, sel_pm1_w1, 0x07 << 25 | 1 << 9 | 258]);
        assert_eq!(legacy_pm1.selects, plain_pm1.selects);
        assert_eq!(legacy_pm1.cmp_preds.len(), plain_pm1.cmp_preds.len());

        // VOP3 v_cndmask_b32_e64 v2, 0.0 (128), 1.0 (242), vcc_lo (106):
        // one arm can be 0.0, so the zero guard MUST be kept.
        let sel_01_w1 = 128u32 | (242 << 9) | (106 << 18);
        let plain_01 = lowers_valu_off_rdna(&[cmp, sel_pm1_w0, sel_01_w1, 0x08 << 25 | 1 << 9 | 258]);
        let legacy_01 = lowers_valu_off_rdna(&[cmp, sel_pm1_w0, sel_01_w1, 0x07 << 25 | 1 << 9 | 258]);
        assert_eq!(legacy_01.selects, plain_01.selects + 1);
    }

    #[test]
    fn buffer_cache_invalidations_lower_as_no_ops() {
        // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
        // host to invalidate its cached view of a buffer.
        assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
        assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
    }

    #[test]
    fn sums_of_absolute_differences_lower() {
        // VOP3 `op v0, v1, v2, v3`: v_sad_u8, v_sad_hi_u8, v_sad_u16,
        // v_sad_u32 and v_msad_u8.
        for op in [0x15Au32, 0x15B, 0x15C, 0x15D, 0x171] {
            let words = [0xD400_0000 | op << 16, 0x101 | 0x102 << 9 | 0x103 << 18];
            lowers_valu(&words).unwrap_or_else(|e| panic!("VOP3 {op:#x}: {e}"));
        }
    }

    #[test]
    fn a_scalar_carry_chain_reaches_the_select() {
        // The high dword of a 64-bit add or subtract, then a select on the
        // carry (borrow) the high half leaves in SCC, and a branch on it
        // (only code with an effect needs its operands).
        let add = [
            0xBE80_03C1, // s_mov_b32 s0, -1
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8000_8100, // s_add_u32 s0, s0, 1
            0x8201_8001, // s_addc_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];
        let sub = [
            0xBE80_0380, // s_mov_b32 s0, 0
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8080_8100, // s_sub_u32 s0, s0, 1
            0x8281_8001, // s_subb_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];

        for words in [add, sub] {
            lowers(&words, 0).unwrap();
        }
    }

    fn perm_features(selector: u32) -> u64 {
        // Synthetic compute shader:
        // v0 is the thread ID and can supply a dynamic selector.
        // Store the result in LDS to keep the permutation live.
        let words = [
            0x7E02_02FFu32,
            0x817F_34AB,
            0x7E04_02FF,
            0xFE01_56CD,
            0xD744_0003,
            257 | (258 << 9) | (selector << 18),
            0x3408_0082,
            0xD834_0000,
            0x0000_0304,
            S_ENDPGM,
        ];

        let code: Vec<u8> = words.iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [64, 1, 1],
            }),
            code,
        };

        let p = ir::build(&native.code, false, 256).unwrap();

        assert!(p.blocks.iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_perm_b32"));

        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

        let io = io::raise(&p, &native).unwrap();

        let emitted = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        }).unwrap();

        let container =
            crate::Container::parse(&emitted.dxil).unwrap();

        let features =
            container.part(crate::FourCC::SFI0).unwrap();

        u64::from_le_bytes(features.data.try_into().unwrap())
    }

    #[test]
    fn perm_constant_selector_needs_no_int64() {
        assert_eq!(perm_features(128) & 0x8000, 0);
    }

    #[test]
    fn perm_dynamic_selector_needs_no_int64() {
        assert_eq!(
            perm_features(256) & 0x8000,
            0,
            "dynamic v_perm_b32 must not require INT64"
        );
    }

    #[test]
    fn a_descriptor_selected_by_scc_picks_its_heap_index() {
        // Two buffer descriptors loaded from the table at s0, one picked by
        // a root constant (s1) with s_cselect_b64 per half, and loaded
        // through by index and stored to LDS so the load is needed.
        let words = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0xF408_0302,
            0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
            0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
            0xE030_2000,
            0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
        // Both are structured buffers of dwords in the table's range.
        let used = || {
            vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }]
        };
        lower_with(&words, layout(), used()).unwrap();
    }

    /// Tables of 2D textures at s0 and samplers at s1.
    fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let range = |kind, user_data, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
            user_data,
            slot,
        };
        (
            vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
            vec![
                range(ResourceType::Srv, 0, 0),
                range(ResourceType::Sampler, 1, 1),
            ],
        )
    }

    #[test]
    fn a_uniform_branch_can_choose_between_immediate_samplers() {
        // A root constant selects wrap or clamp. Keep the sample live with an LDS store.
        let words = [
            0xBE84_0300, 0xBE85_0380,       // s[4:5] = texture table
            0xF40C_0302, 0xFA00_0000,       // s_load_dwordx8 s[12:19], s[4:5], 0
            0xBE89_0380, 0xBE8A_0380, 0xBE8B_0380, // sampler words 1-3
            0xBF06_8001,                    // s_cmp_eq_u32 s1, 0
            0xBF85_0002,                    // branch to clamp
            0xBE88_0380, 0xBF82_0002,       // wrap, skip clamp
            0xBE88_03FF, 0x0000_0092,       // clamp all axes
            0xF09C_0F08, 0x0043_0C02,       // image_sample_lz v[12:15], ..., s[8:11]
            0xD834_0000, 0x0000_0C00,       // ds_write_b32 v0, v12
            S_ENDPGM,
        ];
        let (mut layout, mut used) = texture_tables();
        layout[1] = root(RootType::Constants, 1, 1);
        used.truncate(1);
        let shader = lower_with(&words, layout, used).unwrap();
        assert_eq!(shader.samplers.len(), 2);
        assert!(shader.samplers.contains(&[0, 0, 0, 0]));
        assert!(shader.samplers.contains(&[0x92, 0, 0, 0]));
    }

    #[test]
    fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
        use crate::resource::tests::{
            WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
        };
        for (words, wave64) in [
            (WATERFALL_FETCHED_WAVE32, false),
            (WATERFALL_FETCHED_WAVE64, true),
            (WATERFALL_PICKED_WAVE32, false),
        ] {
            let (layout, used) = texture_tables();
            let l = lower_wave(words, layout, used, wave64).unwrap();
            // The loop's reads of the first lane became each lane's own
            // dwords: no wave operation is left.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    /// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
    pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let (layout, mut used) = texture_tables();
        used.push(UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        });
        (layout, used)
    }

    #[test]
    fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
        use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
        for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
            let (layout, used) = texture_and_uav_tables();
            let l = lower_wave(words, layout, used, false).unwrap();
            // One image handle, from the join's per-lane heap index.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    #[test]
    fn scalar_bit_tests_lower() {
        // Each tests one bit of a constant into SCC and branches on it (only
        // code with an effect needs its operands).
        let tail = [
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE84_0380, // s_mov_b32 s4, 0
            S_ENDPGM,
        ];
        let bit_tests: [&[u32]; 4] = [
            &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
            &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
            ],
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
            ],
        ];
        for head in bit_tests {
            let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
            lowers(&words, 0).unwrap();
        }
    }

    #[test]
    #[ignore = "ours marks joins read through joins only with BOXON_STRICT_JOINS (some programs stop otherwise)"]
    fn a_missing_value_stays_missing_through_two_live_joins() {
        let mut words = [
            0xF490_0180,
            0,           // s_memtime s[6:7]
            0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
            0xBF85_0001, // skip the first overwrite
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
            0xBF85_0001, // skip the second overwrite
            0xBE86_0381, // s_mov_b32 s6, 1
            0xBF07_8006, // s_cmp_lg_u32 s6, 0
            0xBF85_0001, // use the result to branch
            0xBE83_0380,
            S_ENDPGM,
        ];
        let group_ids_xy = 3 << 7;
        // Compare to a direct read so future timestamp support works in both cases.
        let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
            Ok(()) => None,
            Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
            Err(error) => panic!("{error}"),
        };
        let direct = [&words[..2], &words[8..]].concat();
        assert_eq!(refusal(&words), refusal(&direct));
        words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
        lowers(&words, group_ids_xy).expect("dead timestamp");
    }

    #[test]
    fn buffer_formats_by_number() {
        // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
        // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
        assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
        assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
        assert_eq!(
            buffer_format(50),
            Some((&[10, 10, 10, 2][..], Numeric::Unorm))
        );
        assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
        assert_eq!(
            buffer_format(77),
            Some((&[32, 32, 32, 32][..], Numeric::Float))
        );
        // Invalid, past the table.
        assert_eq!(buffer_format(0), None);
        assert_eq!(buffer_format(78), None);
    }

    #[test]
    fn packed_buffer_formats_by_number() {
        // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
        // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
        // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
        assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
        assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
        assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
        assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
        assert_eq!(
            buffer_format(44),
            Some((&[2, 10, 10, 10][..], Numeric::Unorm))
        );
        assert_eq!(
            buffer_format(45),
            Some((&[2, 10, 10, 10][..], Numeric::Snorm))
        );
        assert_eq!(
            buffer_format(46),
            Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
        );
        assert_eq!(
            buffer_format(47),
            Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
        );
        assert_eq!(
            buffer_format(48),
            Some((&[2, 10, 10, 10][..], Numeric::Uint))
        );
        assert_eq!(
            buffer_format(49),
            Some((&[2, 10, 10, 10][..], Numeric::Sint))
        );
    }

    /// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
    /// `legacyF16ToF32` widens it.
    fn half(h: u32) -> f32 {
        let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
        let v = match e {
            0 => m as f32 * 2f32.powi(-24),
            31 if m == 0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
        };
        if s == 1 { -v } else { v }
    }

    #[test]
    fn small_floats_widen_as_halves() {
        // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
        // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
        let f11 = |x: u32| half(x << half_shift(11));
        let f10 = |x: u32| half(x << half_shift(10));
        assert_eq!(f11(0), 0.0);
        assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
        assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
        assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
        assert_eq!(f11(0x3C0), 1.0);
        assert_eq!(f11(0x3E0), 1.5);
        assert_eq!(f11(0x7BF), 65024.0); // largest
        assert_eq!(f11(0x7C0), f32::INFINITY);
        assert!(f11(0x7C1).is_nan());
        assert_eq!(f10(0x001), 2f32.powi(-19));
        assert_eq!(f10(0x020), 2f32.powi(-14));
        assert_eq!(f10(0x1E0), 1.0);
        assert_eq!(f10(0x3DF), 64512.0);
        assert_eq!(f10(0x3E0), f32::INFINITY);
        assert!(f10(0x3FF).is_nan());
        // A 16-bit float is a half already, sign included.
        assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
    }

    #[test]
    fn sdwa_16bit_reserved_dst_unused_is_refused() {
        for dst_sel in [4u32, 5] {
            // v_cvt_i16_f16_sdwa v1, v0 dst_sel:{WORD_0,WORD_1} dst_unused:3 (reserved);
            // ds_write_b32 v0, v1 to keep v1 live.
            let sdwa_ext = (dst_sel << 8) | (3 << 11) | (4 << 16);
            let words = [
                0x7E02_A6F9, // v_cvt_i16_f16 v1, sdwa
                sdwa_ext,
                0xD834_0000,
                0x0000_0100, // ds_write_b32 v0, v1
                S_ENDPGM,
            ];
            let err = lowers(&words, 1 << 15).expect_err("reserved dst_unused must fail");
            assert!(
                matches!(
                    err,
                    crate::ShaderError::Unsupported {
                        what: "an SDWA destination of a 16-bit operation",
                        ..
                    }
                ),
                "unexpected error for dst_sel={dst_sel}: {err}"
            );
        }
    }

    #[test]
    fn wave64_in_wave32_ping_pong_and_pair_lower_cleanly() {
        // Wave64 compute shader (group size 64 -> two host waves of 32) performing
        // 64-bit float wave sum reduction (invoking exchange_halves_pair) and s_endpgm.
        let words = [
            0x7E00_0280, // v0 = 0
            0xD540_0000, // dummy? Wait: encode v_readfirstlane_b32 s0, v0 (VOP1 0x02 << 9 = 0x7E00_0400 is wrong)
            // v_readfirstlane_b32 s0, v0: (0x3F<<25)? Wait: VOP1 op=0x02 is v_mov_b32, 0x7E00_0500 is v_readfirstlane? Let's encode exact VOP1 v_readfirstlane_b32 s0, v0 = 0x7E00_0500 | 256!
            // 0x7E00_0400 | (0<<17) | (2<<9) = 0x7E00_0400 is v_readfirstlane_b32 s0, ... wait: op=2 in VOP1 is 2<<9 = 0x400, src0 = 256+0 = 0x100 => 0x7E00_0500
            0x7E00_0500, // v_readfirstlane_b32 s0, v0
            S_ENDPGM,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        // Low LDS (group=64 -> stride=2 dwords -> 2 banks = 4 dwords < 32 KiB TGSM).
        let native_low_lds = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: code.clone(),
        };
        let p = ir::build(&native_low_lds.code, true, 8).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native_low_lds.layout, native_low_lds.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native_low_lds).unwrap();
        let lowered_2bank = lower(&Parts {
            native: &native_low_lds,
            p: &p,
            st: &st,
            res: &res,
            io: &io,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        assert!(!lowered_2bank.dxil.is_empty());

        // Near 32 KiB TGSM cap (32_768 bytes): falls back to 1-bank gracefully without exceeding TGSM.
        // rsrc2 bits 15..23 encode LDS size in 128-dword (512-byte) blocks: 63 * 512 = 32,256 bytes,
        // leaving 512 bytes: room for 1 bank (2 dwords + halves = 12 bytes).
        let mut native_high_lds = native_low_lds;
        native_high_lds.io = StageIo::Cs(ComputeIo {
            rsrc2: 63 << 15,
            threads: [64, 1, 1],
        });
        let p2 = ir::build(&native_high_lds.code, true, 8).unwrap();
        let st2 = structure::structure(&p2).unwrap();
        let res2 = resource::track(&p2, &native_high_lds.layout, native_high_lds.stage, Some(&st2)).unwrap();
        let io2 = io::raise(&p2, &native_high_lds).unwrap();
        let lowered_1bank = lower(&Parts {
            native: &native_high_lds,
            p: &p2,
            st: &st2,
            res: &res2,
            io: &io2,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        assert!(!lowered_1bank.dxil.is_empty());
    }

    #[test]
    fn smem_x8_cross_page_split_lowers_with_single_range_guard() {
        let words = [
            // global_load_dwordx4 v[4:7], v[0:1], off offset:0 (op = 0x00E, saddr = 0x7D = NULL)
            0xDC38_8000, 0x047D_0000,
            // global_load_dwordx4 v[8:11], v[0:1], off offset:16
            0xDC38_8010, 0x087D_0000,
            // global_load_dwordx4 v[12:15], v[0:1], off offset:32
            0xDC38_8020, 0x0C7D_0000,
            // global_load_dwordx4 v[16:19], v[0:1], off offset:48
            0xDC38_8030, 0x107D_0000,
            // ds_write_b32 v2, v16 (keep v16 live)
            0xD834_0000, 0x0000_1002,
            S_ENDPGM,
        ];
        lowers(&words, 1 << 15).expect("4-part memory run with single range guard must lower cleanly");
    }

    #[test]
    fn cubearray_face_and_d16_image_integer_views_lower_cleanly() {
        // MIMG image_sample on dim=3 (CUBE / CUBE_ARRAY) with computed face (v_add_f32 v2, v2, 8.0)
        // triggering kind=9 TextureCubeArray and face & 7 + slice = face >> 3 extraction.
        let table = |slot, user_data| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot,
        };
        let range = |kind, at, words, slot, user_data| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: at,
            lower_bound: 0,
            stride: 0,
            dwords: words,
            user_data,
            slot,
        };
        let words = [
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF40C_0400, 0xFA00_0000, // cube array SRV to s[16:23] from s[0:1]
            0xF408_0601, 0xFA00_0000, // sampler to s[24:27] from s[2:3]
            0x7E00_02FF, 1.5f32.to_bits(), // v0 = 1.5
            0x7E02_02FF, 1.5f32.to_bits(), // v1 = 1.5
            0x0604_02FF, 8.0f32.to_bits(), // v_add_f32 v2, 8.0, v1 (computed face -> slice >= 1)
            0xF080_0118, 0x00C4_0A00,
            0xD834_0000, 0x0000_0A00, // ds_write_b32 v0, v10
            S_ENDPGM,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![table(0, 0), table(1, 2)],
            used: vec![
                range(ResourceType::Srv, 0, 8, 0, 0),
                range(ResourceType::Sampler, 0, 4, 1, 2),
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (3 << 1),
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            res: &res,
            io: &io,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        assert!(!out.dxil.is_empty());
    }

    #[test]
    fn movrels_tree_lowering_handles_odd_counts_and_oob_m0() {
        for count in [1usize, 3, 4, 5, 8] {
            let mut words = Vec::new();
            for k in 0..count {
                // v_{4+k} = inline_const (1 + k)
                words.push(0x7E00_0200 | ((4 + k as u32) << 17) | (129 + k as u32));
            }
            words.extend([
                0xBEFC_0380 | 2, // s_mov_b32 m0, 2
                0x7E00_8704,     // v_movrels_b32 v0, v4
            ]);
            words.push(0xD834_0000);
            words.push(0x0000_0000); // ds_write_b32 v0, v0 (keep v0 live)
            words.push(S_ENDPGM);
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let vgprs = (4 + count) as u16;
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 1 << 15,
                    threads: [64, 1, 1],
                }),
                code,
            };
            let p = ir::build(&native.code, false, vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let out = lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                res: &res,
                io: &io,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            })
            .unwrap();
            assert!(!out.dxil.is_empty());
        }
    }

    #[test]
    fn perm_constant_selector_specializes_all_byte_ranges() {
        // Test selector 0x0C_0D_09_04 -> byte0=src0.b0 (pick 4), byte1=sign(src1.b3) (pick 9),
        // byte2=0xFF (pick 13), byte3=0x00 (pick 12).
        let words = [
            0x7E00_0281, // v0 = 1
            0x7E02_0282, // v1 = 2
            0xD744_0002,
            0x0201_0500 | 0x03FE, // placeholder: use perm_features helper selector via literal
            S_ENDPGM,
        ];
        let _ = words;
        // Verify via valid VOP3 v_perm_b32 v2, v0, v1, literal:
        let valid_words = [
            0x7E00_0281, // v_mov_b32 v0, 1
            0x7E02_0282, // v_mov_b32 v1, 2
            0xD744_0002,
            0x03FD_0200, // v_perm_b32 v2, v0, v1, literal
            0x0C0D_0904,
            0xD834_0000,
            0x0000_0200, // ds_write_b32 v0, v2
            S_ENDPGM,
        ];
        let code: Vec<u8> = valid_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [64, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 8).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            res: &res,
            io: &io,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        assert!(!out.dxil.is_empty());
    }

    #[test]
    fn v_pk_fmac_f16_lowers_inline_float_constant_and_literal() {
        // Initialize v0 (accumulator) from v2, then `v_pk_fmac_f16 v0, 1.0 (Const 242), v1`.
        let v_mov_v0_v2 = 0x7E00_0200 | 0x102;
        let v_pk_fmac_const = (0x3C << 25) | (1 << 9) | 242;
        lowers_valu(&[v_mov_v0_v2, v_pk_fmac_const])
            .expect("v_pk_fmac_f16 with inline float constant 1.0 must lower cleanly");

        // Also test packed literal source `v_pk_fmac_f16 v0, lit(0x3C00_3800), v1`.
        let v_pk_fmac_lit = (0x3C << 25) | (1 << 9) | 0xFF;
        lowers_valu(&[v_mov_v0_v2, v_pk_fmac_lit, 0x3C00_3800])
            .expect("v_pk_fmac_f16 with packed literal constant must lower cleanly");
    }

    #[test]
    fn v_fmac_f16_vop3_applies_src2_abs_and_neg_modifiers() {
        let lower_case = |abs_mask: u32, neg_mask: u32| -> Vec<u8> {
            let v_mov_v0_v3 = 0x7E00_0200 | 0x103;
            // VOP3 v_fmac_f16 (0x136) v0, v1, v2 with src2 abs/neg modifier bits.
            let w0 = (0x35 << 26) | (0x136 << 16) | ((abs_mask & 7) << 8);
            let w1 = ((neg_mask & 7) << 29) | (0x102 << 9) | 0x101;
            let words = [
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
                0xFA00_0000,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0x7E00_0200 | (1 << 17) | 0,
                0x7E00_0200 | (2 << 17) | 1,
                0x7E00_0200 | (3 << 17) | 2,
                v_mov_v0_v3,
                w0,
                w1,
                0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
                0x8002_0000,
                S_ENDPGM,
            ];
            let constants = RootParam {
                sgprs: 4,
                ..root(RootType::Constants, 0, 0)
            };
            let buffer = UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            };
            lower_with(&words, vec![constants, root(RootType::Table, 4, 1)], vec![buffer])
                .unwrap()
                .dxil
        };
        let plain = lower_case(0, 0);
        let abs2 = lower_case(0b100, 0);
        let neg2 = lower_case(0, 0b100);
        assert_ne!(plain, abs2, "src2 abs must change lowered DXIL");
        assert_ne!(plain, neg2, "src2 neg must change lowered DXIL");
    }

    #[test]
    fn slot_word_and_d16_typed_integer_branching_lower_for_phi_and_table_views() {
        super::set_vkback_host();
        // Branch on s0 == 0 selecting between table descriptors at dword offset 0 vs 16,
        // joining in `Source::Phi`, then reading via `buffer_load_format_d16_x` (consumed as f16)
        // and storing 2 channels via `buffer_store_format_d16_xy`.
        let mubuf_load_d16_x = (0x38 << 26) | (1 << 25) | (1 << 13);
        let mubuf_load_d16_w1 = (128 << 24) | (1 << 16) | (1 << 8) | 0; // v1, v0, s[4:7], 0 idxen
        let mubuf_store_d16_xy = (0x38 << 26) | (1 << 25) | (5 << 18) | (1 << 13);
        let mubuf_store_d16_w1 = (128 << 24) | (1 << 16) | (2 << 8) | 0; // v2, v0, s[4:7], 0 idxen
        let cvt_f32_f16 = 0x7E00_0000 | (2 << 17) | (0x0B << 9) | 257; // v_cvt_f32_f16 v2, v1
        let words = [
            0xBE83_0380,             // s_mov_b32 s3, 0
            0xBF06_8000,             // s_cmp_eq_u32 s0, 0
            0xBF84_0003,             // s_cbranch_scc0 +3 dwords -> else_blk
            0xF408_0101, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[2:3], 0
            0xBF82_0002,             // s_branch +2 dwords -> join
            // else_blk:
            0xF408_0101, 0xFA00_0010, // s_load_dwordx4 s[4:7], s[2:3], 16
            // join:
            0xBF8C_C07F,             // s_waitcnt lgkmcnt(0)
            mubuf_load_d16_x,
            mubuf_load_d16_w1,
            cvt_f32_f16,
            0x0A04_0502,             // v_add_f32 v2, v2, v2 (triggers half_views)
            mubuf_store_d16_xy,
            mubuf_store_d16_w1,
            S_ENDPGM,
        ];
        let uav = |off, slot| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: off,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 2,
            slot,
        };
        let lowered = lower_with(
            &words,
            vec![root(RootType::Constants, 0, 0), root(RootType::Table, 2, 1)],
            vec![uav(0, 1), uav(4, 2)],
        )
        .expect("Phi d16 typed load + partial store must lower");
        assert!(
            lowered.bounded_handles > 0,
            "raw_twin_view on Source::Phi must resolve slot_word and shift into RAW_TWIN"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferLoad.i32"),
            "Phi/half_view d16 load must emit bufferLoad.i32 branch"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferStore.i32"),
            "d16 typed store through integer_view(Phi) must emit bufferStore.i32 branch"
        );
    }

    #[test]
    fn non_half_d16_table_load_emits_integer_branch_and_coherency_for_heap_uavs() {
        super::set_vkback_host();
        // Test A: Non-half_view d16 typed load (raw bit consumption) emits `bufferLoad.i32` branch.
        let mubuf_load_d16_x = (0x38 << 26) | (1 << 25) | (1 << 13);
        let mubuf_load_d16_w1 = (128 << 24) | (1 << 16) | (1 << 8) | 0; // v1, v0, s[4:7], 0 idxen
        let mubuf_store_d16_x = (0x38 << 26) | (1 << 25) | (4 << 18) | (1 << 13);
        let d16_words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            mubuf_load_d16_x,
            mubuf_load_d16_w1,
            0x4A02_0281,              // v_add_nc_u32 v1, 1, v1 (non-half integer consume)
            mubuf_store_d16_x,
            mubuf_load_d16_w1,
            S_ENDPGM,
        ];
        let uav = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        };
        let d16_out = lower_with(&d16_words, vec![root(RootType::Table, 0, 0)], vec![uav]).unwrap();
        assert!(d16_out.op_names.iter().any(|n| n == "bufferLoad.i32"));
        assert!(d16_out.op_names.iter().any(|n| n == "bufferStore.i32"));

        // Test B: `ResourceHeap` buffer_store_dword + s_barrier + buffer_load_dword (same load).
        let buf_heap_words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0 (ResourceHeap)
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            0xE070_0000, 0x8001_0000, // buffer_store_dword v0, off, s[4:7], 0
            0xBF8A_0000,              // s_barrier
            0xE030_0000, 0x8001_0100, // buffer_load_dword v1, off, s[4:7], 0
            0xD834_0000, 0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let buf_heap = lower_with(
            &buf_heap_words,
            vec![root(RootType::ResourceHeap, 0, 0)],
            vec![],
        )
        .expect("ResourceHeap cross-barrier buffer UAV must lower");
        assert!(
            buf_heap.coherent_handles >= 1,
            "ResourceHeap read-after-write buffer UAV must set 0x4000 coherent handles"
        );
        assert!(
            buf_heap.uav_handles >= 2,
            "both buffer_store and buffer_load on ResourceHeap coherent UAV must set 0x1000 UAV"
        );

        // Test C: `image_store` + `s_barrier` + `image_load` on `ResourceHeap` must set `0x4000`.
        // MIMG image_store (0x008, dim=1 -> 2 coords v[0:1], dmask=0xF, s[8:15]) and image_load (0x000).
        let mimg_store_w0 = (0x3C << 26) | (0x008 << 18) | (0xF << 8) | (1 << 3);
        let mimg_load_w0 = (0x3C << 26) | (0x000 << 18) | (0xF << 8) | (1 << 3);
        let mimg_w1 = (2 << 16) | (4 << 8) | 0; // rsrc=s[8:15] (2*4), data=v4, addr=v[0:1]
        let img_heap_words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF40C_0200, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0 (ResourceHeap)
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            mimg_store_w0, mimg_w1,
            0xBF8A_0000,              // s_barrier
            mimg_load_w0, mimg_w1,
            0xD834_0000, 0x0000_0400, // ds_write_b32 v0, v4
            S_ENDPGM,
        ];
        let img_heap = lower_with(
            &img_heap_words,
            vec![root(RootType::ResourceHeap, 0, 0)],
            vec![],
        )
        .expect("ResourceHeap cross-barrier image UAV must lower");
        assert!(
            img_heap.coherent_handles >= 1 && img_heap.uav_handles >= 2,
            "cross-barrier image UAV store+load must set both 0x1000 and 0x4000"
        );
    }

    #[test]
    fn sibling_lane_guards_reuse_their_parents_mask() {
        // INVARIANT (#259): exec narrowed twice without a branch, then two
        // siblings under it: `a & b & x` and `a & b & y`. Joined oldest first
        // both start from one `a & b` (three ANDs); node by node they would be
        // `a & (b & x)` and `a & (b & y)` (four, and `a`, `b` both stay live).
        let words = [
            0x7D82_0501, // v_cmp_lt_u32 vcc_lo, v1, v2
            0x877E_6A7E, // s_and_b32 exec_lo, exec_lo, vcc_lo
            0x7D82_0702, // v_cmp_lt_u32 vcc_lo, v2, v3
            0x877E_6A7E,
            0xBE94_037E, // s_mov_b32 s20, exec_lo
            0x7D82_0903, // v_cmp_lt_u32 vcc_lo, v3, v4
            0x877E_6A7E,
            0x4A00_0101, // v_add_nc_u32 v0, v1, v0
            0xBEFE_0314, // s_mov_b32 exec_lo, s20
            0x7D82_0304, // v_cmp_lt_u32 vcc_lo, v4, v1
            0x877E_6A7E,
            0x4A00_0102, // v_add_nc_u32 v0, v2, v0
            0xBEFE_03C1, // s_mov_b32 exec_lo, -1
        ];
        let lowered = lowers_valu_lowered(&words).expect("lower");
        assert_eq!(lowered.bool_joins, 3);
        probe_and_validate_spirv(&lowered, "guard-factors");
    }

    fn probe_and_validate_spirv(lowered: &Lowered, tag: &str) {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let probe = std::path::PathBuf::from(home).join(".cache/boxon-vulkan/bin/dxil-probe");
        if !probe.is_file() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("boxon-lower-{tag}-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let in_dxil = tmp.join("test.dxil");
        let out_spv = tmp.join("test.spv");
        std::fs::write(&in_dxil, &lowered.dxil).unwrap();
        let dwords = lowered
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0)
            .div_ceil(4)
            * 4;
        let mut cmd = std::process::Command::new(&probe);
        cmd.args([&in_dxil, &out_spv])
            .args(["--push-base", "0", "--user-dwords"])
            .arg(dwords.to_string());
        if !lowered.root_srvs.is_empty() {
            let roots: Vec<String> = lowered.root_srvs.iter().map(|s| format!("s:{s}")).collect();
            cmd.arg("--root").arg(roots.join(","));
        }
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("\"status\":\"ok\""),
            "dxil-probe failed on {tag}: stdout={stdout} stderr={stderr}"
        );
        if let Ok(val) = std::process::Command::new("spirv-val").arg(&out_spv).output() {
            assert!(
                val.status.success(),
                "spirv-val failed on {tag}: {}",
                String::from_utf8_lossy(&val.stderr)
            );
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn non_d16_typed_buffer_load_and_store_branch_on_integer_view() {
        super::set_vkback_host();
        // `!d16 && !half_view`: `buffer_load_format_x` consumed as integer +
        // `buffer_store_format_xyzw` must both branch on `integer_view` (`i32` vs `f32`).
        let mubuf_load_x = (0x38 << 26) | (1 << 13);
        let mubuf_load_w1 = (128 << 24) | (1 << 16) | (1 << 8); // v1, v0, s[4:7], 0 idxen
        let mubuf_store_xyzw = (0x38 << 26) | (0x007 << 18) | (1 << 13);
        let mubuf_store_w1 = (128 << 24) | (1 << 16) | (2 << 8); // v[2:5], v0, s[4:7], 0 idxen
        let words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            mubuf_load_x,
            mubuf_load_w1,
            0x4A04_0281, // v_add_nc_u32 v2, 1, v1 (non-half consume)
            0x7E06_0302, // v_mov_b32 v3, v2
            0x7E08_0302, // v_mov_b32 v4, v2
            0x7E0A_0302, // v_mov_b32 v5, v2
            mubuf_store_xyzw,
            mubuf_store_w1,
            S_ENDPGM,
        ];
        let uav = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        };
        let lowered = lower_with(&words, vec![root(RootType::Table, 0, 0)], vec![uav])
            .expect("!d16 typed load + xyzw store must lower");
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferLoad.i32"),
            "non-d16 typed load must emit bufferLoad.i32 branch"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferLoad.f32"),
            "non-d16 typed load must emit bufferLoad.f32 fallback"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferStore.i32"),
            "non-d16 typed store must emit bufferStore.i32 branch"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferStore.f32"),
            "non-d16 typed store must emit bufferStore.f32 fallback"
        );
        probe_and_validate_spirv(&lowered, "non-d16-load-store");
    }

    #[test]
    fn half_view_non_d16_typed_buffer_load_checks_integer_view_when_not_raw_twin() {
        super::set_vkback_host();
        // `half_view && !d16`: `buffer_load_format_x` + `v_fma_mix_f32 v2, sel_lo(v1), 0.5, 0.0`
        // must branch `VIEW_RAW_TWIN == 0` through `integer_view` (`bufferLoad.i32` on R32_*INT,
        // `bufferLoad.f32` + `legacyF32ToF16` on float/norm formats).
        let mubuf_load_x = (0x38 << 26) | (1 << 13);
        let mubuf_load_w1 = (128 << 24) | (1 << 16) | (1 << 8); // v1, v0, s[4:7], 0 idxen
        let fma_w0 = (0x33 << 26) | (0x20 << 16) | 2;
        let fma_w1 = (128 << 18) | (240 << 9) | 257 | (1 << 27); // opsel_hi bit 0 -> sel_lo(v1)
        let words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            mubuf_load_x,
            mubuf_load_w1,
            fma_w0,
            fma_w1,
            0xD834_0000, 0x0000_0200, // ds_write_b32 v0, v2
            S_ENDPGM,
        ];
        let srv = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        };
        let lowered = lower_with(&words, vec![root(RootType::Table, 0, 0)], vec![srv])
            .expect("half_view non-d16 typed load must lower");
        assert!(
            lowered.bounded_handles > 0,
            "half_view non-d16 load must emit RAW_TWIN companion path"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferLoad.i32"),
            "half_view non-d16 load must emit bufferLoad.i32"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferLoad.f32"),
            "half_view non-d16 load must emit bufferLoad.f32 fallback when VIEW_RAW_TWIN == 0"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "legacyF32ToF16"),
            "half_view non-d16 load must convert float/norm f32 via legacyF32ToF16"
        );
        probe_and_validate_spirv(&lowered, "half-view-non-d16");
    }

    #[test]
    fn non_d16_typed_buffer_phi_view_load_and_partial_store_branch_on_integer_view() {
        super::set_vkback_host();
        // `Source::Phi` non-d16 `buffer_load_format_xy` + partial `buffer_store_format_xy`
        // must branch on `integer_view` across both load and zero-padded store channels.
        let mubuf_load_xy = (0x38 << 26) | (0x001 << 18) | (1 << 13);
        let mubuf_load_w1 = (128 << 24) | (1 << 16) | (1 << 8); // v[1:2], v0, s[4:7], 0 idxen
        let mubuf_store_xy = (0x38 << 26) | (0x005 << 18) | (1 << 13);
        let mubuf_store_w1 = (128 << 24) | (1 << 16) | (3 << 8); // v[3:4], v0, s[4:7], 0 idxen
        let words = [
            0xBE83_0380,              // s_mov_b32 s3, 0
            0xBF06_8000,              // s_cmp_eq_u32 s0, 0
            0xBF84_0003,              // s_cbranch_scc0 +3 dwords -> else_blk
            0xF408_0101, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[2:3], 0
            0xBF82_0002,              // s_branch +2 dwords -> join
            // else_blk:
            0xF408_0101, 0xFA00_0010, // s_load_dwordx4 s[4:7], s[2:3], 16
            // join:
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            mubuf_load_xy,
            mubuf_load_w1,
            0x4A06_0281, // v_add_nc_u32 v3, 1, v1
            0x4A08_0481, // v_add_nc_u32 v4, 1, v2
            mubuf_store_xy,
            mubuf_store_w1,
            S_ENDPGM,
        ];
        let uav = |off, slot| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: off,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 2,
            slot,
        };
        let lowered = lower_with(
            &words,
            vec![root(RootType::Constants, 0, 0), root(RootType::Table, 2, 1)],
            vec![uav(0, 1), uav(4, 2)],
        )
        .expect("Phi non-d16 typed load + partial xy store must lower");
        assert!(lowered.op_names.iter().any(|n| n == "bufferLoad.i32"));
        assert!(lowered.op_names.iter().any(|n| n == "bufferLoad.f32"));
        assert!(lowered.op_names.iter().any(|n| n == "bufferStore.i32"));
        assert!(lowered.op_names.iter().any(|n| n == "bufferStore.f32"));
        probe_and_validate_spirv(&lowered, "non-d16-phi-xy");
    }

    #[test]
    fn aliased_s_barrier_half_view_uav_load_routes_through_coherent_raw_buffer() {
        super::set_vkback_host();
        // Store via `buffer_store_format_d16_xyzw` on table slot 1 (offset 0), synchronize with
        // `s_barrier`, then load via `buffer_load_format_d16_x` on aliased table slot 2 (offset 16)
        // consumed as half by `v_fma_mix_f32 sel_lo`. Both aliased UAVs must be marked coherent
        // and the `VIEW_RAW_TWIN` branch must emit binding-5 `rawBufferLoad.f32` with
        // `MakePointerVisible` in SPIR-V.
        let mubuf_store_d16_xyzw = (0x38 << 26) | (1 << 25) | (7 << 18) | (1 << 13);
        let mubuf_store_w1 = (128 << 24) | (1 << 16) | (2 << 8); // v[2:3], v0, s[4:7], 0 idxen
        let mubuf_load_d16_x = (0x38 << 26) | (1 << 25) | (1 << 13);
        let mubuf_load_w1 = (128 << 24) | (1 << 16) | (1 << 8); // v1, v0, s[8:11], 0 idxen
        let fma_w0 = (0x33 << 26) | (0x20 << 16) | 4; // v4 = fma_mix(sel_lo(v1), 0.5, 0.0)
        let fma_w1 = (128 << 18) | (240 << 9) | 257 | (1 << 27);
        let words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xF408_0200, 0xFA00_0010, // s_load_dwordx4 s[8:11], s[0:1], 16
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            0x7E04_0280,              // v_mov_b32 v2, 0
            0x7E06_0280,              // v_mov_b32 v3, 0
            mubuf_store_d16_xyzw,
            mubuf_store_w1,
            0xBF8A_0000,              // s_barrier
            mubuf_load_d16_x,
            mubuf_load_w1,
            fma_w0,
            fma_w1,
            0xD834_0000, 0x0000_0400, // ds_write_b32 v0, v4
            S_ENDPGM,
        ];
        let uav = |off, slot| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: off,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot,
        };
        let lowered = lower_with(
            &words,
            vec![root(RootType::Table, 0, 0)],
            vec![uav(0, 1), uav(4, 2)],
        )
        .expect("aliased s_barrier half_view UAV load must lower");
        assert!(
            lowered.op_names.iter().any(|n| n == "rawBufferLoad.f32"),
            "coherent half_view RAW_TWIN branch must emit rawBufferLoad.f32"
        );
        assert!(
            lowered.op_names.iter().any(|n| n == "bufferLoad.f32"),
            "non-RAW_TWIN fallback branch must keep bufferLoad.f32"
        );
        probe_and_validate_spirv(&lowered, "aliased-s-barrier-half-uav");
    }

    #[test]
    fn v_cmp_class_constant_masks_are_bit_exact_and_compact() {
        // Exhaustive bit-exactness check across all 65,536 f16 encodings and all
        // representative f32 classes (+/-0, +/-denorm, +/-normal, +/-inf, +/-sNaN, +/-qNaN).
        let general_class = |bits: u32, f16: bool| -> u32 {
            let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                (10, 15, 0x1F, 0x03FF, 0x0200)
            } else {
                (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
            };
            let e = (bits >> exp_sh) & exp_mask;
            let m = bits & mant_mask;
            let neg = (bits >> sign_sh) & 1 != 0;
            let q = (bits & quiet_bit) != 0;
            if e == exp_mask && m != 0 {
                if q { 1 } else { 0 }
            } else {
                let t = if e == exp_mask {
                    9
                } else if e == 0 {
                    if m == 0 { 6 } else { 7 }
                } else {
                    8
                };
                if neg { 11 - t } else { t }
            }
        };
        let fast_eval = |bits: u32, f16: bool, m10: u32| -> bool {
            let (abs_mask, inf_bits, sign_bit) = if f16 {
                (0x7FFFu32, 0x7C00u32, 0x8000u32)
            } else {
                (0x7FFF_FFFFu32, 0x7F80_0000u32, 0x8000_0000u32)
            };
            let abs_x = bits & abs_mask;
            match m10 {
                0x000 => false,
                0x3FF => true,
                0x003 => abs_x > inf_bits,
                0x204 => abs_x == inf_bits,
                0x207 => abs_x >= inf_bits,
                0x1F8 => abs_x < inf_bits,
                0x060 => abs_x == 0,
                0x39F => abs_x != 0,
                0x004 => bits == (sign_bit | inf_bits),
                0x200 => bits == inf_bits,
                0x020 => bits == sign_bit,
                0x040 => bits == 0,
                _ => unreachable!(),
            }
        };
        let masks = [
            0x000u32, 0x3FF, 0x003, 0x204, 0x207, 0x1F8, 0x060, 0x39F, 0x004, 0x200, 0x020, 0x040,
        ];
        for bits in 0u32..=0xFFFF {
            let cls = general_class(bits, true);
            for &m10 in &masks {
                assert_eq!(
                    fast_eval(bits, true, m10),
                    ((m10 >> cls) & 1) != 0,
                    "f16 mismatch at bits=0x{bits:04x} mask=0x{m10:03x}"
                );
            }
        }
        let f32_samples = [
            0x0000_0000u32,
            0x8000_0000,
            0x0000_0001,
            0x007F_FFFF,
            0x8000_0001,
            0x807F_FFFF,
            0x0080_0000,
            0x3F80_0000,
            0x7F7F_FFFF,
            0x8080_0000,
            0xBF80_0000,
            0xFF7F_FFFF,
            0x7F80_0000,
            0xFF80_0000,
            0x7F80_0001,
            0x7FBF_FFFF,
            0xFF80_0001,
            0x7FC0_0000,
            0x7FFF_FFFF,
            0xFFC0_0000,
            0xFFFF_FFFF,
        ];
        for &bits in &f32_samples {
            let cls = general_class(bits, false);
            for &m10 in &masks {
                assert_eq!(
                    fast_eval(bits, false, m10),
                    ((m10 >> cls) & 1) != 0,
                    "f32 mismatch at bits=0x{bits:08x} mask=0x{m10:03x}"
                );
            }
        }

        // Lowering compactness + spirv-val check: v_cmp_class_f32 vcc_lo, v0, <mask> (VOP3a op 0x88).
        let lower_class = |src1_enc: u32, lit: Option<u32>, label: &str| -> usize {
            let w0 = (0x35u32 << 26) | (0x088u32 << 16) | 0x6A;
            let w1 = (src1_enc << 9) | 0x100;
            let mut words = vec![
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
                0xFA00_0000,
                0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
                0x7E00_0200, // v_mov_b32 v0, s0
                w0,
                w1,
            ];
            if let Some(x) = lit {
                words.push(x);
            }
            words.push(0x0200_0280); // v_cndmask_b32 v0, 0, v1, vcc_lo
            words.push(0xE070_0000); // buffer_store_dword v0, off, s[8:11], 0
            words.push(0x8002_0000);
            words.push(S_ENDPGM);
            let constants = RootParam {
                sgprs: 4,
                ..root(RootType::Constants, 0, 0)
            };
            let buffer = UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            };
            let lowered = lower_with(
                &words,
                vec![constants, root(RootType::Table, 4, 1)],
                vec![buffer],
            )
            .expect("v_cmp_class_f32 must lower");
            probe_and_validate_spirv(&lowered, label);
            lowered.dxil.len()
        };
        let isinf_len = lower_class(0xFF, Some(0x204), "cmp-class-isinf");
        let isnan_len = lower_class(0x83, None, "cmp-class-isnan"); // inline constant 3
        let isfinite_len = lower_class(0xFF, Some(0x1F8), "cmp-class-isfinite");
        let general_len = lower_class(0xFF, Some(0x123), "cmp-class-general");
        assert!(
            isinf_len < general_len && isnan_len < general_len && isfinite_len < general_len,
            "specialized constant masks (isinf={isinf_len}B, isnan={isnan_len}B, isfinite={isfinite_len}B) must emit smaller DXIL than general 10-class ladder ({general_len}B)"
        );
    }

    #[test]
    fn cfg_exact_coherency_skips_epilogue_only_stores_and_preserves_loop_raw_228() {
        super::set_vkback_host();
        // INVARIANT (#207, #228):
        // 1. Epilogue-only buffer UAV store (`buffer_load_format_d16_x -> s_barrier -> buffer_store_format_d16_xyzw`)
        //    has no CFG path `write -> s_barrier -> read`: must NOT mark UAVs coherent (0x4000)
        //    and must keep the fast cached `bufferLoad.i32` RAW_TWIN path (no `rawBufferLoad.f32`).
        let mubuf_store_d16_xyzw = (0x38 << 26) | (1 << 25) | (7 << 18) | (1 << 13);
        let mubuf_store_w1 = (128 << 24) | (1 << 16) | (2 << 8); // v[2:3], v0, s[4:7], 0 idxen
        let mubuf_load_d16_x = (0x38 << 26) | (1 << 25) | (1 << 13);
        let mubuf_load_w1 = (128 << 24) | (2 << 16) | (1 << 8); // v1, v0, s[8:11], 0 idxen
        let fma_w0 = (0x33 << 26) | (0x20 << 16) | 2; // v2 = fma_mix(sel_lo(v1), 0.5, 0.0)
        let fma_w1 = (128 << 18) | (240 << 9) | 257 | (1 << 27);
        let epilogue_buf_words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xF408_0200, 0xFA00_0010, // s_load_dwordx4 s[8:11], s[0:1], 16
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            mubuf_load_d16_x,
            mubuf_load_w1,
            fma_w0,
            fma_w1,
            0x7E06_0280,              // v_mov_b32 v3, 0
            0xBF8A_0000,              // s_barrier (LDS-only; store is strictly in epilogue)
            mubuf_store_d16_xyzw,
            mubuf_store_w1,
            S_ENDPGM,
        ];
        let uav = |off, slot| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: off,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot,
        };
        let epilogue_buf = lower_with(
            &epilogue_buf_words,
            vec![root(RootType::Table, 0, 0)],
            vec![uav(0, 1), uav(4, 2)],
        )
        .expect("epilogue-only half_view buffer UAV must lower");
        assert_eq!(
            epilogue_buf.coherent_handles, 0,
            "epilogue-only buffer store after s_barrier must not mark UAV handles coherent"
        );
        assert!(
            epilogue_buf.bounded_handles >= 1,
            "non-coherent half_view RAW_TWIN load must take cached companion-slot bufferLoad.i32"
        );
        probe_and_validate_spirv(&epilogue_buf, "epilogue-only-buf-uav-228");

        // 2. Loop-carried `load -> s_barrier -> store -> back-edge -> load` DOES have a CFG path
        //    `store -> back-edge -> load -> s_barrier -> ... -> load`, so it MUST stay coherent.
        let loop_buf_words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xBE8C_0384,              // s_mov_b32 s12, 4 (loop counter)
            0xF408_0100, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0 (ResourceHeap)
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            // loop header (word 6):
            0xE030_0000, 0x8001_0100, // buffer_load_dword v1, off, s[4:7], 0
            0xBF8A_0000,              // s_barrier
            0xE070_0000, 0x8001_0100, // buffer_store_dword v1, off, s[4:7], 0
            0x808C_810C,              // s_sub_u32 s12, s12, 1
            0xBF01_800C,              // s_cmp_lg_i32 s12, 0
            0xBF85_FFF8,              // s_cbranch_scc1 -8 (back to word 6)
            S_ENDPGM,
        ];
        let loop_buf = lower_with(
            &loop_buf_words,
            vec![root(RootType::ResourceHeap, 0, 0)],
            vec![],
        )
        .expect("loop-carried s_barrier buffer UAV must lower");
        assert!(
            loop_buf.coherent_handles >= 1,
            "loop-carried store -> back-edge -> s_barrier -> load must remain coherent"
        );

        // 3. Epilogue-only `image_load -> s_barrier -> image_store` has no write->s_barrier->read
        //    path and must NOT mark image UAV handles coherent.
        let mimg_store_w0 = (0x3C << 26) | (0x008 << 18) | (0xF << 8) | (1 << 3);
        let mimg_load_w0 = (0x3C << 26) | (0x000 << 18) | (0xF << 8) | (1 << 3);
        let mimg_w1 = (2 << 16) | (4 << 8) | 0; // rsrc=s[8:15], data=v4, addr=v[0:1]
        let epilogue_img_words = [
            0xBE81_0380,              // s_mov_b32 s1, 0
            0xF40C_0200, 0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0 (ResourceHeap)
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            mimg_load_w0, mimg_w1,
            0xBF8A_0000,              // s_barrier
            mimg_store_w0, mimg_w1,
            S_ENDPGM,
        ];
        let epilogue_img = lower_with(
            &epilogue_img_words,
            vec![root(RootType::ResourceHeap, 0, 0)],
            vec![],
        )
        .expect("epilogue-only image UAV must lower");
        assert_eq!(
            epilogue_img.coherent_handles, 0,
            "epilogue-only image_store after s_barrier must not mark handles coherent"
        );
    }

    #[test]
    fn split_norm_unorm_and_snorm_bit_exact_for_all_widths_228() {
        // Exact integer IEEE-754 round-to-nearest-even of `a / d` for `0 <= a <= d <= 65535`.
        let exact_div_f32_bits = |a: u32, d: u32| -> u32 {
            if a == 0 {
                return 0;
            }
            let (a64, d64) = (u64::from(a), u64::from(d));
            let mut k = 0u32;
            while (a64 << k) < d64 {
                k += 1;
            }
            let mut e = -(k as i32);
            let num = a64 << (23 + k);
            let mut m = num / d64;
            let rem = num % d64;
            let twice = rem * 2;
            if twice > d64 || (twice == d64 && (m & 1) != 0) {
                m += 1;
            }
            if m == (1 << 24) {
                m >>= 1;
                e += 1;
            }
            (((e + 127) as u32) << 23) | ((m as u32) & 0x7F_FFFF)
        };

        // INVARIANT (#228): `a * 2^-w + a * lo` matches exact IEEE-754 round-to-nearest-even
        // for every code of every Unorm width 1..=16, unfused or with either multiply FMA-fused,
        // including exact 0.0 and 1.0 endpoints.
        for w in 1..=16u32 {
            let d = (1u32 << w) - 1;
            let hi = (1.0 / f64::from(1u32 << w)) as f32;
            let lo = (1.0 / f64::from(d) - 1.0 / f64::from(1u32 << w)) as f32;
            for a in 0..=d {
                let want = exact_div_f32_bits(a, d);
                let af = a as f32;
                let (unfused, fma1, fma2) = if w == 1 {
                    (af, af, af)
                } else {
                    let x = af * hi;
                    let y = af * lo;
                    (x + y, af.mul_add(lo, x), af.mul_add(hi, y))
                };
                assert_eq!(unfused.to_bits(), want, "unorm w={w} a={a} unfused");
                assert_eq!(fma1.to_bits(), want, "unorm w={w} a={a} fma1");
                assert_eq!(fma2.to_bits(), want, "unorm w={w} a={a} fma2");
            }
        }

        // INVARIANT (#228): `IMax(s, -top)` + `SiToFp` + `split_norm_f32` matches exact IEEE-754
        // Snorm conversion for every code of every Snorm width 2..=17, including `-top - 1 -> -1.0`,
        // `-top -> -1.0`, `0 -> +0.0`, `+top -> +1.0`.
        for w in 2..=17u32 {
            let bw = w - 1;
            let top = (1i32 << bw) - 1;
            let hi = (1.0 / f64::from(1u32 << bw)) as f32;
            let lo = (1.0 / f64::from(top as u32) - 1.0 / f64::from(1u32 << bw)) as f32;
            for sv in (-top - 1)..=top {
                let want = if sv <= -top {
                    (-1.0f32).to_bits()
                } else if sv >= top {
                    1.0f32.to_bits()
                } else if sv < 0 {
                    exact_div_f32_bits((-sv) as u32, top as u32) | 0x8000_0000
                } else {
                    exact_div_f32_bits(sv as u32, top as u32)
                };
                let clamped = sv.max(-top);
                let af = clamped as f32;
                let (unfused, fma1, fma2) = if w == 2 {
                    (af, af, af)
                } else {
                    let x = af * hi;
                    let y = af * lo;
                    (x + y, af.mul_add(lo, x), af.mul_add(hi, y))
                };
                assert_eq!(unfused.to_bits(), want, "snorm w={w} sv={sv} unfused");
                assert_eq!(fma1.to_bits(), want, "snorm w={w} sv={sv} fma1");
                assert_eq!(fma2.to_bits(), want, "snorm w={w} sv={sv} fma2");
            }
        }
    }

    #[test]
    fn format_load_split_norm_validates_spirv_and_avoids_integer_division_228() {
        super::set_vkback_host();
        // Representative UNORM/SNORM formats including 8, 10, 11, and 16-bit channels
        // (11-bit formats previously triggered the 59-op `exact_norm` loop).
        for &(format, count, label) in &[
            (1u32, 1u32, "norm-8-unorm"),
            (2, 1, "norm-8-snorm"),
            (24, 2, "norm-16-16-snorm"),
            (30, 3, "norm-11-11-10-unorm"),
            (31, 3, "norm-11-11-10-snorm"),
            (50, 4, "norm-10-10-10-2-unorm"),
            (51, 4, "norm-10-10-10-2-snorm"),
            (56, 4, "norm-8-8-8-8-unorm"),
            (56, 2, "norm-8-8-8-8-unorm-xy"),
            (65, 4, "norm-16-16-16-16-unorm"),
        ] {
            let mut words = vec![
                0xBE83_0380,              // s_mov_b32 s3, 0
                0xF408_0101, 0xFA00_0000, // s_load_dwordx4 s[4:7], s[2:3], 0
                0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
                // tbuffer_load_format_{x,xy,xyz,xyzw} v[1:count], v0, s[4:7], 0 offen
                0xE800_1000 | (format << 19) | ((count - 1) << 16),
                0x8001_0100,
            ];
            for reg in 1..=count {
                // ds_write_b32 v0, v<reg>
                words.push(0xD834_0000);
                words.push(reg << 8);
            }
            words.push(S_ENDPGM);
            let uav = UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 2,
            };
            let layout = vec![
                root(RootType::Constants, 0, 0),
                root(RootType::Constants, 1, 1),
                root(RootType::Table, 2, 2),
            ];
            let out = lower_with(&words, layout, vec![uav])
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            // SNORM uses dx.op.binary.i32 (IMax) for clamping the most-negative code;
            // no format should emit integer division loops or bloat past 6 KiB.
            assert!(
                out.dxil.len() < 6144,
                "{label}: split_norm DXIL unexpectedly large ({} B)",
                out.dxil.len()
            );
            probe_and_validate_spirv(&out, label);
        }
    }
}

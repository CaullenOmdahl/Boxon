//! 2x2 quad sample masks (`OMSetSampleMaskX`, list slot `0x470`, #215): the decode and the pixel
//! shader prologue that applies them.
//!
//! # Bit layout (Tier T1, see `docs/wiki/unknowns.md`)
//!
//! The title's 64-bit mask is the console's `PA_SC_AA_MASK_X0Y0_X1Y0` (low dword) and
//! `PA_SC_AA_MASK_X0Y1_X1Y1` (high dword) register pair, which the RDNA register reference and
//! Mesa's `radeonsi`/`radv` (`R_028C38_PA_SC_AA_MASK_X0Y0_X1Y0`, `R_028C3C_PA_SC_AA_MASK_X0Y1_X1Y1`,
//! written all ones when no mask applies) both define as 16 bits per pixel of a 2x2 screen-aligned
//! quad, one bit per sample (up to 16x):
//!
//! ```text
//! bit = pixel * 16 + sample      pixel = (y & 1) * 2 + (x & 1)      x, y: framebuffer pixel
//! ```
//!
//! The live census agrees with it: of the 11 values the title sets, 82.7 % are all ones; the rest
//! are single pixels (`0xffff << 16p`), three pixels (the complement of one), and the two
//! checkerboards (`0xffff_ffff_0000`, `0xffff_0000_0000_ffff`): the 1/4, 2/4 and 3/4 levels of a
//! 2x2 ordered dither, complementary pairs covering every pixel once, as a LOD cross-fade needs.
//! What stays unconfirmed (T1, not T2) is that the title's draws are the fades: the call's name and
//! its use are inferred.
//!
//! # Execution
//!
//! Vulkan has no per-pixel-in-quad sample mask (`vkCmdSetSampleMaskEXT` and the pipeline's
//! `pSampleMask` are one value for every pixel), so [`apply`] adds a prologue to the pipeline's
//! copy of the pixel shader that tests the pixel's lane of a mask held in the last two words of
//! the push block ([`PUSH_OFFSET`]) and
//!
//! - with one sample per pixel, demotes the invocation to a helper (`OpDemoteToHelperInvocation`)
//!   when the lane's bit 0 is clear: no colour, depth or stencil write and no UAV store, and the
//!   quad's derivatives stay defined;
//! - with several samples, writes the lane to `gl_SampleMask[0]` (Vulkan ANDs it with the
//!   coverage, bit `n` is sample `n`).
//!
//! The mask is data, not code: one variant per pipeline and sample count, none per mask value, and
//! [`push_bytes`] pushes all ones when the setting is off, so the toggle needs no pipeline rebuild.
//! A module is left alone when the push block has no room for the two words (a pixel shader that
//! uses every push word), when it writes `SampleMask` itself, or when its SPIR-V is not one this
//! pass reads; each is counted ([`STATS`]).
//!
//! // INVARIANT (#215): the prologue is added after `pipestate::spirv_uses` has scanned the module
//! (`pipejob::make_with_gpl`): its `SampleMask` output must not look like the title's own
//! (`writes_sample_mask` turns alpha to coverage off, vkd3d-proton state.c:5092). A change to this
//! file changes every pixel shader's SPIR-V, so it is hashed into `VKB_POST_SPV_HASH` like the other
//! passes.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Byte offset of the mask in the push block: its last two words (the push range is 256 bytes,
/// `layout.rs`; pixel stages start at word 32, `shader::push_base_of`).
pub const PUSH_OFFSET: u32 = 248;
/// Size of the mask in the push block.
pub const PUSH_BYTES: usize = 8;

/// The 16-bit sample lane of the pixel at framebuffer position `(x, y)`: bit `n` is sample `n`.
///
/// The reference model the prologue is tested against (`tests`) and the one statement of the layout.
#[allow(dead_code)] // reason: used by the tests only; the shader prologue is its production form.
pub fn decode(mask: u64, x: u32, y: u32) -> u16 {
    let pixel = (y & 1) * 2 + (x & 1);
    (mask >> (pixel * 16)) as u16
}

/// Whether sample `sample` of the pixel at `(x, y)` is kept by `mask`.
#[allow(dead_code)] // reason: as `decode`.
pub fn keeps(mask: u64, x: u32, y: u32, sample: u32) -> bool {
    decode(mask, x, y) >> (sample & 15) & 1 != 0
}

/// The mask the draws push: the title's while 2x2 quad sample fades are on, all ones (every sample
/// of every pixel, today's behaviour) when off.
pub fn push_value(mask: u64, enabled: bool) -> u64 {
    if enabled { mask } else { u64::MAX }
}

/// The push block's last two words for a draw, little-endian (low dword first), and a count of the
/// draws that carry a partial mask.
pub fn push_bytes(mask: u64, enabled: bool) -> [u8; PUSH_BYTES] {
    let v = push_value(mask, enabled);
    if v != u64::MAX {
        STATS[Stat::MaskedDraws as usize].fetch_add(1, Ordering::Relaxed);
    }
    v.to_le_bytes()
}

/// What the pass did, counted for the log line (`pipestate::Counts::report`).
#[derive(Clone, Copy)]
pub enum Stat {
    /// Pixel-shader modules given the demote prologue (one sample per pixel).
    DemotePipes,
    /// Modules given the `SampleMask` output prologue (several samples per pixel).
    SampleMaskPipes,
    /// Left alone: the push block has no room for the two words.
    NoRoom,
    /// Left alone: the module writes `SampleMask` itself (several samples per pixel).
    WritesSampleMask,
    /// Left alone: SPIR-V this pass does not read.
    Unsupported,
    /// Modules given the demote prologue that declare early fragment tests (the depth and stencil
    /// writes of a demoted pixel are not undone).
    EarlyTests,
    /// Draws pushed with a mask other than all ones.
    MaskedDraws,
}

const N_STATS: usize = 7;
/// Counters of [`Stat`], since the process started.
pub static STATS: [AtomicU64; N_STATS] = [const { AtomicU64::new(0) }; N_STATS];

/// The counters as the log line prints them.
pub fn report() -> String {
    let n = |s: Stat| STATS[s as usize].load(Ordering::Relaxed);
    format!(
        "quad sample masks: pipelines with the prologue {} demote + {} sample mask (left alone: {} no push room, {} writes the sample mask, {} unreadable; {} demote with early tests); draws with a partial mask {}",
        n(Stat::DemotePipes),
        n(Stat::SampleMaskPipes),
        n(Stat::NoRoom),
        n(Stat::WritesSampleMask),
        n(Stat::Unsupported),
        n(Stat::EarlyTests),
        n(Stat::MaskedDraws),
    )
}

/// What [`apply`] did to a module.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Applied {
    /// The prologue demotes masked-out pixels (one sample per pixel).
    Demote,
    /// The prologue writes the lane to `SampleMask` (several samples per pixel).
    SampleMask,
    /// Left as it was, and why.
    Skipped(Skip),
}

/// Why a module was left alone.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Skip {
    /// Not one fragment entry point, or SPIR-V older than 1.4 (whose interface lists name inputs and
    /// outputs only).
    NotFragment,
    /// The push block's members reach the mask's offset.
    NoRoom,
    /// The module writes `SampleMask` and has several samples.
    WritesSampleMask,
    /// A construct this pass does not read.
    Unsupported,
}

// SPIR-V opcodes, storage classes, decorations and builtins (SPIR-V 1.6 unified, 3.x tables).
const OP_CAPABILITY: u32 = 17;
const OP_EXTENSION: u32 = 10;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_CONVERT_F_TO_U: u32 = 109;
const OP_SELECT: u32 = 169;
const OP_I_EQUAL: u32 = 170;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_SELECTION_MERGE: u32 = 247;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_DEMOTE: u32 = 5380;
const CAP_DEMOTE: u32 = 5379;
const EXT_DEMOTE: &str = "SPV_EXT_demote_to_helper_invocation";
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PUSH: u32 = 9;
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const MODEL_FRAGMENT: u32 = 4;
const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
/// SPIR-V 1.4: the version whose entry-point interface names every global variable it uses, and
/// 1.6, which has the demote extension in core.
const VERSION_1_4: u32 = 0x0001_0400;
const VERSION_1_6: u32 = 0x0001_0600;

fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push(((operands.len() as u32 + 1) << 16) | op);
    v.extend_from_slice(operands);
    v
}

fn op_of(i: &[u32]) -> u32 {
    i[0] & 0xffff
}

fn string_words(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

/// What a type id declares, for the few kinds the pass reads.
#[derive(Clone)]
enum Ty {
    Bool,
    Int { width: u32, signed: bool },
    Float(u32),
    Vector { comp: u32, n: u32 },
    Struct(Vec<u32>),
    Pointer { class: u32, to: u32 },
    Other,
}

/// The module's instructions after the 5-word header, with the tables the pass looks things up in.
struct Module {
    header: [u32; 5],
    insts: Vec<Vec<u32>>,
    types: HashMap<u32, (usize, Ty)>,
    consts: Vec<(u32, u32, u32)>,
    vars: Vec<(u32, u32, u32)>,
    builtins: HashMap<u32, u32>,
    offsets: HashMap<(u32, u32), u32>,
    /// New global instructions (types, constants, variables), added before the first function.
    globals: Vec<Vec<u32>>,
    bound: u32,
}

impl Module {
    fn parse(code: &[u32]) -> Option<Module> {
        if code.len() < 5 || code[0] != 0x0723_0203 {
            return None;
        }
        let mut insts = vec![];
        let mut at = 5;
        while at < code.len() {
            let len = (code[at] >> 16) as usize;
            if len == 0 || at + len > code.len() {
                return None;
            }
            insts.push(code[at..at + len].to_vec());
            at += len;
        }
        let mut m = Module {
            header: [code[0], code[1], code[2], code[3], code[4]],
            insts,
            types: HashMap::new(),
            consts: vec![],
            vars: vec![],
            builtins: HashMap::new(),
            offsets: HashMap::new(),
            globals: vec![],
            bound: code[3],
        };
        let mut in_fn = false;
        for (idx, i) in m.insts.iter().enumerate() {
            let op = op_of(i);
            in_fn |= op == OP_FUNCTION;
            match op {
                OP_TYPE_BOOL if i.len() >= 2 => {
                    m.types.insert(i[1], (idx, Ty::Bool));
                }
                OP_TYPE_INT if i.len() >= 4 => {
                    m.types.insert(i[1], (idx, Ty::Int { width: i[2], signed: i[3] != 0 }));
                }
                OP_TYPE_FLOAT if i.len() >= 3 => {
                    m.types.insert(i[1], (idx, Ty::Float(i[2])));
                }
                OP_TYPE_VECTOR if i.len() >= 4 => {
                    m.types.insert(i[1], (idx, Ty::Vector { comp: i[2], n: i[3] }));
                }
                OP_TYPE_STRUCT if i.len() >= 2 => {
                    m.types.insert(i[1], (idx, Ty::Struct(i[2..].to_vec())));
                }
                OP_TYPE_POINTER if i.len() >= 4 => {
                    m.types.insert(i[1], (idx, Ty::Pointer { class: i[2], to: i[3] }));
                }
                19..=39 if i.len() >= 2 => {
                    m.types.insert(i[1], (idx, Ty::Other));
                }
                OP_CONSTANT if i.len() == 4 => m.consts.push((i[1], i[2], i[3])),
                OP_VARIABLE if i.len() >= 4 && !in_fn => m.vars.push((i[1], i[2], i[3])),
                OP_DECORATE if i.len() >= 4 && i[2] == DEC_BUILTIN => {
                    m.builtins.insert(i[1], i[3]);
                }
                OP_MEMBER_DECORATE if i.len() >= 5 && i[3] == DEC_OFFSET => {
                    m.offsets.insert((i[1], i[2]), i[4]);
                }
                _ => {}
            }
        }
        Some(m)
    }

    fn fresh(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// The id of the 32-bit unsigned integer type, if declared.
    fn u32_ty(&self) -> Option<(usize, u32)> {
        self.types
            .iter()
            .filter(|(_, (_, t))| matches!(t, Ty::Int { width: 32, signed: false }))
            .map(|(&id, &(idx, _))| (idx, id))
            .min()
    }

    fn new_global(&mut self, op: u32, ops: &[u32]) {
        self.globals.push(inst(op, ops));
    }

    /// A type declared by `make` (given its fresh id), found among the existing ones by `find`.
    fn ty_or(&mut self, find: impl Fn(&Ty) -> bool, op: u32, ops: impl FnOnce(u32) -> Vec<u32>, make: Ty) -> u32 {
        if let Some((&id, _)) = self.types.iter().filter(|(_, (_, t))| find(t)).min_by_key(|(_, (idx, _))| *idx) {
            return id;
        }
        let id = self.fresh();
        let o = ops(id);
        self.new_global(op, &o);
        self.types.insert(id, (usize::MAX, make));
        id
    }

    fn konst(&mut self, ty: u32, value: u32) -> u32 {
        if let Some(&(_, id, _)) = self.consts.iter().find(|&&(t, _, v)| t == ty && v == value) {
            return id;
        }
        let id = self.fresh();
        self.new_global(OP_CONSTANT, &[ty, id, value]);
        self.consts.push((ty, id, value));
        id
    }

    fn pointer(&mut self, class: u32, to: u32) -> u32 {
        self.ty_or(|t| matches!(t, Ty::Pointer { class: c, to: p } if *c == class && *p == to), OP_TYPE_POINTER, |id| vec![id, class, to], Ty::Pointer { class, to })
    }

    /// The byte size of the types the push block's members can have.
    fn size_of(&self, ty: u32) -> Option<u32> {
        Some(match &self.types.get(&ty)?.1 {
            Ty::Int { width, .. } | Ty::Float(width) => width / 8,
            Ty::Vector { comp, n } => self.size_of(*comp)? * n,
            _ => return None,
        })
    }
}

/// Adds the prologue to the fragment module `code` for a pipeline with `samples` samples per pixel
/// (a copy is made only when it is added). See the module doc.
pub fn apply(code: &mut Cow<'_, [u32]>, samples: u32) -> Applied {
    let r = match Module::parse(code) {
        Some(m) => m.inject(samples),
        None => Err(Skip::Unsupported),
    };
    match r {
        Ok((words, applied)) => {
            *code = Cow::Owned(words);
            let stat = if applied == Applied::Demote { Stat::DemotePipes } else { Stat::SampleMaskPipes };
            STATS[stat as usize].fetch_add(1, Ordering::Relaxed);
            applied
        }
        Err(skip) => {
            let stat = match skip {
                Skip::NotFragment => None,
                Skip::NoRoom => Some(Stat::NoRoom),
                Skip::WritesSampleMask => Some(Stat::WritesSampleMask),
                Skip::Unsupported => Some(Stat::Unsupported),
            };
            if let Some(s) = stat {
                STATS[s as usize].fetch_add(1, Ordering::Relaxed);
            }
            Applied::Skipped(skip)
        }
    }
}

impl Module {
    fn inject(mut self, samples: u32) -> Result<(Vec<u32>, Applied), Skip> {
        if self.header[1] < VERSION_1_4 {
            return Err(Skip::NotFragment);
        }
        // The one fragment entry point, its function and its interface.
        let entries: Vec<usize> = (0..self.insts.len()).filter(|&i| op_of(&self.insts[i]) == OP_ENTRY_POINT).collect();
        let [ep] = entries[..] else { return Err(Skip::NotFragment) };
        if self.insts[ep][1] != MODEL_FRAGMENT {
            return Err(Skip::NotFragment);
        }
        let main_fn = self.insts[ep][2];
        let early = self.insts.iter().any(|i| op_of(i) == OP_EXECUTION_MODE && i[1] == main_fn && i[2] == MODE_EARLY_FRAGMENT_TESTS);
        let multisample = samples > 1;
        if multisample
            && self.vars.iter().any(|&(_, id, sc)| sc == SC_OUTPUT && self.builtins.get(&id) == Some(&BUILTIN_SAMPLE_MASK))
        {
            return Err(Skip::WritesSampleMask);
        }

        // The push block: its struct, or a new one holding just the mask.
        let pushes: Vec<(u32, u32)> = self.vars.iter().filter(|v| v.2 == SC_PUSH).map(|v| (v.0, v.1)).collect();
        if pushes.len() > 1 {
            return Err(Skip::Unsupported);
        }
        let mut new_interface = vec![];
        let mut annotations = vec![];
        let (u32_idx, u32_ty) = match self.u32_ty() {
            Some(t) => t,
            None => (usize::MAX, 0),
        };
        let u32_ty = if u32_ty != 0 {
            u32_ty
        } else {
            self.ty_or(|_| false, OP_TYPE_INT, |id| vec![id, 32, 0], Ty::Int { width: 32, signed: false })
        };
        let (push_var, first_member, struct_edit) = match pushes.first() {
            Some(&(ptr_ty, var)) => {
                let Some((_, Ty::Pointer { to, .. })) = self.types.get(&ptr_ty).cloned() else { return Err(Skip::Unsupported) };
                let Some((s_idx, Ty::Struct(members))) = self.types.get(&to).cloned() else { return Err(Skip::Unsupported) };
                let mut end = 0;
                for (k, &m) in members.iter().enumerate() {
                    let off = *self.offsets.get(&(to, k as u32)).ok_or(Skip::Unsupported)?;
                    end = end.max(off + self.size_of(m).ok_or(Skip::Unsupported)?);
                }
                if end > PUSH_OFFSET {
                    return Err(Skip::NoRoom);
                }
                // The new members name the 32-bit unsigned type, declared before the struct.
                if u32_idx >= s_idx {
                    return Err(Skip::Unsupported);
                }
                let n = members.len() as u32;
                annotations.push(inst(OP_MEMBER_DECORATE, &[to, n, DEC_OFFSET, PUSH_OFFSET]));
                annotations.push(inst(OP_MEMBER_DECORATE, &[to, n + 1, DEC_OFFSET, PUSH_OFFSET + 4]));
                (var, n, Some(s_idx))
            }
            None => {
                let st = self.fresh();
                self.new_global(OP_TYPE_STRUCT, &[st, u32_ty, u32_ty]);
                annotations.push(inst(OP_DECORATE, &[st, DEC_BLOCK]));
                annotations.push(inst(OP_MEMBER_DECORATE, &[st, 0, DEC_OFFSET, PUSH_OFFSET]));
                annotations.push(inst(OP_MEMBER_DECORATE, &[st, 1, DEC_OFFSET, PUSH_OFFSET + 4]));
                let p = self.pointer(SC_PUSH, st);
                let var = self.fresh();
                self.new_global(OP_VARIABLE, &[p, var, SC_PUSH]);
                new_interface.push(var);
                (var, 0, None)
            }
        };

        // Types and constants the prologue uses.
        let bool_ty = self.ty_or(|t| matches!(t, Ty::Bool), OP_TYPE_BOOL, |id| vec![id], Ty::Bool);
        let f32_ty = self.ty_or(|t| matches!(t, Ty::Float(32)), OP_TYPE_FLOAT, |id| vec![id, 32], Ty::Float(32));
        let v4_ty = self.ty_or(|t| matches!(t, Ty::Vector { comp, n: 4 } if *comp == f32_ty), OP_TYPE_VECTOR, |id| vec![id, f32_ty, 4], Ty::Vector { comp: f32_ty, n: 4 });
        let (c0, c1, c4) = (self.konst(u32_ty, 0), self.konst(u32_ty, 1), self.konst(u32_ty, 4));
        let (cm0, cm1) = (self.konst(u32_ty, first_member), self.konst(u32_ty, first_member + 1));
        let pc_ptr = self.pointer(SC_PUSH, u32_ty);

        // gl_FragCoord: the module's own variable, or a new one.
        let frag_var = match self.vars.iter().find(|&&(_, id, sc)| sc == SC_INPUT && self.builtins.get(&id) == Some(&BUILTIN_FRAG_COORD)) {
            Some(&(_, id, _)) => id,
            None => {
                let p = self.pointer(SC_INPUT, v4_ty);
                let var = self.fresh();
                self.new_global(OP_VARIABLE, &[p, var, SC_INPUT]);
                annotations.push(inst(OP_DECORATE, &[var, DEC_BUILTIN, BUILTIN_FRAG_COORD]));
                new_interface.push(var);
                var
            }
        };

        // The prologue: the pixel's lane of the mask (see `decode`).
        let mut pro = vec![];
        let id = |s: &mut Module| s.fresh();
        let fc = id(&mut self);
        pro.push(inst(OP_LOAD, &[v4_ty, fc, frag_var]));
        let (fx, fy) = (id(&mut self), id(&mut self));
        pro.push(inst(OP_COMPOSITE_EXTRACT, &[f32_ty, fx, fc, 0]));
        pro.push(inst(OP_COMPOSITE_EXTRACT, &[f32_ty, fy, fc, 1]));
        let (ux, uy) = (id(&mut self), id(&mut self));
        pro.push(inst(OP_CONVERT_F_TO_U, &[u32_ty, ux, fx]));
        pro.push(inst(OP_CONVERT_F_TO_U, &[u32_ty, uy, fy]));
        let (xb, yb) = (id(&mut self), id(&mut self));
        pro.push(inst(OP_BITWISE_AND, &[u32_ty, xb, ux, c1]));
        pro.push(inst(OP_BITWISE_AND, &[u32_ty, yb, uy, c1]));
        let (lo_p, hi_p, lo, hi) = (id(&mut self), id(&mut self), id(&mut self), id(&mut self));
        pro.push(inst(OP_ACCESS_CHAIN, &[pc_ptr, lo_p, push_var, cm0]));
        pro.push(inst(OP_ACCESS_CHAIN, &[pc_ptr, hi_p, push_var, cm1]));
        pro.push(inst(OP_LOAD, &[u32_ty, lo, lo_p]));
        pro.push(inst(OP_LOAD, &[u32_ty, hi, hi_p]));
        // Pixels 0 and 1 (y even) are the low dword, 2 and 3 the high one; x picks the half.
        let (row_odd, word, shift, lane) = (id(&mut self), id(&mut self), id(&mut self), id(&mut self));
        pro.push(inst(OP_I_EQUAL, &[bool_ty, row_odd, yb, c1]));
        pro.push(inst(OP_SELECT, &[u32_ty, word, row_odd, hi, lo]));
        pro.push(inst(OP_SHIFT_LEFT_LOGICAL, &[u32_ty, shift, xb, c4]));
        pro.push(inst(OP_SHIFT_RIGHT_LOGICAL, &[u32_ty, lane, word, shift]));

        // The entry function's first block and the variables that start it.
        let f_idx = self.insts.iter().position(|i| op_of(i) == OP_FUNCTION && i[2] == main_fn).ok_or(Skip::Unsupported)?;
        let label_idx = f_idx + 1;
        if self.insts.get(label_idx).map(|i| op_of(i)) != Some(OP_LABEL) {
            return Err(Skip::Unsupported);
        }
        let orig_label = self.insts[label_idx][1];
        let mut at = label_idx + 1;
        while self.insts.get(at).is_some_and(|i| op_of(i) == OP_VARIABLE) {
            at += 1;
        }

        let applied;
        let mut body = pro;
        let mut first_label = None;
        if !multisample {
            applied = Applied::Demote;
            let (bit, kill, demote_label, first) = (id(&mut self), id(&mut self), id(&mut self), id(&mut self));
            body.push(inst(OP_BITWISE_AND, &[u32_ty, bit, lane, c1]));
            body.push(inst(OP_I_EQUAL, &[bool_ty, kill, bit, c0]));
            body.push(inst(OP_SELECTION_MERGE, &[orig_label, 0]));
            body.push(inst(OP_BRANCH_CONDITIONAL, &[kill, demote_label, orig_label]));
            body.push(inst(OP_LABEL, &[demote_label]));
            body.push(inst(OP_DEMOTE, &[]));
            body.push(inst(OP_BRANCH, &[orig_label]));
            // The function's first block becomes a new one holding the variables and the prologue;
            // the original block id keeps the code that follows, so the phis and branches that name
            // it stay right.
            body.push(inst(OP_LABEL, &[orig_label]));
            first_label = Some(first);
        } else {
            applied = Applied::SampleMask;
            let lane16 = id(&mut self);
            let ffff = self.konst(u32_ty, 0xffff);
            body.push(inst(OP_BITWISE_AND, &[u32_ty, lane16, lane, ffff]));
            let arr = self.ty_or(|_| false, OP_TYPE_ARRAY, |id| vec![id, u32_ty, c1], Ty::Other);
            let arr_ptr = self.pointer(SC_OUTPUT, arr);
            let el_ptr = self.pointer(SC_OUTPUT, u32_ty);
            let var = self.fresh();
            self.new_global(OP_VARIABLE, &[arr_ptr, var, SC_OUTPUT]);
            annotations.push(inst(OP_DECORATE, &[var, DEC_BUILTIN, BUILTIN_SAMPLE_MASK]));
            new_interface.push(var);
            let el = id(&mut self);
            body.push(inst(OP_ACCESS_CHAIN, &[el_ptr, el, var, c0]));
            body.push(inst(OP_STORE, &[el, lane16]));
        }

        let first_fn = self.insts.iter().position(|i| op_of(i) == OP_FUNCTION).ok_or(Skip::Unsupported)?;
        let types_start = (0..first_fn)
            .find(|&i| {
                let op = op_of(&self.insts[i]);
                (19..=39).contains(&op) || (41..=52).contains(&op) || op == OP_VARIABLE || op == 1
            })
            .unwrap_or(first_fn);
        let cap_end = self.insts.iter().rposition(|i| op_of(i) == OP_CAPABILITY).ok_or(Skip::Unsupported)? + 1;
        let has_demote_cap = self.insts.iter().any(|i| op_of(i) == OP_CAPABILITY && i[1] == CAP_DEMOTE);
        let has_demote_ext = self.insts.iter().any(|i| op_of(i) == OP_EXTENSION && i[1..] == string_words(EXT_DEMOTE)[..]);
        let mut header_adds = vec![];
        if !multisample && !has_demote_cap {
            header_adds.push(inst(OP_CAPABILITY, &[CAP_DEMOTE]));
        }
        if !multisample && !has_demote_ext && self.header[1] < VERSION_1_6 {
            header_adds.push(inst(OP_EXTENSION, &string_words(EXT_DEMOTE)));
        }

        // Edits in place first (they keep every index), then the insertions from the highest
        // instruction index down so the indexes below stay right.
        if let Some(s_idx) = struct_edit {
            let s = &mut self.insts[s_idx];
            s.extend_from_slice(&[u32_ty, u32_ty]);
            s[0] = ((s.len() as u32) << 16) | OP_TYPE_STRUCT;
        }
        if !new_interface.is_empty() {
            let e = &mut self.insts[ep];
            e.extend_from_slice(&new_interface);
            e[0] = ((e.len() as u32) << 16) | OP_ENTRY_POINT;
        }
        if let Some(first) = first_label {
            self.insts[label_idx][1] = first;
        }
        let globals = std::mem::take(&mut self.globals);
        self.insts.splice(at..at, body);
        self.insts.splice(first_fn..first_fn, globals);
        self.insts.splice(types_start..types_start, annotations);
        self.insts.splice(cap_end..cap_end, header_adds);

        let mut out = self.header.to_vec();
        out[3] = self.bound;
        for i in &self.insts {
            out.extend_from_slice(i);
        }
        if early && !multisample {
            STATS[Stat::EarlyTests as usize].fetch_add(1, Ordering::Relaxed);
        }
        Ok((out, applied))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    /// The 11 values the live census saw (#215 comments).
    const CENSUS: [u64; 11] = [
        0xffff_ffff_ffff_ffff,
        0xffff_ffff_0000,
        0xffff_0000_0000_ffff,
        0xffff_ffff_0000_ffff,
        0xffff_ffff_ffff,
        0xffff_0000_ffff_ffff,
        0xffff_ffff_ffff_0000,
        0xffff_0000_0000_0000,
        0xffff_0000,
        0xffff_0000_0000,
        0xffff,
    ];

    fn coverage(mask: u64) -> Vec<bool> {
        (0..64).map(|i| keeps(mask, i % 8, i / 8, 0)).collect()
    }

    #[test]
    fn lane_layout_is_pixel_times_16_plus_sample() {
        for (x, y, lane) in [(0, 0, 0), (1, 0, 1), (0, 1, 2), (1, 1, 3), (7, 5, 3), (4, 2, 0)] {
            let m = 0xffffu64 << (lane * 16);
            assert_eq!(decode(m, x, y), 0xffff, "({x},{y})");
            assert_eq!(decode(!m, x, y), 0, "({x},{y})");
        }
        assert!(keeps(1 << 17, 1, 0, 1) && !keeps(1 << 17, 1, 0, 0));
    }

    /// Complementary masks cover every pixel exactly once, for every census value.
    #[test]
    fn complementary_masks_cover_every_pixel_once() {
        for m in CENSUS {
            let (a, b) = (coverage(m), coverage(!m));
            assert!(a.iter().zip(&b).all(|(p, q)| p != q), "{m:#x}");
        }
        assert!(coverage(u64::MAX).iter().all(|&k| k));
        // The two checkerboards are complements of each other.
        assert_eq!(0xffff_ffff_0000u64 ^ 0xffff_0000_0000_ffff, u64::MAX);
    }

    #[test]
    fn push_value_is_all_ones_when_off() {
        assert_eq!(push_value(0xffff, false), u64::MAX);
        assert_eq!(push_value(0xffff, true), 0xffff);
        assert_eq!(push_bytes(0xffff, false), u64::MAX.to_le_bytes());
    }

    fn assemble(text: &str) -> Option<Vec<u32>> {
        let mut c = Command::new("spirv-as").args(["--target-env", "vulkan1.3", "-o", "-", "-"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().ok()?;
        c.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
        let o = c.wait_with_output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        Some(o.stdout.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect())
    }

    fn validate(w: &[u32]) -> Option<()> {
        let mut c = Command::new("spirv-val").args(["--target-env", "vulkan1.3", "-"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().ok()?;
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        c.stdin.take().unwrap().write_all(&bytes).unwrap();
        let o = c.wait_with_output().unwrap();
        assert!(o.status.success(), "spirv-val rejected:\n{}", String::from_utf8_lossy(&o.stderr));
        Some(())
    }

    fn disassemble(w: &[u32]) -> String {
        let mut c = Command::new("spirv-dis").args(["-"]).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        c.stdin.take().unwrap().write_all(&bytes).unwrap();
        String::from_utf8_lossy(&c.wait_with_output().unwrap().stdout).into_owned()
    }

    /// A pixel shader shaped like the translator's: push block, FragCoord input, a phi naming the
    /// entry block. `push_member_offset` is where the last push member starts.
    fn ps(push_member_offset: u32, with_push: bool, with_frag: bool, sample_mask_out: bool) -> String {
        let mut s = String::from("OpCapability Shader\nOpMemoryModel Logical GLSL450\n");
        let mut iface = String::from("%color");
        if with_push { iface += " %pcv"; }
        if with_frag { iface += " %frag"; }
        if sample_mask_out { iface += " %smo"; }
        s += &format!("OpEntryPoint Fragment %main \"main\" {iface}\nOpExecutionMode %main OriginUpperLeft\n");
        if with_push {
            s += &format!("OpDecorate %block Block\nOpMemberDecorate %block 0 Offset 128\nOpMemberDecorate %block 1 Offset {push_member_offset}\n");
        }
        if with_frag { s += "OpDecorate %frag BuiltIn FragCoord\n"; }
        if sample_mask_out { s += "OpDecorate %smo BuiltIn SampleMask\n"; }
        s += "OpDecorate %color Location 0\n%void = OpTypeVoid\n%fn = OpTypeFunction %void\n%uint = OpTypeInt 32 0\n%uv2 = OpTypeVector %uint 2\n%float = OpTypeFloat 32\n%v4 = OpTypeVector %float 4\n%u1 = OpConstant %uint 1\n";
        if with_push {
            s += "%block = OpTypeStruct %uv2 %uint\n%pcp = OpTypePointer PushConstant %block\n%pcv = OpVariable %pcp PushConstant\n%pcu = OpTypePointer PushConstant %uint\n";
        }
        if with_frag { s += "%inp = OpTypePointer Input %v4\n%frag = OpVariable %inp Input\n"; }
        if sample_mask_out { s += "%arr = OpTypeArray %uint %u1\n%smp = OpTypePointer Output %arr\n%smo = OpVariable %smp Output\n"; }
        s += "%outp = OpTypePointer Output %v4\n%color = OpVariable %outp Output\n%fp = OpTypePointer Function %float\n";
        s += "%main = OpFunction %void None %fn\n%entry = OpLabel\n%tmp = OpVariable %fp Function\n";
        if with_push { s += "%p = OpAccessChain %pcu %pcv %u1\n%v = OpLoad %uint %p\n%f = OpConvertUToF %float %v\n"; } else { s += "%f = OpConvertUToF %float %u1\n"; }
        s += "OpBranch %next\n%next = OpLabel\n%ph = OpPhi %float %f %entry\nOpStore %tmp %ph\n%c = OpCompositeConstruct %v4 %ph %ph %ph %ph\nOpStore %color %c\nOpReturn\nOpFunctionEnd\n";
        s
    }

    fn run(text: &str, samples: u32) -> Option<(Applied, Vec<u32>)> {
        let m = assemble(text)?;
        validate(&m)?;
        let mut code = Cow::Borrowed(&m[..]);
        let a = apply(&mut code, samples);
        let out = code.into_owned();
        validate(&out)?;
        Some((a, out))
    }

    #[test]
    fn demote_prologue_is_spirv_val_clean_for_every_shape() {
        for (with_push, with_frag) in [(true, true), (true, false), (false, true), (false, false)] {
            let Some((a, out)) = run(&ps(136, with_push, with_frag, false), 1) else { return };
            assert_eq!(a, Applied::Demote, "push {with_push} frag {with_frag}");
            let d = disassemble(&out);
            assert!(d.contains("OpDemoteToHelperInvocation") && d.contains("Offset 248") && d.contains("Offset 252"), "{d}");
        }
    }

    #[test]
    fn sample_mask_prologue_is_spirv_val_clean_for_msaa() {
        for (with_push, with_frag) in [(true, true), (false, false)] {
            let Some((a, out)) = run(&ps(136, with_push, with_frag, false), 4) else { return };
            assert_eq!(a, Applied::SampleMask);
            assert!(disassemble(&out).contains("BuiltIn SampleMask"));
        }
    }

    #[test]
    fn modules_the_pass_cannot_use_are_left_alone() {
        let Some(m) = assemble(&ps(248, true, true, false)) else { return };
        let mut c = Cow::Borrowed(&m[..]);
        assert_eq!(apply(&mut c, 1), Applied::Skipped(Skip::NoRoom));
        assert!(matches!(c, Cow::Borrowed(_)));
        let m = assemble(&ps(136, true, true, true)).unwrap();
        let mut c = Cow::Borrowed(&m[..]);
        assert_eq!(apply(&mut c, 4), Applied::Skipped(Skip::WritesSampleMask));
        // With one sample the title's own output does not matter.
        let mut c = Cow::Borrowed(&m[..]);
        assert_eq!(apply(&mut c, 1), Applied::Demote);
        // A second application finds the block full: it never doubles.
        let out = c.into_owned();
        let mut again = Cow::Borrowed(&out[..]);
        assert_eq!(apply(&mut again, 1), Applied::Skipped(Skip::NoRoom));
        let mut junk = Cow::Borrowed(&[1u32, 2, 3][..]);
        assert_eq!(apply(&mut junk, 1), Applied::Skipped(Skip::Unsupported));
    }
}

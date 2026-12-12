//! Hot SSE4a `extrq` / `insertq` sites rewritten to jump into native SSE2 thunks (#271): the
//! portable half (semantics, code generation, patch planning, unwind arithmetic, per-site state),
//! unit-tested on any x86-64 host. The Windows half (`sse4a_patch.rs`) owns the OS resources.
//!
//! **Why.** A console title is built for a Zen 2 CPU and uses AMD's SSE4a `extrq` / `insertq`.
//! Intel CPUs lack SSE4a, so every execution raises `#UD` (`STATUS_ILLEGAL_INSTRUCTION`), and the
//! vectored handler (`crash::emulate_amd_only`) emulates it: a round trip through the kernel and
//! every vectored handler per instruction. A site that traps often enough (a per-site count
//! reaching the `BOXON_PATCH_SSE4A` threshold, `auto` by default on a CPU without SSE4a) is rewritten once to `jmp thunk`, and the thunk computes the
//! same result with SSE2 and jumps back. (The idea follows MiniXS #577's immediate-`insertq`
//! patching; this is an independent implementation covering all four forms.)
//!
//! **Semantics ([`apply`]).** The trap path and every thunk change the destination's low
//! quadword exactly as [`decode::extrq`] / [`decode::insertq`] say and leave everything else
//! alone: the destination's high quadword (which AMD leaves undefined) keeps its value, as the
//! trap path always kept it; no general register, `rsp` or flag changes.
//!
//! **Thunk register contract ([`thunk`]).** A thunk touches no general register, no flag and not
//! `rsp`: it borrows up to three XMM registers, saving them in per-thread TEB TLS slots
//! (`gs:[offset]`, [`Scratch`]) and restoring them before it leaves, and returns with
//! `jo back; jno back` (exactly one is taken whatever the flags; neither reads as an epilogue to
//! an unwinder, which a bare `jmp` out of a function can).
//!
//! **Patching ([`plan`], [`stores`]).** The 5-byte jump always lies inside the instruction's own
//! bytes: an instruction shorter than 5 bytes is never patched, because the jump would cover the
//! next instruction, where a thread the trap handler has just stepped over may already have its
//! `rip`. Each store is one atomic 16-byte `cmpxchg16b`; a jump that crosses its aligned 16 bytes
//! goes in three stores, a two-byte `ud2` first (which the trap path recognises through [`Sites`]).
//!
//! **Threading.** [`Sites`] is lock-free and shared by every faulting thread; exactly one thread
//! claims a site for patching (`COUNTING -> PATCHING` compare-exchange). Everything else here is
//! pure.
//!
//! **Dataflow.** trap -> [`Sites::trap`] -> [`apply`] (emulated, stepped over) -> at the
//! threshold: [`plan`] -> [`thunk`] in an arena -> [`indirect_entry`] registered -> [`stores`]
//! applied -> `PATCHED`.

#![cfg_attr(not(windows), allow(dead_code))]

use crate::console_insn_decode::{self as decode, ConsoleOnly};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// An XMM register as the trap path holds it: `[low quadword, high quadword]`.
pub(crate) type Xmm = [u64; 2];

/// `ud2`: the two bytes a three-store patch puts first ([`stores`]).
pub(crate) const UD2: [u8; 2] = [0x0f, 0x0b];

/// The most bytes a thunk takes (code, padding and constants), with room to spare.
pub(crate) const MAX_THUNK: usize = 448;

/// Applies a decoded `extrq` / `insertq` to the saved registers `x`: whether `what` is one.
///
/// Postcondition: only the destination's low quadword changes (see the module docs).
// INVARIANT (#271): the trap path (`crash::emulate_amd_only`) and every thunk this module emits
// compute exactly this, so a site behaves the same trapped, mid-patch and patched
// (`thunks_match_the_trap_path_*` tests).
pub(crate) fn apply(what: ConsoleOnly, x: &mut [Xmm; 16]) -> bool {
    match what {
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            let (len, idx) = match src {
                Some(s) => {
                    let c = x[usize::from(s & 15)][0];
                    (c as u8, (c >> 8) as u8)
                }
                None => (len, idx),
            };
            let d = &mut x[usize::from(dst & 15)];
            d[0] = decode::extrq(d[0], len, idx);
            true
        }
        ConsoleOnly::Insertq {
            dst,
            src,
            reg,
            len,
            idx,
        } => {
            let s = x[usize::from(src & 15)];
            let (len, idx) = if reg {
                (s[1] as u8, (s[1] >> 8) as u8)
            } else {
                (len, idx)
            };
            let d = &mut x[usize::from(dst & 15)];
            d[0] = decode::insertq(d[0], s[0], len, idx);
            true
        }
        _ => false,
    }
}

/// Whether `what` is an instruction this module handles.
pub(crate) fn is_sse4a(what: ConsoleOnly) -> bool {
    matches!(
        what,
        ConsoleOnly::Extrq { .. } | ConsoleOnly::Insertq { .. }
    )
}

/// The shift that keeps a field of the six-bit length `len` (0 is 64): `(64 - len) & 63`.
fn keep_shift(len: u8) -> u8 {
    ((64 - u32::from(len & 63)) & 63) as u8
}

/// Where a thunk saves the XMM registers it borrows: 8-byte per-thread slots at these
/// `gs`-relative offsets (TEB TLS slots), the low and the high quadword of up to three registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scratch {
    pub(crate) lo: [u32; 3],
    pub(crate) hi: [u32; 3],
}

/// XMM registers a thunk for `what` borrows.
pub(crate) fn scratch_needed(what: ConsoleOnly) -> usize {
    match what {
        ConsoleOnly::Extrq { src: None, .. } | ConsoleOnly::Insertq { reg: false, .. } => 1,
        ConsoleOnly::Extrq { src: Some(_), .. } => 2,
        ConsoleOnly::Insertq { reg: true, .. } => 3,
        _ => 0,
    }
}

/// `[63, 0]` and `[1, 0]`: masks a field and turns a length into its keep shift.
const C63: Xmm = [63, 0];
const C1: Xmm = [1, 0];

// (mandatory prefix, opcode after 0F) of the register / memory instructions thunks use.
const MOVDQA: (Option<u8>, u8) = (Some(0x66), 0x6f);
const MOVQ_LOAD: (Option<u8>, u8) = (Some(0xf3), 0x7e);
const MOVQ_STORE: (Option<u8>, u8) = (Some(0x66), 0xd6);
const MOVHPS_LOAD: (Option<u8>, u8) = (None, 0x16);
const MOVHPS_STORE: (Option<u8>, u8) = (None, 0x17);
const MOVSD: (Option<u8>, u8) = (Some(0xf2), 0x10);
const PAND: (Option<u8>, u8) = (Some(0x66), 0xdb);
const POR: (Option<u8>, u8) = (Some(0x66), 0xeb);
const PXOR: (Option<u8>, u8) = (Some(0x66), 0xef);
const PADDQ: (Option<u8>, u8) = (Some(0x66), 0xd4);
const PCMPEQD: (Option<u8>, u8) = (Some(0x66), 0x76);
const PSRLQ: (Option<u8>, u8) = (Some(0x66), 0xd3);
const PSLLQ: (Option<u8>, u8) = (Some(0x66), 0xf3);
// `66 0F 73 /n ib` shifts by an immediate.
const PSRLQ_I: u8 = 2;
const PSRLDQ_I: u8 = 3;
const PSLLQ_I: u8 = 6;

/// x86-64 code being put together for the address `at`, with RIP-relative references to 16-byte
/// constants that [`Asm::finish`] places after the code.
struct Asm {
    at: usize,
    code: Vec<u8>,
    /// (offset of a disp32 that ends its instruction, the constant it names)
    refs: Vec<(usize, Xmm)>,
}

impl Asm {
    fn rex(&mut self, reg: u8, rm: u8) {
        let rex = 0x40 | (reg >> 3 & 1) << 2 | (rm >> 3 & 1);
        if rex != 0x40 {
            self.code.push(rex);
        }
    }

    /// `[prefix] [REX] 0F op /r`, both operands XMM registers.
    fn rr(&mut self, (prefix, op): (Option<u8>, u8), reg: u8, rm: u8) {
        self.code.extend(prefix);
        self.rex(reg, rm);
        self.code
            .extend([0x0f, op, 0xc0 | (reg & 7) << 3 | (rm & 7)]);
    }

    /// `66 [REX.B] 0F 73 /ext ib`: `reg` shifted by `count`.
    fn shift(&mut self, ext: u8, reg: u8, count: u8) {
        self.code.push(0x66);
        self.rex(0, reg);
        self.code
            .extend([0x0f, 0x73, 0xc0 | ext << 3 | (reg & 7), count]);
    }

    /// `[prefix] [REX.R] 0F op /r` with a RIP-relative 16-byte constant as the operand.
    fn konst(&mut self, (prefix, op): (Option<u8>, u8), reg: u8, value: Xmm) {
        self.code.extend(prefix);
        self.rex(reg, 0);
        self.code.extend([0x0f, op, 0x05 | (reg & 7) << 3]);
        self.refs.push((self.code.len(), value));
        self.code.extend([0; 4]);
    }

    /// `65 [prefix] [REX.R] 0F op /r` with the operand `gs:[offset]` (ModRM `00 reg 100`, SIB
    /// `0x25`: no base, no index, disp32).
    fn teb(&mut self, (prefix, op): (Option<u8>, u8), reg: u8, offset: u32) {
        self.code.push(0x65);
        self.code.extend(prefix);
        self.rex(reg, 0);
        self.code.extend([0x0f, op, 0x04 | (reg & 7) << 3, 0x25]);
        self.code.extend(offset.to_le_bytes());
    }

    /// `pand r, C63; pxor r, C63; paddq r, C1; pand r, C63`: a length in `r`'s low six bits
    /// becomes the shift that keeps a field that long ([`keep_shift`]).
    fn keep_shift_of(&mut self, r: u8) {
        self.konst(PAND, r, C63);
        self.konst(PXOR, r, C63);
        self.konst(PADDQ, r, C1);
        self.konst(PAND, r, C63);
    }

    /// The code with `jo back; jno back` after it, then the constants (16-byte aligned, as
    /// legacy SSE memory operands must be): the bytes and the length of the code proper.
    fn finish(mut self, back: usize) -> Option<(Vec<u8>, usize)> {
        for op in [0x80, 0x81] {
            let end = self.at + self.code.len() + 6;
            let rel = rel32(end, back)?;
            self.code.extend([0x0f, op]);
            self.code.extend(rel.to_le_bytes());
        }
        let code_len = self.code.len();
        while !(self.at + self.code.len()).is_multiple_of(16) {
            self.code.push(0xcc);
        }
        let first = self.at + self.code.len();
        let mut placed: Vec<Xmm> = Vec::new();
        for &(disp, value) in &self.refs {
            let k = match placed.iter().position(|&v| v == value) {
                Some(k) => k,
                None => {
                    placed.push(value);
                    placed.len() - 1
                }
            };
            let rel = rel32(self.at + disp + 4, first + 16 * k)?;
            self.code[disp..disp + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for v in placed {
            self.code.extend(v[0].to_le_bytes());
            self.code.extend(v[1].to_le_bytes());
        }
        Some((self.code, code_len))
    }
}

/// A thunk's bytes for the address it was made for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Thunk {
    /// Code, padding, constants.
    pub(crate) bytes: Vec<u8>,
    /// The code proper (what an unwind entry covers), up to and including `jno back`.
    pub(crate) code_len: usize,
}

/// The SSE2 code at `at` that does what `what` does ([`apply`]) and then jumps to `back` (the
/// instruction after the patched site), saving the XMM registers it borrows in `scratch`.
/// `None` when `what` is not SSE4a or `back` is out of `rel32` reach.
///
/// Postcondition: the code changes the destination's low quadword and nothing else a thread can
/// see (general registers, `rsp`, flags, other XMM registers, MXCSR); it takes at most
/// [`MAX_THUNK`] bytes.
pub(crate) fn thunk(what: ConsoleOnly, at: usize, back: usize, scratch: &Scratch) -> Option<Thunk> {
    let (d, s) = match what {
        ConsoleOnly::Extrq { dst, src, .. } => (dst & 15, src.unwrap_or(dst) & 15),
        ConsoleOnly::Insertq { dst, src, .. } => (dst & 15, src & 15),
        _ => return None,
    };
    let n = scratch_needed(what);
    let mut t = [0u8; 3];
    for (slot, r) in t.iter_mut().zip((0..16u8).filter(|&r| r != d && r != s)) {
        *slot = r;
    }
    let mut a = Asm {
        at,
        code: Vec::with_capacity(256),
        refs: Vec::new(),
    };
    for (i, &r) in t[..n].iter().enumerate() {
        a.teb(MOVQ_STORE, r, scratch.lo[i]);
        a.teb(MOVHPS_STORE, r, scratch.hi[i]);
    }
    match what {
        ConsoleOnly::Extrq {
            src: None,
            len,
            idx,
            ..
        } => {
            let (t, i, k) = (t[0], idx & 63, keep_shift(len));
            a.rr(MOVDQA, t, d);
            if i != 0 {
                a.shift(PSRLQ_I, t, i);
            }
            if k != 0 {
                a.shift(PSLLQ_I, t, k);
                a.shift(PSRLQ_I, t, k);
            }
            a.rr(MOVSD, d, t);
        }
        ConsoleOnly::Insertq {
            reg: false,
            len,
            idx,
            ..
        } => {
            let (t, i, k) = (t[0], idx & 63, keep_shift(len));
            let mask = (u64::MAX >> k) << i;
            a.rr(MOVQ_LOAD, t, s);
            if k != 0 {
                a.shift(PSLLQ_I, t, k);
                a.shift(PSRLQ_I, t, k);
            }
            if i != 0 {
                a.shift(PSLLQ_I, t, i);
            }
            a.konst(PAND, d, [!mask, u64::MAX]);
            a.rr(POR, d, t);
        }
        ConsoleOnly::Extrq { src: Some(_), .. } => {
            // Both counts come from `s` before `d` (which may be `s`) changes.
            let (t1, t2) = (t[0], t[1]);
            a.rr(MOVDQA, t2, s);
            a.shift(PSRLQ_I, t2, 8);
            a.konst(PAND, t2, C63); // index, bits 13:8
            a.rr(MOVDQA, t1, d);
            a.rr(PSRLQ, t1, t2);
            a.rr(MOVDQA, t2, s);
            a.keep_shift_of(t2); // from the length, bits 5:0
            a.rr(PSLLQ, t1, t2);
            a.rr(PSRLQ, t1, t2);
            a.rr(MOVSD, d, t1);
        }
        ConsoleOnly::Insertq { reg: true, .. } => {
            // The fields are in `s`'s high quadword: length bits 69:64, index bits 77:72.
            let (t1, t2, t3) = (t[0], t[1], t[2]);
            a.rr(MOVDQA, t2, s);
            a.shift(PSRLDQ_I, t2, 8);
            a.keep_shift_of(t2);
            a.rr(PCMPEQD, t3, t3);
            a.rr(PSLLQ, t3, t2);
            a.rr(PSRLQ, t3, t2); // ones of the field's length
            a.rr(MOVQ_LOAD, t1, s);
            a.rr(PSLLQ, t1, t2);
            a.rr(PSRLQ, t1, t2); // the field's bits of `s`
            a.rr(MOVDQA, t2, s);
            a.shift(PSRLDQ_I, t2, 9);
            a.konst(PAND, t2, C63); // index
            a.rr(PSLLQ, t3, t2); // the mask
            a.rr(PSLLQ, t1, t2); // the field in place
            a.konst(PAND, t3, [u64::MAX, 0]);
            a.rr(POR, d, t3);
            a.rr(PXOR, d, t3); // the mask's bits of the low quadword cleared
            a.rr(POR, d, t1);
        }
        _ => return None,
    }
    for (i, &r) in t[..n].iter().enumerate().rev() {
        a.teb(MOVQ_LOAD, r, scratch.lo[i]);
        a.teb(MOVHPS_LOAD, r, scratch.hi[i]);
    }
    let (bytes, code_len) = a.finish(back)?;
    debug_assert!(bytes.len() <= MAX_THUNK);
    Some(Thunk { bytes, code_len })
}

/// The `rel32` of a branch whose instruction ends at `end` and goes to `to`, if it reaches.
pub(crate) fn rel32(end: usize, to: usize) -> Option<i32> {
    i32::try_from(to as i64 - end as i64).ok()
}

/// `jmp rel32` at `at` to `to`, if it reaches.
pub(crate) fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let [a, b, c, d] = rel32(at + 5, to)?.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// Why a site keeps trapping instead of being patched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Not an `extrq` / `insertq` decoded whole.
    NotSse4a,
    /// Shorter than the 5-byte jump (`66 0F 79 /r` and `F2 0F 79 /r` without REX): the jump
    /// would cover the next instruction, where a thread the trap path just stepped over may have
    /// its `rip`, so nothing after the instruction is ever moved.
    TooShort,
    /// The instruction starts at the last byte of its aligned 16: not even the two-byte `ud2`
    /// of a three-store patch fits in one atomic store.
    WordEnd,
    /// Inside its function's prologue, where the unwind codes of a thunk's function would not
    /// all apply yet.
    InProlog,
    /// The function's unwind entry cannot be referenced from a thunk (another table's, or out of
    /// `rva` range), or registering the thunk's entry failed.
    NoUnwind,
    /// No TLS slots for borrowed registers.
    NoScratch,
    /// No thunk memory within `rel32` reach.
    NoRoom,
    /// The page could not be made writable, or the bytes changed under the patch.
    Write,
}

/// Whether the SSE4a instruction at the start of `code` (at `at`) can be patched: it and its
/// length, or why not. Pure: [`Refusal::InProlog`] and the OS refusals are decided later.
pub(crate) fn plan(at: usize, code: &[u8]) -> Result<(ConsoleOnly, usize), Refusal> {
    let Some((what, len)) = decode::decode(code).filter(|&(w, _)| is_sse4a(w)) else {
        return Err(Refusal::NotSse4a);
    };
    if len < 5 {
        return Err(Refusal::TooShort);
    }
    if at & 15 == 15 {
        return Err(Refusal::WordEnd);
    }
    Ok((what, len))
}

/// One atomic store of a patch: `bytes` at `at`, inside one aligned 16-byte word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Store {
    pub(crate) at: usize,
    pub(crate) bytes: Vec<u8>,
}

/// The stores that put `jump` at `at`, in order; `None` where the first byte is the last of its
/// aligned 16.
///
/// Always `ud2` first: any thread then traps at `at` and the trap path emulates the saved
/// instruction, so the jump never replaces code a processor may be running (Intel's rule for
/// cross-modifying code, which a single store over the live instruction would rely on fetch
/// atomicity to dodge). Then, inside one aligned 16, the whole jump over the `ud2`; across two,
/// the jump's tail in the second word, then its head over the `ud2`. After every store the bytes
/// at `at` are the original instruction, `ud2`, or the whole jump; nothing outside `at..at + 5`
/// is written.
// INVARIANT (#271): a store never leaves a partial jump at `at` that a thread could run, the
// first store is always `ud2`, and none writes past `at + 5`
// (`every_store_leaves_a_runnable_or_trapping_site` test).
pub(crate) fn stores(at: usize, jump: [u8; 5]) -> Option<Vec<Store>> {
    let room = 16 - (at & 15);
    if room < 2 {
        return None;
    }
    let ud2 = Store {
        at,
        bytes: UD2.to_vec(),
    };
    if room >= 5 {
        return Some(vec![
            ud2,
            Store {
                at,
                bytes: jump.to_vec(),
            },
        ]);
    }
    Some(vec![
        ud2,
        Store {
            at: at + room,
            bytes: jump[room..].to_vec(),
        },
        Store {
            at,
            bytes: jump[..room].to_vec(),
        },
    ])
}

/// The aligned 16 bytes `word` (at `word_at`) with `store` applied; `None` if the store leaves
/// the word.
pub(crate) fn store_into(word: u128, word_at: usize, store: &Store) -> Option<u128> {
    let off = store.at.checked_sub(word_at)?;
    if word_at & 15 != 0 || off + store.bytes.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[off..off + store.bytes.len()].copy_from_slice(&store.bytes);
    Some(u128::from_le_bytes(bytes))
}

/// Whether bytes read at a site being patched (or patched) are something a thread can have
/// faulted on there: the saved instruction (fetched before the patch), the `ud2` every patch
/// writes first (also seen by a thread that read it before a rollback), or the finished `jump`
/// (a stale fetch). Anything else means the code there
/// is not the code that was patched, and the trap path decodes it afresh.
pub(crate) fn mid_patch(code: &[u8], saved: (ConsoleOnly, usize), jump: [u8; 5]) -> bool {
    code.starts_with(&UD2) || code.starts_with(&jump) || decode::decode(code) == Some(saved)
}

/// The unwind entry `[BeginAddress, EndAddress, UnwindData]` that makes a thunk at
/// `begin..end` unwind as the function whose entry lies at `parent`, all relative to `base`:
/// an indirect entry (`UnwindData` = the parent entry's RVA | 1), which Windows and Wine both
/// resolve to the parent's entry. The unwinder then treats a thread in the thunk as one in its
/// parent's body (past the prologue: every unwind code applies), which it is: the thunk changes
/// no register the parent's unwind codes describe. `None` when an address is below `base`, more
/// than 4 GiB above it, or the parent entry is misaligned.
pub(crate) fn indirect_entry(
    begin: usize,
    end: usize,
    base: usize,
    parent: usize,
) -> Option<[u32; 3]> {
    let rva = |a: usize| a.checked_sub(base).and_then(|r| u32::try_from(r).ok());
    let (b, e, p) = (rva(begin)?, rva(end)?, rva(parent)?);
    (b < e && p & 3 == 0).then_some([b, e, p | 1])
}

/// Whether a based thunk arena at `arena..arena + len` for the image at `base` can be told apart
/// from the `tables` already registered (each `(base, arena, arena end)`, their range being
/// `base..arena end`): it overlaps no other table's range, and its own range `base..arena + len`
/// holds no other arena. Then every thunk address lies in exactly one table's range, whatever
/// order a lookup searches tables in (Wine: the first registered that holds the address).
pub(crate) fn arena_is_unambiguous(
    base: usize,
    arena: usize,
    len: usize,
    tables: &[(usize, usize, usize)],
) -> bool {
    tables
        .iter()
        .all(|&(b, a, end)| !(arena < end && arena + len > b) && !(base..arena + len).contains(&a))
}

/// Whether `site` lies past the prologue (`prolog` bytes) of the function that starts at
/// `base + begin`.
pub(crate) fn past_prolog(site: usize, base: usize, begin: u32, prolog: u8) -> bool {
    site.checked_sub(base + begin as usize)
        .is_some_and(|off| off >= usize::from(prolog))
}

/// The trap count at which a site is patched when `BOXON_PATCH_SSE4A` is unset (or `auto`) on a
/// CPU without SSE4a: hot enough that a one-off site is never patched, low enough that a hot
/// one stops trapping within microseconds.
pub(crate) const AUTO_THRESHOLD: u32 = 64;

/// The trap count at which a site is patched, from `BOXON_PATCH_SSE4A`'s value.
///
/// INVARIANT (#271): unset (or `auto`) is **on** with [`AUTO_THRESHOLD`] when the CPU lacks
/// SSE4a (every Intel CPU traps `extrq` / `insertq` on each execution; emulating each trap is
/// the cost this removes), and a strict no-op on a CPU with SSE4a (it does not trap there at
/// all, so nothing is ever patched, whatever the value). `0` forces it off; a number `n >= 1`
/// forces it on at the `n`-th trap (A/B and debugging). Anything else is off (a typo must not
/// silently patch code).
pub(crate) fn threshold_from(value: Option<&str>, has_sse4a: bool) -> u32 {
    if has_sse4a {
        return 0;
    }
    match value.map(str::trim) {
        None => AUTO_THRESHOLD,
        Some(v) if v.eq_ignore_ascii_case("auto") => AUTO_THRESHOLD,
        Some(v) => v.parse().unwrap_or(0),
    }
}

/// [`Site::state`] values.
pub(crate) const COUNTING: u8 = 0;
pub(crate) const PATCHING: u8 = 1;
pub(crate) const PATCHED: u8 = 2;
pub(crate) const REFUSED: u8 = 3;

/// One faulting site: its traps, its state and (from `PATCHING` on) the instruction as it was
/// decoded before any byte changed, and the jump that replaces it.
pub(crate) struct Site {
    at: AtomicUsize,
    traps: AtomicU32,
    pub(crate) state: AtomicU8,
    saved: AtomicU64,
    jump: AtomicU64,
}

impl Site {
    const fn new() -> Self {
        Self {
            at: AtomicUsize::new(0),
            traps: AtomicU32::new(0),
            state: AtomicU8::new(COUNTING),
            saved: AtomicU64::new(0),
            jump: AtomicU64::new(0),
        }
    }

    /// Publishes the jump before its first byte is stored, for [`mid_patch`].
    pub(crate) fn set_jump(&self, jump: [u8; 5]) {
        let mut b = [0u8; 8];
        b[..5].copy_from_slice(&jump);
        self.jump.store(u64::from_le_bytes(b), Ordering::SeqCst);
    }

    fn jump(&self) -> [u8; 5] {
        let b = self.jump.load(Ordering::SeqCst).to_le_bytes();
        [b[0], b[1], b[2], b[3], b[4]]
    }
}

/// `what` and its length as one word (0 is none).
fn pack(what: ConsoleOnly, len: usize) -> u64 {
    let (kind, dst, src, flag, l, i) = match what {
        ConsoleOnly::Extrq {
            dst,
            src,
            len: l,
            idx: i,
        } => (1, dst, src.unwrap_or(0), src.is_some(), l, i),
        ConsoleOnly::Insertq {
            dst,
            src,
            reg,
            len: l,
            idx: i,
        } => (2, dst, src, reg, l, i),
        _ => return 0,
    };
    kind | u64::from(dst) << 8
        | u64::from(src) << 16
        | u64::from(flag) << 24
        | u64::from(l) << 32
        | u64::from(i) << 40
        | (len as u64 & 0xff) << 48
}

fn unpack(v: u64) -> Option<(ConsoleOnly, usize)> {
    let byte = |k: u32| (v >> k) as u8;
    let (dst, src, flag, len, idx) = (byte(8), byte(16), byte(24) != 0, byte(32), byte(40));
    let what = match v & 0xff {
        1 => ConsoleOnly::Extrq {
            dst,
            src: flag.then_some(src),
            len,
            idx,
        },
        2 => ConsoleOnly::Insertq {
            dst,
            src,
            reg: flag,
            len,
            idx,
        },
        _ => return None,
    };
    Some((what, usize::from(byte(48))))
}

/// What the trap path does with an SSE4a trap.
pub(crate) enum Trap<'a> {
    /// Not an SSE4a instruction this module knows: not handled here.
    NotOurs,
    /// Emulate `what` ([`apply`]) and step `len` bytes over it; then do `then`.
    Emulate {
        what: ConsoleOnly,
        len: usize,
        then: Then<'a>,
    },
}

/// What follows an emulation.
pub(crate) enum Then<'a> {
    Nothing,
    /// This thread claimed the site (`PATCHING`): patch it, then set `PATCHED` (or `REFUSED`).
    Patch(&'a Site),
    /// The site reached the threshold and can never be patched.
    Refused(Refusal),
}

/// Faulting sites, by address: a fixed open-addressed table every thread shares without locks.
/// A site that finds no slot is emulated every time, as before.
pub(crate) struct Sites<const N: usize> {
    slots: [Site; N],
}

impl<const N: usize> Sites<N> {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [const { Site::new() }; N],
        }
    }

    /// The slot of `at` (taken for it if `insert` and one is free nearby).
    fn slot(&self, at: usize, insert: bool) -> Option<&Site> {
        let mut i = (at ^ at >> 9) % N;
        for _ in 0..8 {
            let s = &self.slots[i];
            let there = s.at.load(Ordering::Acquire);
            if there == at {
                return Some(s);
            }
            if there == 0 {
                if !insert {
                    return None;
                }
                match s
                    .at
                    .compare_exchange(0, at, Ordering::AcqRel, Ordering::Acquire)
                {
                    Ok(_) => return Some(s),
                    Err(won) if won == at => return Some(s),
                    Err(_) => {}
                }
            }
            i = (i + 1) % N;
        }
        None
    }

    /// The state of the site at `at`, if it has a slot.
    #[cfg(test)]
    pub(crate) fn state(&self, at: usize) -> Option<u8> {
        self.slot(at, false)
            .map(|s| s.state.load(Ordering::Acquire))
    }

    /// An illegal instruction at `at` whose bytes are `code` (as many as are readable there, up
    /// to its end): what to do, counting the trap against `threshold` (0: never patch).
    ///
    /// A site being patched, patched, or refused after a rolled-back patch is emulated from what
    /// was saved before its bytes changed, as long as `code` is something a thread can have
    /// faulted on there ([`mid_patch`]). Exactly one thread gets [`Then::Patch`] for a site.
    pub(crate) fn trap(&self, at: usize, code: &[u8], threshold: u32) -> Trap<'_> {
        if let Some(site) = self.slot(at, false)
            // A site refused after its patch was rolled back keeps its saved instruction too: a
            // thread may have read the `ud2` before the rollback.
            // INVARIANT (#271): every state a claimed site can reach honours `mid_patch` bytes.
            && matches!(site.state.load(Ordering::Acquire), PATCHING | PATCHED | REFUSED)
            && let Some(saved) = unpack(site.saved.load(Ordering::Acquire))
            && mid_patch(code, saved, site.jump())
        {
            return Trap::Emulate {
                what: saved.0,
                len: saved.1,
                then: Then::Nothing,
            };
        }
        let Some((what, len)) = decode::decode(code).filter(|&(w, _)| is_sse4a(w)) else {
            return Trap::NotOurs;
        };
        let nothing = Trap::Emulate {
            what,
            len,
            then: Then::Nothing,
        };
        if threshold == 0 {
            return nothing;
        }
        let Some(site) = self.slot(at, true) else {
            return nothing;
        };
        let traps = site.traps.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        if traps < threshold || site.state.load(Ordering::Relaxed) != COUNTING {
            return nothing;
        }
        let then = match plan(at, code) {
            Err(why) => {
                let set = site.state.compare_exchange(
                    COUNTING,
                    REFUSED,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                if set.is_err() {
                    return nothing;
                }
                Then::Refused(why)
            }
            Ok(_) => {
                // Saved before the claim is published: every thread that sees `PATCHING`
                // sees it (all threads would save the same value).
                site.saved.store(pack(what, len), Ordering::Release);
                let set = site.state.compare_exchange(
                    COUNTING,
                    PATCHING,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                if set.is_err() {
                    return nothing;
                }
                Then::Patch(site)
            }
        };
        Trap::Emulate { what, len, then }
    }
}

/// The bytes of `what` (register operands only, as SSE4a has them): for building sites.
#[cfg(test)]
pub(crate) fn encode(what: ConsoleOnly) -> Option<Vec<u8>> {
    let (prefix, op, reg, rm, imm) = match what {
        ConsoleOnly::Extrq {
            dst,
            src: None,
            len,
            idx,
        } => (0x66, 0x78, 0, dst, Some([len, idx])),
        ConsoleOnly::Extrq {
            dst, src: Some(s), ..
        } => (0x66, 0x79, dst, s, None),
        ConsoleOnly::Insertq {
            dst,
            src,
            reg: false,
            len,
            idx,
        } => (0xf2, 0x78, dst, src, Some([len, idx])),
        ConsoleOnly::Insertq {
            dst,
            src,
            reg: true,
            ..
        } => (0xf2, 0x79, dst, src, None),
        _ => return None,
    };
    let mut a = Asm {
        at: 0,
        code: Vec::new(),
        refs: Vec::new(),
    };
    a.rr((Some(prefix), op), reg & 15, rm & 15);
    a.code.extend(imm.into_iter().flatten());
    Some(a.code)
}

#[cfg(test)]
#[path = "sse4a_thunk_tests.rs"]
mod tests;

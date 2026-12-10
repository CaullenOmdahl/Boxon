//! Opt-in wave64-on-wave32 lane-pairing (`pairs`): packs two console lanes
//! (`n` and `n + 32`) into each wave32 host thread (`g / 2` host threads per
//! threadgroup) when a wave64 compute shader has uniform control flow, turning
//! cross-wave ballots, reductions, and `v_readfirstlane` into single-wave
//! instructions with zero LDS or group barriers.

use crate::gfx10::Fields;
use crate::ir::Program;
use crate::structure::{Atom, LaneExit, Structured};

use super::opt::opposite;
use super::{Attr, Bin, Cast, Module, Term, Ty, V, pred};

thread_local! {
    static WAVE_PAIRS_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Enables or disables wave64 lane-pairing for calls to `translate` / `emit`
/// on the current thread (opt-in companion to `BOXON_WAVE_PAIRS=1`).
pub fn with_wave_pairs<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = WAVE_PAIRS_HERE.replace(on);
    let out = f();
    WAVE_PAIRS_HERE.set(prev);
    out
}

/// Returns `true` when lane-pairing is opted in via `BOXON_WAVE_PAIRS=1` or
/// [`with_wave_pairs`].
pub(crate) fn enabled() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    WAVE_PAIRS_HERE.get()
        || *ENV.get_or_init(|| crate::env_var_os("BOXON_WAVE_PAIRS").is_some_and(|v| v == "1"))
}

/// Host threadgroup configuration when pairing two console lanes per host thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PairsPlan {
    /// Halved threadgroup X count (`threads[0] * threads[1] * threads[2] / 2`).
    pub host_threads: u32,
}

/// Maximum console VGPR count eligible for lane pairing (doubling per-lane VGPRs
/// above this threshold risks spilling or dropping RDNA wave occupancy below split-wave).
pub(crate) const MAX_PAIR_VGPRS: u16 = 96;

/// Checks whether a wave64 compute program can safely pair console lanes `n`
/// and `n + 32` inside each host wave32 lane.
///
/// Requires:
/// - `p.wave64 == true` and flat group size non-zero and divisible by 64,
/// - VGPR usage within occupancy guard (`vgprs <= MAX_PAIR_VGPRS`),
/// - no shared LDS (`lds_bytes == 0`) or explicit `s_barrier` ordering between halves,
/// - uniform branch control flow (every `LaneExit::Branch` condition relies
///   solely on uniform atoms, avoiding divergent half-wave CFG divergence),
/// - no `dpp` / `sdwa` / `ds_permute` / `ds_swizzle` / `v_permlane` / `v_mbcnt` /
///   `v_readlane` / `v_writelane` sub-wave hardware permutation ops.
pub(crate) fn check_eligible(
    p: &Program,
    st: &Structured,
    threads: [u32; 3],
    lds_bytes: u32,
    vgprs: u16,
) -> Option<PairsPlan> {
    if !p.wave64 || lds_bytes > 0 || vgprs > MAX_PAIR_VGPRS {
        return None;
    }
    let total = threads[0]
        .checked_mul(threads[1])?
        .checked_mul(threads[2])?;
    if total == 0 || !total.is_multiple_of(64) {
        return None;
    }

    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(_) | LaneExit::End => {}
            LaneExit::Branch { when, .. } => {
                if !st.wide.contains(&b)
                    && !st
                        .bools
                        .support(when)
                        .iter()
                        .all(|a| matches!(a, Atom::Uniform(_)))
                {
                    return None;
                }
            }
            LaneExit::Indirect => return None,
        }
    }

    for blk in &p.blocks {
        for inst in &blk.insts {
            let n = inst.name();
            if n == "s_barrier"
                || n.starts_with("ds_permute")
                || n.starts_with("ds_bpermute")
                || n.starts_with("ds_swizzle")
                || n.starts_with("v_permlane")
                || n.starts_with("v_mbcnt")
                || matches!(n, "v_readlane_b32" | "v_writelane_b32")
            {
                return None;
            }
            if let Fields::Valu(v) = &inst.fields
                && (v.dpp.is_some() || v.sdwa.is_some())
            {
                return None;
            }
        }
    }

    Some(PairsPlan {
        host_threads: total / 2,
    })
}

/// Lowers a console wave64 ballot `(lo_pred: i1, hi_pred: i1)` across paired
/// wave32 threads (`n` and `n + 32`) into `(u32 lo_mask, u32 hi_mask)` using two
/// single-wave `waveActiveBallot` intrinsics and ZERO LDS or group barriers.
pub(crate) fn pair_ballot(
    m: &mut Module,
    block: usize,
    lo_pred: V,
    hi_pred: V,
    ballot_fn: V,
    op_code: V,
) -> (V, V) {
    let blo = m.call(block, ballot_fn, vec![op_code, lo_pred]);
    let bhi = m.call(block, ballot_fn, vec![op_code, hi_pred]);
    let lo_mask = m.extract(block, blo, 0);
    let hi_mask = m.extract(block, bhi, 0);
    (lo_mask, hi_mask)
}

/// Lowers a console wave64 `v_readfirstlane_b32` over paired halves
/// `((lo_active, lo_val), (hi_active, hi_val))` into a single-wave32 sequence
/// with ZERO LDS or group barriers.
///
/// The first active console lane lies in `lo` (`0..31`) if `lo_mask != 0`, else
/// in `hi` (`32..63`) if `hi_mask != 0`. Using single-wave `waveReadLaneAt` +
/// `waveActiveBallot` (`firstbitlow`), we avoid all cross-wave round-trips.
// reason: the lowered operands are distinct SSA values and function handles with no natural grouping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_readfirstlane(
    m: &mut Module,
    block: usize,
    lo_mask: V,
    hi_mask: V,
    lo_val: V,
    hi_val: V,
    read_at_fn: V,
    firstbit_fn: V,
    op_read_at: V,
    op_firstbit: V,
    i32t: Ty,
) -> V {
    let z = m.i32(0);
    let has_lo = m.cmp(block, pred::NE, lo_mask, z);
    let llo = m.call(block, firstbit_fn, vec![op_firstbit, lo_mask]);
    let lhi = m.call(block, firstbit_fn, vec![op_firstbit, hi_mask]);
    let lane_lo = m.select(block, has_lo, llo, z);
    let lane_hi = m.select(block, has_lo, z, lhi);
    let _ = (i32t, opposite(pred::EQ));
    let v_lo = m.call(block, read_at_fn, vec![op_read_at, lo_val, lane_lo]);
    let v_hi = m.call(block, read_at_fn, vec![op_read_at, hi_val, lane_hi]);
    m.select(block, has_lo, v_lo, v_hi)
}

/// Combines `(lo_val, hi_val)` per paired thread using `combine_bin` (e.g.
/// `Bin::Or`, `Bin::And`, `Bin::Xor`, `Bin::Add`) and reduces across the 32 host
/// lanes with a single `waveActiveOp` / `waveActiveBitOp` call (zero barriers).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pair_wave_reduce(
    m: &mut Module,
    block: usize,
    combine: Bin,
    lo_val: V,
    hi_val: V,
    wave_op_fn: V,
    wave_args: &[V],
) -> V {
    let merged = m.bin(block, combine, lo_val, hi_val);
    let mut args = wave_args.to_vec();
    args.push(merged);
    m.call(block, wave_op_fn, args)
}

/// Ensures paired `Op::Select` guards apply cleanly per half `(lo_guard, hi_guard)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pair_guarded_write(
    m: &mut Module,
    block: usize,
    lo_guard: V,
    hi_guard: V,
    new_val: (V, V),
    old_val: (V, V),
) -> (V, V) {
    let _ = (Attr::ReadNone, Cast::Bitcast, Term::Ret);
    (
        m.select(block, lo_guard, new_val.0, old_val.0),
        m.select(block, hi_guard, new_val.1, old_val.1),
    )
}

#[cfg(test)]
mod tests {
    use super::super::Op;
    use super::super::opt::DEFAULT;
    use super::*;
    use crate::{ir, structure};

    #[test]
    fn eligibility_rejects_divergent_branches_and_accepts_uniform_64x_group() {
        // Uniform loop kernel of 64 threads: eligible.
        let uniform_words: Vec<u32> = vec![
            0xBE84_0380, // s_mov_b32 s4, 0
            0x4A00_0081, // v_add_nc_u32 v0, 1, v0
            0x8104_8104, // s_add_i32 s4, s4, 1
            0xBF0B_0004, // s_cmp_lt_i32 s4, s0
            0xBF85_FFFC, // s_cbranch_scc1 -> back
            0xBF81_0000, // s_endpgm
        ];
        let ucode: Vec<u8> = uniform_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let up = ir::build(&ucode, true, 16).unwrap();
        let ust = structure::structure(&up).unwrap();
        let plan = check_eligible(&up, &ust, [64, 1, 1], 0, 32).expect("uniform wave64 group=64 must pair");
        assert_eq!(plan.host_threads, 32);
        assert!(check_eligible(&up, &ust, [64, 1, 1], 0, MAX_PAIR_VGPRS + 1).is_none());
        assert!(check_eligible(&up, &ust, [32, 1, 1], 0, 32).is_none());
        assert!(!enabled());
        with_wave_pairs(true, || assert!(enabled()));

        // Divergent lane branch: rejected.
        let div_words: Vec<u32> = vec![
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0001, // s_cbranch_execz
            0x4A00_0081, // v_add_nc_u32 v0, 1, v0
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xBF81_0000, // s_endpgm
        ];
        let dcode: Vec<u8> = div_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let dp = ir::build(&dcode, true, 16).unwrap();
        let dst = structure::structure(&dp).unwrap();
        assert!(
            check_eligible(&dp, &dst, [64, 1, 1], 0, 32).is_none(),
            "divergent lane branch must be rejected for pairing"
        );
    }

    #[test]
    fn paired_ballot_readfirstlane_and_reduce_compile_with_zero_barriers() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let four = m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let ballot_ty = m.func_ty(four, vec![i32t, i1t]);
        let firstbit_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let readat_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let wave_red_ty = m.func_ty(i32t, vec![i32t, i8t, i32t]);
        let store_ty = m.func_ty(void, vec![i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        for ft in [ballot_ty, firstbit_ty, readat_ty, wave_red_ty, store_ty, main_ty] {
            m.ptr(ft);
        }
        let fn_ballot = m.function("dx.op.waveActiveBallot", ballot_ty, Some(Attr::NoUnwind), false);
        let fn_fb = m.function("dx.op.unaryBits.i32", firstbit_ty, Some(Attr::ReadNone), false);
        let fn_ra = m.function("dx.op.waveReadLaneAt.i32", readat_ty, Some(Attr::NoUnwind), false);
        let fn_wo = m.function("dx.op.waveActiveBitOp.i32", wave_red_ty, Some(Attr::NoUnwind), false);
        let fn_ld = m.function("dx.op.loadInput.i32", firstbit_ty, Some(Attr::ReadNone), false);
        let fn_st = m.function("dx.op.bufferStore.i32", store_ty, Some(Attr::NoUnwind), false);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k32 = m.i32(32);
        let op_ballot = m.i32(116);
        let op_fb = m.i32(32);
        let op_ra = m.i32(117);
        let op_bit = m.i32(120);
        let bit_or = m.i8(1);

        let lo_v = m.call(b0, fn_ld, vec![k0, k0]);
        let hi_v = m.call(b0, fn_ld, vec![k0, k1]);
        let lo_g = m.cmp(b0, pred::NE, lo_v, k0);
        let hi_g = m.cmp(b0, pred::IUGT, hi_v, k32);
        let (wl, wh) = pair_guarded_write(&mut m, b0, lo_g, hi_g, (lo_v, hi_v), (k0, k0));
        let (mlo, mhi) = pair_ballot(&mut m, b0, lo_g, hi_g, fn_ballot, op_ballot);
        let first = pair_readfirstlane(&mut m, b0, mlo, mhi, wl, wh, fn_ra, fn_fb, op_ra, op_fb, i32t);
        let or_total = pair_wave_reduce(&mut m, b0, Bin::Or, wl, wh, fn_wo, &[op_bit, bit_or]);
        let ans = m.bin(b0, Bin::Add, first, or_total);
        let _ = m.call(b0, fn_st, vec![k0, ans]);
        m.terminate(b0, Term::Ret);

        m.optimise(DEFAULT);
        let barriers = m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&i| {
                matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.contains("barrier"))
            })
            .count();
        assert_eq!(barriers, 0, "paired wave ops must emit zero group barriers");
        let _ = m.write();
    }
}

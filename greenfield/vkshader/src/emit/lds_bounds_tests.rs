//! LDS accesses outside the program's own shared memory: reads give 0, writes and atomics
//! are left out, as on the console (`Lower::ds`).

use super::lower::{self, Parts, lower};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

/// Every kind of LDS access (dword write, read, returning atomic, byte write and read) at
/// 16 bytes a thread: threads 32-63 of the group of 64 land past the program's 512 bytes.
fn strided(wave64: bool) -> NativeProgram {
    let words = [
        0x3402_0084u32, // v_lshlrev_b32 v1, 4, v0
        0xD834_0000,
        0x0000_0001, // ds_write_b32 v1, v0
        0xD8D8_0000,
        0x0200_0001, // ds_read_b32 v2, v1
        0xD880_0000,
        0x0300_0001, // ds_add_rtn_u32 v3, v1, v0
        0xD878_0000,
        0x0000_0001, // ds_write_b8 v1, v0
        0xD8E4_0000,
        0x0400_0001, // ds_read_u8 v4, v1
        0xBF81_0000, // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn lds_accesses_past_the_program_s_memory_lower_on_both_wave_sizes() {
    for wave64 in [true, false] {
        let native = strided(wave64);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        for host_wave in [64u32, 32] {
            let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
            let out = lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
            });
            lower::TEST_HOST_WAVE.set(was);
            let out = out.unwrap_or_else(|e| panic!("wave64 {wave64}, host waves of {host_wave}: {e}"));
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
                let mut dxil = out.dxil.clone();
                v.validate(&mut dxil).unwrap_or_else(|e| panic!("DXIL validation failed: {e}"));
            }
            #[cfg(not(windows))]
            let _ = out;
        }
    }
}

/// Counts live `Cmp(IULT, _, _)` instructions across reachable blocks of `m`
/// that compare against `limit`.
fn count_iult_limit(m: &super::bitcode::Module, limit: u32) -> usize {
    use super::bitcode::{Const, Op, V, pred};
    let mut n = 0;
    for blk in &m.blocks {
        for &i in &blk.body {
            if let Op::Cmp(pred::IULT, _, V::Const(cid)) = m.insts[i as usize].op
                && let Const::Int(k) = m.consts[cid as usize].1
                && k as u32 == limit
            {
                n += 1;
            }
        }
    }
    n
}

#[test]
fn lds_bounds_fold_elides_in_bounds_and_preserves_oob_228() {
    use super::bitcode::{Attr, Bin, Module, Term, opt, pred};

    // Case 1: In-bounds non-power-of-two expression `3 * tid.x + 1 < 384` for
    // `threads = [128, 1, 1]` (`max = 382 < 384`) must fold completely.
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
    let b0 = m.new_block();
    let op95 = m.i32(95);
    let zero = m.i32(0);
    let tid = m.call(b0, tid_fn, vec![op95, zero]);
    let k1 = m.i32(1);
    let k2 = m.i32(2);
    let k4 = m.i32(4);
    let shl1 = m.bin(b0, Bin::Shl, tid, k1);
    let mul3 = m.bin(b0, Bin::Add, shl1, tid);
    let bytes = m.bin(b0, Bin::Shl, mul3, k2);
    let at = m.bin(b0, Bin::Add, bytes, k4);
    let idx = m.bin(b0, Bin::LShr, at, k2);
    let lim = m.i32(384);
    let inside = m.cmp(b0, pred::IULT, idx, lim);
    m.mark_lds_bound(inside);
    let arr = m.array(384, i32t);
    let lds = m.global("lds", arr, 3);
    let b_then = m.new_block();
    let b_join = m.new_block();
    m.terminate(b0, Term::CondBr(inside, b_then, b_join));
    let p = m.element(b_then, lds, idx);
    m.store(b_then, p, tid);
    m.terminate(b_then, Term::Br(b_join));
    m.terminate(b_join, Term::Ret);

    m.optimise_for(opt::DEFAULT, Some([128, 1, 1]), Some(64));
    assert_eq!(count_iult_limit(&m, 384), 0, "in-bounds 3*tid+1 < 384 must fold");
    assert!(matches!(m.blocks[b0].term, Some(Term::Br(t)) if t == b_then));

    // Case 2: Out-of-bounds `4 * tid.x < 384` (`max = 508 >= 384`) must NOT fold.
    let mut m2 = Module::default();
    let i32t = m2.int(32);
    let void = m2.void();
    let main_ty = m2.func_ty(void, vec![]);
    m2.function("main", main_ty, None, true);
    let tid_ty = m2.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = m2.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
    let b0 = m2.new_block();
    let op95 = m2.i32(95);
    let zero = m2.i32(0);
    let tid = m2.call(b0, tid_fn, vec![op95, zero]);
    let k2 = m2.i32(2);
    let idx = m2.bin(b0, Bin::Shl, tid, k2);
    let lim = m2.i32(384);
    let inside = m2.cmp(b0, pred::IULT, idx, lim);
    m2.mark_lds_bound(inside);
    let arr = m2.array(384, i32t);
    let lds = m2.global("lds", arr, 3);
    let b_then = m2.new_block();
    let b_join = m2.new_block();
    m2.terminate(b0, Term::CondBr(inside, b_then, b_join));
    let p = m2.element(b_then, lds, idx);
    m2.store(b_then, p, tid);
    m2.terminate(b_then, Term::Br(b_join));
    m2.terminate(b_join, Term::Ret);

    m2.optimise_for(opt::DEFAULT, Some([128, 1, 1]), Some(64));
    assert_eq!(count_iult_limit(&m2, 384), 1, "potentially OOB 4*tid < 384 must keep guard");
}

#[test]
fn lds_bounds_fold_handles_counted_loop_and_branch_narrowing_228() {
    use super::bitcode::{Attr, Bin, Module, Term, opt, pred};

    // Counted equality-exit loop `iv = 0; iv += 2; if (iv != 16) goto hdr`
    // wrapped in a synthetic loop-limit latch block (`cnt < 4096`), matching
    // `f8425d3c`'s inner LDS read loop: `((iv << 6) + tid.x) * 2 + 2048 < 4096`.
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let main_ty = m.func_ty(void, vec![]);
    m.function("main", main_ty, None, true);
    let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
    let tid_fn = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
    let b_entry = m.new_block();
    let b_hdr = m.new_block();
    let b_latch = m.new_block();
    let b_exit = m.new_block();
    let op95 = m.i32(95);
    let zero = m.i32(0);
    let tid = m.call(b_entry, tid_fn, vec![op95, zero]);
    m.terminate(b_entry, Term::Br(b_hdr));

    let iv = m.phi(b_hdr, i32t);
    let cnt = m.phi(b_hdr, i32t);
    let k6 = m.i32(6);
    let k1 = m.i32(1);
    let k2 = m.i32(2);
    let k16 = m.i32(16);
    let k2048 = m.i32(2048);
    let k4096 = m.i32(4096);
    let shl = m.bin(b_hdr, Bin::Shl, iv, k6);
    let add_tid = m.bin(b_hdr, Bin::Add, shl, tid);
    let scaled = m.bin(b_hdr, Bin::Shl, add_tid, k1);
    let idx = m.bin(b_hdr, Bin::Add, scaled, k2048);
    let inside = m.cmp(b_hdr, pred::IULT, idx, k4096);
    m.mark_lds_bound(inside);
    let arr = m.array(4096, i32t);
    let lds = m.global("lds", arr, 3);
    let safe = m.i32(4095);
    let clamped = m.select(b_hdr, inside, idx, safe);
    let p = m.element(b_hdr, lds, clamped);
    let val = m.load(b_hdr, p);
    let res = m.select(b_hdr, inside, val, zero);
    m.store(b_hdr, p, res);

    let iv_next = m.bin(b_hdr, Bin::Add, iv, k2);
    let done = m.cmp(b_hdr, pred::EQ, iv_next, k16);
    m.terminate(b_hdr, Term::CondBr(done, b_exit, b_latch));

    let cnt_next = m.bin(b_latch, Bin::Add, cnt, k1);
    let under = m.cmp(b_latch, pred::IULT, cnt_next, k4096);
    m.terminate(b_latch, Term::CondBr(under, b_hdr, b_exit));
    m.terminate(b_exit, Term::Ret);
    m.set_phi(iv, vec![(zero, b_entry), (iv_next, b_latch)]);
    m.set_phi(cnt, vec![(zero, b_entry), (cnt_next, b_latch)]);

    m.optimise_for(opt::DEFAULT, Some([16, 16, 1]), Some(64));
    assert!(
        m.lds_bounds.is_empty(),
        "counted loop iv in 0..=14 must fold the LDS bound check"
    );
    // Only the synthetic loop-limit comparison (`cnt_next < 4096`) may remain.
    assert_eq!(
        count_iult_limit(&m, 4096),
        1,
        "only loop-limit check should remain after LDS bound folds"
    );
}

#[test]
fn lds_aligned_b64_write_coalesces_to_one_bounds_check_228() {
    // 64 threads, 128 dwords (512 bytes) LDS; `v1 = v0 << 4` (16-byte aligned,
    // threads 32..63 are OOB!) -> `ds_write_b64 v1, v[2:3]` must stay guarded
    // for OOB safety, but emit ONE coalesced bounds check instead of two.
    let words = [
        0x3402_0084u32, // v_lshlrev_b32 v1, 4, v0
        0xD934_0000,
        0x0000_0201, // ds_write_b64 v1, v[2:3]
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let was = lower::TEST_HOST_WAVE.replace(Some(64));
    let out = lower(&Parts {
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
    .expect("lower");
    lower::TEST_HOST_WAVE.set(was);
    assert_eq!(
        count_iult_limit(&out.module, 128),
        1,
        "aligned OOB ds_write_b64 must coalesce to 1 bounds check (not 2, and not 0)"
    );
}

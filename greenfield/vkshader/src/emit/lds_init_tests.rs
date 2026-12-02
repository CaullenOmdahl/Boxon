//! LDS accumulators' starting values stored by every thread at the start
//! ([`super::lower::lds_init_hoists`]). Tested on a plain console wave64 program.

use super::lower::{self, Parts, lower};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC: u32 = 126;
const LIT: u32 = 255;

const fn k(n: u32) -> u32 {
    128 + n
}

const fn sop1(op: u32, sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src0
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}

/// The water tile programs' LDS use (5dc3b25986622949 at 0x21c..0x4c4): thread 0 alone stores
/// the tile's starting maximum (0, dword 0) and minimum (-1, dword 1), then every thread
/// `ds_max_u32`s and `ds_min_u32`s its key in and reads both back. `max_start` replaces the 0;
/// `stray`: a write at an address that is not a constant; `atomics: false` leaves them out.
/// One console wave of 64 threads, 512 bytes of LDS.
fn tile_min_max(max_start: u32, stray: bool, atomics: bool) -> NativeProgram {
    let mut words = vec![
        sop1(4, 12, EXEC),   // s_mov_b64 s[12:13], exec
        vopc(0xd2, k(0), 0), // v_cmpx_eq_u32 exec, 0, v0
        vop1(1, 3, LIT),
        max_start,           // v_mov_b32 v3, max_start
        vop1(1, 4, k(65)),   // v_mov_b32 v4, -1
        vop1(1, 5, k(0)),    // v_mov_b32 v5, 0
        0xD838_0100,
        0x0004_0305,         // ds_write2_b32 v5, v3, v4 offset1:1
        sop1(4, EXEC, 12),   // s_mov_b64 exec, s[12:13]
        vop1(1, 5, k(0)),    // v_mov_b32 v5, 0
    ];
    if stray {
        words.extend([0xD834_0000, 0x0000_0000]); // ds_write_b32 v0, v0
    }
    if atomics {
        words.extend([
            0xD81C_0004,
            0x0000_0005, // ds_min_u32 v5, v0 offset:4
            0xD820_0000,
            0x0000_0005, // ds_max_u32 v5, v0
        ]);
    }
    words.extend([0xD8DC_0100, 0x0600_0005]); // ds_read2_b32 v[6:7], v5 offset1:1
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn hoists(native: &NativeProgram) -> Vec<(u32, u32)> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    lower::lds_init_hoists(&p, 128)
}

#[test]
fn accumulator_inits_are_hoisted_to_the_start() {
    assert_eq!(hoists(&tile_min_max(0, false, true)), [(0, 0), (1, u32::MAX)]);
    // a start that is not the maximum's identity stays where it is
    assert_eq!(hoists(&tile_min_max(5, false, true)), [(1, u32::MAX)]);
    // plain stores (a flag, data) are not accumulators
    assert_eq!(hoists(&tile_min_max(0, false, false)), []);
    // a write that could land anywhere: nothing is known
    assert_eq!(hoists(&tile_min_max(0, true, true)), []);
}

#[test]
fn a_program_with_hoisted_accumulator_inits_lowers_on_both_wave_sizes() {
    let native = tile_min_max(0, false, true);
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
        let out = out.unwrap_or_else(|e| panic!("waves of {host_wave}: {e}"));
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
            let mut dxil = out.dxil.clone();
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("DXIL validation failed (waves of {host_wave}): {e}"));
        }
        #[cfg(not(windows))]
        let _ = out;
    }
}

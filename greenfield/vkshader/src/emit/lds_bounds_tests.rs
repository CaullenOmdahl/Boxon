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

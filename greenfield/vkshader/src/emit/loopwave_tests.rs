//! A console wave loop's closing branch, taken by each host wave together when a console
//! wave64 program runs on 32-lane host waves ([`super::lower::loop_branches`],
//! [`crate::structure::structure_wide_host`]).

use std::collections::HashSet;

use super::lower::{self, Parts, lower};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

/// A wave loop: each lane counts v1 up to its thread index; the wave loops while any lane
/// still does (`s_cbranch_execnz`), then EXEC is restored. One console wave of 64 threads.
fn counting_loop() -> NativeProgram {
    let words = [
        0xBE80_047Eu32, // s_mov_b64 s[0:1], exec
        0x4A02_0281,    // L: v_add_nc_u32 v1, 1, v1
        0x7D88_0300,    // v_cmp_gt_u32 vcc, v0, v1
        0x87FE_6A7E,    // s_and_b64 exec, exec, vcc
        0xBF89_FFFC,    // s_cbranch_execnz L
        0xBEFE_0400,    // s_mov_b64 exec, s[0:1]
        0xBF81_0000,    // s_endpgm
    ];
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn a_wave_loop_s_closing_branch_is_taken_by_each_host_wave() {
    let native = counting_loop();
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let loops = lower::loop_branches(&p, &st);
    assert_eq!(loops.len(), 1, "one closing branch: {loops:?}");
    let latch = *loops.iter().next().unwrap();
    assert!(matches!(p.blocks[latch].exit, ir::Exit::Branch { .. }));
    let wide = structure::structure_wide_host(&p, &HashSet::new(), &loops).expect("structure_wide_host");
    assert_eq!(wide.host_wide, loops);
    assert!(wide.wide.is_superset(&loops));
    // taken together already: not asked again
    assert!(lower::loop_branches(&p, &wide).is_empty());
    let res = resource::track(&p, &native.layout, native.stage, Some(&wide)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    for host_wave in [32u32, 64] {
        let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
        let out = lower(&Parts {
            native: &native,
            p: &p,
            st: &wide,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        });
        lower::TEST_HOST_WAVE.set(was);
        let out = out.unwrap_or_else(|e| panic!("host waves of {host_wave}: {e}"));
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
            let mut dxil = out.dxil.clone();
            v.validate(&mut dxil).unwrap_or_else(|e| panic!("DXIL validation failed: {e}"));
        }
        #[cfg(not(windows))]
        let _ = out;
    }
}

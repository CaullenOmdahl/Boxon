//! The `#261` lowerings against exact arithmetic, run on the instructions
//! they emit, and their SPIR-V through `spirv-val`.

use super::super::TEST_SHADER_OPT;
use super::super::bitcode::eval_tests::{Host, Straight, half_of};
use super::super::bitcode::opt::{
    DEFAULT, F16STEP, JUMPS, LICM, LIMITEXIT, NORMDIV, TAILDUP, USHORT,
};
use super::super::bitcode::{Attr, Cast, V};
use super::super::shader::Shader;
use super::Lowered;
use super::handles::split_norm;
use super::tests::{S_ENDPGM, lower_with, probe_and_validate_spirv, root};
use super::valu::f16_nearest_step;
use super::wave_analysis::TEST_F16_NEAREST;
use crate::native::{ResourceType, RootType, UsedResource};

/// A block with one opaque input, and the sequence `make` builds on it.
fn sequence(host: Host, float: bool, make: impl FnOnce(&mut Shader, usize, V) -> V) -> Straight {
    let mut s = Shader::new(false);
    let b = s.m.new_block();
    let i32t = s.t.i32;
    let input = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[]);
    // The input as the sequence's type; the evaluator takes its bits.
    let x = if float {
        let f32t = s.t.f32;
        s.m.cast(b, Cast::Bitcast, input, f32t)
    } else {
        input
    };
    let out = make(&mut s, b, x);
    s.m.straight(b, input, out, host)
}

fn hosts() -> Vec<Host> {
    let mut out = Vec::new();
    for toward_zero in [false, true] {
        for flush in [false, true] {
            out.push(Host {
                toward_zero,
                flush,
                fuse: 0,
            });
        }
    }
    out
}

/// What the console gives for the f32 of these bits: any NaN for a NaN.
fn check(got: u32, bits: u32) -> bool {
    let f = f32::from_bits(bits);
    if f.is_nan() {
        got & 0x7C00 == 0x7C00 && got & 0x03FF != 0
    } else {
        got == half_of(f, false)
    }
}

/// Every half, its neighbours in f32, the points half way between two halves
/// and their neighbours, every exponent with the extreme mantissas, and a
/// spread over the rest.
fn f16_cases() -> Vec<u32> {
    let widen = |h: u32| {
        let (e, m) = ((h >> 10) & 31, h & 1023);
        match e {
            0 => m as f32 * 2f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
        }
    };
    let mut out = Vec::new();
    for h in 0..0x7C00u32 {
        let here = widen(h).to_bits();
        let next = if h == 0x7BFF { 65536.0 } else { widen(h + 1) };
        let mid = ((widen(h) + next) * 0.5).to_bits();
        for x in [here, mid] {
            out.extend([x.wrapping_sub(1), x, x + 1]);
        }
    }
    for e in 0..256u32 {
        for m in [
            0, 1, 0x0FFF, 0x1000, 0x1001, 0x2FFF, 0x3000, 0x3001, 0x7F_E000, 0x7F_F000, 0x7F_FFFF,
        ] {
            out.push(e << 23 | m);
        }
    }
    out.extend((0..200_000u32).map(|i| i.wrapping_mul(0x9E37_79B9)));
    let negated: Vec<u32> = out.iter().map(|x| x ^ 0x8000_0000).collect();
    out.extend(negated);
    out
}

#[test]
fn half_of_is_the_ieee_conversion() {
    let h = |f: f32| half_of(f, false);
    assert_eq!(h(0.0), 0);
    assert_eq!(h(-0.0), 0x8000);
    assert_eq!(h(1.0), 0x3C00);
    assert_eq!(h(65504.0), 0x7BFF);
    assert_eq!(h(65519.996), 0x7BFF);
    assert_eq!(h(65520.0), 0x7C00);
    assert_eq!(h(f32::INFINITY), 0x7C00);
    assert_eq!(h(2f32.powi(-24)), 1);
    assert_eq!(h(2f32.powi(-25)), 0, "a tie goes to the even 0");
    assert_eq!(h(2f32.powi(-25) * 1.000_001), 1);
    assert_eq!(h(3.0 * 2f32.powi(-25)), 2, "a tie goes to the even 2");
    assert_eq!(h(1.0 + 2f32.powi(-11)), 0x3C00);
    assert_eq!(h(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
    assert_eq!(h(1023.75 * 2f32.powi(-24)), 0x0400);
    assert_eq!(half_of(65535.0, true), 0x7BFF);
}

#[test]
fn f16_step_rounding_is_to_nearest_even_on_every_host() {
    let cases = f16_cases();
    for host in hosts() {
        let seq = sequence(host, true, f16_nearest_step);
        let mut slots = Vec::new();
        for &x in &cases {
            let got = seq.run(x, &mut slots);
            assert!(
                check(got, x),
                "{x:#010x} ({}) gave {got:#06x}, toward_zero {} flush {}",
                f32::from_bits(x),
                host.toward_zero,
                host.flush
            );
        }
    }
}

/// All 2^32 inputs: `cargo test -p boxon-vkshader --release --lib -- --ignored f16_step`.
#[test]
#[ignore = "minutes: every f32"]
fn f16_step_rounding_every_f32() {
    let threads = 6u64;
    std::thread::scope(|scope| {
        for t in 0..threads {
            scope.spawn(move || {
                let host = Host {
                    toward_zero: true,
                    flush: false,
                    fuse: 0,
                };
                let seq = sequence(host, true, f16_nearest_step);
                let mut slots = Vec::new();
                let mut x = t;
                while x < 1 << 32 {
                    let got = seq.run(x as u32, &mut slots);
                    assert!(check(got, x as u32), "{x:#010x} gave {got:#06x}");
                    x += threads;
                }
            });
        }
    });
}

#[test]
fn norm_split_is_the_exact_quotient() {
    for w in 1..=16u32 {
        let d = (1u32 << w) - 1;
        for fuse in 0..3 {
            let host = Host {
                fuse,
                ..Host::default()
            };
            let seq = sequence(host, false, |s, b, a| split_norm(s, b, a, w));
            let mut slots = Vec::new();
            for a in 0..=d {
                let want = (f64::from(a) / f64::from(d)) as f32;
                let got = seq.run(a, &mut slots);
                assert_eq!(
                    got,
                    want.to_bits(),
                    "{a}/{d} (fused {fuse}): {} for {want}",
                    f32::from_bits(got)
                );
            }
        }
    }
}

// ---- through the lowering and dxil-spirv ----

/// `ds_write_b32 v0, v<reg>`, so the value has an effect.
const fn keep(reg: u32) -> [u32; 2] {
    [0xD834_0000, reg << 8]
}

/// `words` lowered with the optimiser's `bits` on top of the usual passes,
/// and validated.
fn lowered(words: &[u32], bits: u32, tag: &str) -> Lowered {
    super::set_vkback_host();
    TEST_SHADER_OPT.set(Some(DEFAULT | bits));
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
    let out = lower_with(words, layout, vec![uav]);
    TEST_SHADER_OPT.set(None);
    let out = out.unwrap_or_else(|e| panic!("{tag}: {e}"));
    probe_and_validate_spirv(&out, tag);
    out
}

/// `s_load_dwordx4 s[4:7], s[2:3], 0`.
const DESCRIPTOR: [u32; 4] = [0xBE83_0380, 0xF408_0101, 0xFA00_0000, 0xBF8C_C07F];

fn calls(l: &Lowered, name: &str) -> usize {
    l.op_names.iter().filter(|n| *n == name).count()
}

#[test]
fn ushort_loads_read_both_dwords_by_one_call() {
    for (name, op) in [("ushort", 0x0Au32), ("sshort", 0x0B)] {
        let mut words = DESCRIPTOR.to_vec();
        // buffer_load_{u,s}short v1, v0, s[4:7], 0 offen
        words.extend([0xE000_1000 | op << 18, 0x8001_0100]);
        words.extend(keep(1));
        words.push(S_ENDPGM);
        let before = lowered(&words, 0, name);
        let after = lowered(&words, USHORT, name);
        assert_eq!(
            (
                calls(&before, "rawBufferLoad.f32"),
                calls(&after, "rawBufferLoad.f32")
            ),
            (2, 1)
        );
    }
}

#[test]
fn normalized_loads_without_division_validate() {
    // 8_8_8_8 unorm (56), 16_16 snorm (24).
    for format in [56u32, 24] {
        let mut words = DESCRIPTOR.to_vec();
        // tbuffer_load_format_xyzw v[1:4], v0, s[4:7], 0 offen
        words.extend([0xE800_1000 | format << 19 | 3 << 16, 0x8001_0100]);
        words.extend(keep(1));
        words.extend(keep(4));
        words.push(S_ENDPGM);
        let before = lowered(&words, 0, "norm-before");
        let after = lowered(&words, NORMDIV, "norm-after");
        assert!(before.dxil != after.dxil, "the pass changed nothing");
        assert!(
            after.dxil.len() < before.dxil.len(),
            "format {format}: fewer instructions"
        );
    }
}

#[test]
fn f16_step_rounding_validates() {
    // v_add_f16 v1, v0, v0
    let mut words = vec![0x6402_0100];
    words.extend(keep(1));
    words.push(S_ENDPGM);
    TEST_F16_NEAREST.set(Some(true));
    let before = lowered(&words, 0, "f16-before");
    let after = lowered(&words, F16STEP, "f16-after");
    TEST_F16_NEAREST.set(None);
    // The old sequence widens the candidates back to compare them.
    assert!(calls(&after, "legacyF16ToF32") < calls(&before, "legacyF16ToF32"));
    assert!(calls(&after, "unary.f32") > 0);
}

/// Two nested loops, each closed by a plain jump and left by a branch of its
/// own.
const NESTED: [u32; 11] = [
    0xBE88_0380, // s_mov_b32 s8, 0
    0xBE89_0380, // outer: s_mov_b32 s9, 0
    0x8109_8109, // inner: s_add_i32 s9, s9, 1
    0xBF06_0009, // s_cmp_eq_u32 s9, s0
    0xBF85_0001, // s_cbranch_scc1 -> inner exit
    0xBF82_FFFC, // s_branch inner
    0x8108_8108, // s_add_i32 s8, s8, 1
    0xBF06_0108, // s_cmp_eq_u32 s8, s1
    0xBF85_0001, // s_cbranch_scc1 -> done
    0xBF82_FFF7, // s_branch outer
    0x7E02_0208, // done: v_mov_b32 v1, s8
];

#[test]
fn limit_exits_validate() {
    let mut words = NESTED.to_vec();
    words.extend(keep(1));
    words.push(S_ENDPGM);
    let before = lowered(&words, 0, "limit-before");
    let after = lowered(&words, LIMITEXIT, "limit-after");
    assert!(before.dxil != after.dxil, "the limit back edges changed");
    lowered(&words, LIMITEXIT | JUMPS, "limit-jumps");
}

#[test]
fn a_side_entered_loop_tail_duplicates_and_validates() {
    let mut words = vec![0xBE88_0380, 0xBE89_0380, 0xBE8A_0380];
    // Work around the loop, so one copy fits within an eighth more.
    words.extend([0x810A_810A; 24]); // s_add_i32 s10, s10, 1
    words.extend([
        0xBF06_8000, // loop: s_cmp_eq_u32 s0, 0
        0xBF85_0004, // s_cbranch_scc1 -> tail
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0xBF85_0002, // s_cbranch_scc1 -> tail
        0x8108_8108, // s_add_i32 s8, s8, 1
        0xBF82_0001, // s_branch -> latch
        0x8109_8109, // tail: s_add_i32 s9, s9, 1
        0x8109_8009, // latch: s_add_i32 s9, s9, 0
        0xBF06_0109, // s_cmp_eq_u32 s9, s1
        0xBF85_0001, // s_cbranch_scc1 -> done
        0xBF82_FFF5, // s_branch loop
        0x7E02_0208, // done: v_mov_b32 v1, s8
        0x7E04_020A, // v_mov_b32 v2, s10
    ]);
    words.extend(keep(1));
    words.extend(keep(2));
    words.push(S_ENDPGM);
    let before = lowered(&words, 0, "tail-before");
    let after = lowered(&words, TAILDUP, "tail-after");
    assert!(before.dxil != after.dxil, "the pass changed nothing");
}

#[test]
fn hoisted_arithmetic_validates() {
    let mut words = vec![
        0xBE89_0380, // s_mov_b32 s9, 0
        0x810A_0100, // loop: s_add_i32 s10, s0, s1
        0x8109_0A09, // s_add_i32 s9, s9, s10
        0xBF0A_0009, // s_cmp_lt_u32 s9, s0
        0xBF85_FFFC, // s_cbranch_scc1 loop
        0x7E02_0209, // v_mov_b32 v1, s9
    ];
    words.extend(keep(1));
    words.push(S_ENDPGM);
    let before = lowered(&words, 0, "licm-before");
    let after = lowered(&words, LICM, "licm-after");
    assert!(before.dxil != after.dxil, "the pass changed nothing");
}

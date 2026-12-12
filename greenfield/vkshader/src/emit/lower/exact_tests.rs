//! The #261 lowerings ([`f16_nearest_step`], [`split_norm`]) against the sequences they
//! stand in for ([`f16_nearest_halves`], the integer quotient), run on the instructions
//! each one emits by the evaluator of `bitcode::eval_tests` on every modelled host, and
//! their lowered programs through dxil-probe's `spirv-val`.
//!
//! The every-f32 sweep is `#[ignore]` (minutes in release):
//! `cargo test -p boxon-vkshader --release --lib -- --ignored f16_step_every_f32`.

use super::super::TEST_SHADER_OPT;
use super::super::bitcode::eval_tests::{Host, Straight, half_of, nan_half};
use super::super::bitcode::opt::{DEFAULT, F16STEP, NORMDIV};
use super::super::bitcode::{Attr, Cast, V};
use super::super::shader::Shader;
use super::Lowered;
use super::handles::{snorm_channel, split_norm, unorm_channel};
use super::tests::{S_ENDPGM, lower_with, probe_and_validate_spirv, root};
use super::valu::{f16_nearest_halves, f16_nearest_step};
use super::wave_analysis::{TEST_F16_NEAREST, TEST_HOST_AMD};
use crate::native::{ResourceType, RootType, UsedResource};

/// A block with one opaque i32 input (as an f32 when `float`), and what `make` builds on it.
fn sequence(host: Host, float: bool, make: impl FnOnce(&mut Shader, usize, V) -> V) -> Straight {
    let mut s = Shader::new(false);
    let b = s.m.new_block();
    let i32t = s.t.i32;
    let input = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[]);
    let x = if float {
        let f32t = s.t.f32;
        s.m.cast(b, Cast::Bitcast, input, f32t)
    } else {
        input
    };
    let out = make(&mut s, b, x);
    s.m.straight(b, input, out, host)
}

/// `make` with `BOXON_SHADER_OPT` as `opt` for this thread.
fn with_opt<R>(opt: u32, make: impl FnOnce() -> R) -> R {
    TEST_SHADER_OPT.set(Some(opt));
    let r = make();
    TEST_SHADER_OPT.set(None);
    r
}

/// The conversion's four hosts (to nearest or toward zero, denormals kept or flushed).
fn hosts() -> Vec<Host> {
    let mut out = Vec::new();
    for toward_zero in [false, true] {
        for flush in [false, true] {
            out.push(Host {
                toward_zero,
                flush,
                ..Host::default()
            });
        }
    }
    out
}

/// The IEEE half nearest a non-NaN `f` (ties to even, 65520 and up infinity), worked out in
/// f64 independently of [`half_of`]: scaling by a power of two and rounding to an integer are
/// exact there.
fn oracle(f: f32) -> u32 {
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let x = f64::from(f.abs());
    if x >= 65520.0 {
        return sign | 0x7C00;
    }
    if x < 2f64.powi(-14) {
        // Subnormal halves (1024 is the smallest normal, 0x0400).
        return sign | (x * 2f64.powi(24)).round_ties_even() as u32;
    }
    let e = ((x.to_bits() >> 52) as i32) - 1023;
    let m = (x * 2f64.powi(10 - e)).round_ties_even() as u32;
    sign | ((((e + 15) as u32) << 10) + (m - 1024))
}

fn is_nan(x: u32) -> bool {
    x & 0x7FFF_FFFF > 0x7F80_0000
}

/// Every half, its f32 neighbours, the points half way between two halves and their
/// neighbours, every exponent with its extreme and rounding-boundary mantissas, a spread over
/// the rest, and all of those negated.
fn f16_cases() -> Vec<u32> {
    let widen = |h: u32| {
        let (e, m) = ((h >> 10) & 31, h & 1023);
        match e {
            0 => m as f32 * 2f32.powi(-24),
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
            0, 1, 0x0FFF, 0x1000, 0x1001, 0x2FFF, 0x3000, 0x3001, 0x40_0000, 0x40_0001, 0x7F_E000,
            0x7F_F000, 0x7F_FFFF,
        ] {
            out.push(e << 23 | m);
        }
    }
    out.extend((0..200_000u32).map(|i| i.wrapping_mul(0x9E37_79B9)));
    let negated: Vec<u32> = out.iter().map(|x| x ^ 0x8000_0000).collect();
    out.extend(negated);
    out
}

/// The old and new f16 sequences for `host`.
fn f16_pair(host: Host) -> (Straight, Straight) {
    (
        sequence(host, true, f16_nearest_halves),
        sequence(host, true, f16_nearest_step),
    )
}

/// `x` through both sequences agrees bit for bit, and (not a NaN) is the IEEE half. On a
/// [`Host::finite_only`] host only the step sequence is checked: the halves sequence does
/// float arithmetic on the infinity its conversion makes (from 65520 up it gives 0x7C01, a
/// NaN, there; it is the default and stays as it is).
fn check_f16(old: &Straight, new: &Straight, x: u32, slots: &mut Vec<u32>, host: Host) {
    let f = f32::from_bits(x);
    let b = new.run(x, slots);
    if !host.finite_only {
        let a = old.run(x, slots);
        assert_eq!(a, b, "{x:#010x} ({f}): halves {a:#06x}, step {b:#06x}, {host:?}");
    }
    let want = if is_nan(x) {
        nan_half(x)
    } else if host.flush && x & 0x7F80_0000 == 0 {
        oracle(f32::from_bits(x & 0x8000_0000))
    } else {
        oracle(f)
    };
    assert_eq!(b, want, "{x:#010x} ({f}): step {b:#06x}, IEEE {want:#06x}, {host:?}");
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
    assert_eq!(h(3.0 * 2f32.powi(-25)), 2, "a tie goes to the even 2");
    assert_eq!(h(1.0 + 2f32.powi(-11)), 0x3C00);
    assert_eq!(h(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
    assert_eq!(h(1023.75 * 2f32.powi(-24)), 0x0400);
    assert_eq!(half_of(65535.0, true), 0x7BFF);
    assert_eq!(half_of(1e30, true), 0x7BFF);
    assert_eq!(half_of(f32::NEG_INFINITY, true), 0xFC00);
    for &x in &f16_cases() {
        if !is_nan(x) {
            assert_eq!(half_of(f32::from_bits(x), false), oracle(f32::from_bits(x)), "{x:#010x}");
        }
    }
}

/// INVARIANT (#261): the step rounding is the halves sequence, bit for bit, on every host.
#[test]
fn f16_step_is_the_halves_sequence_on_every_host() {
    let cases = f16_cases();
    for host in hosts() {
        let (old, new) = f16_pair(host);
        let mut slots = Vec::new();
        for &x in &cases {
            check_f16(&old, &new, x, &mut slots, host);
        }
    }
}

/// The edge cases by name: zeros, f32 and half subnormals, ties to even at both ends of the
/// half range, the carry into the next binade, overflow, infinities and NaN payloads.
#[test]
fn f16_step_edge_cases() {
    let named: [(u32, u32); 24] = [
        (0x0000_0000, 0x0000),                       // +0
        (0x8000_0000, 0x8000),                       // -0
        (0x0000_0001, 0x0000),                       // smallest f32 denormal
        (0x8000_0001, 0x8000),                       // its negative: -0
        (0x007F_FFFF, 0x0000),                       // largest f32 denormal
        (2f32.powi(-24).to_bits(), 0x0001),          // smallest half
        (2f32.powi(-25).to_bits(), 0x0000),          // tie: to the even 0
        ((2f32.powi(-25) * 1.000_001).to_bits(), 1), // just past it
        ((3.0 * 2f32.powi(-25)).to_bits(), 0x0002),  // tie: to the even 2
        ((5.0 * 2f32.powi(-25)).to_bits(), 0x0002),  // tie: to the even 2
        (2f32.powi(-14).to_bits(), 0x0400),          // smallest normal half
        ((1023.5 * 2f32.powi(-24)).to_bits(), 0x0400), // tie into the normals
        ((1.0 + 2f32.powi(-11)).to_bits(), 0x3C00),  // tie: to the even 1.0
        ((1.0 + 3.0 * 2f32.powi(-11)).to_bits(), 0x3C02),
        (0x3FFF_FFFF, 0x4000),                       // just below 2.0: the carry
        (65504f32.to_bits(), 0x7BFF),
        (65519.996f32.to_bits(), 0x7BFF),
        (65520f32.to_bits(), 0x7C00), // tie past the largest: infinity
        ((-65520f32).to_bits(), 0xFC00),
        (f32::MAX.to_bits(), 0x7C00),
        (f32::INFINITY.to_bits(), 0x7C00),
        (f32::NEG_INFINITY.to_bits(), 0xFC00),
        (0x7F80_0001, 0x7E00), // a signalling NaN, quieted
        (0xFFBF_FFFF, 0xFFFF), // a negative one with a full payload
    ];
    for host in hosts() {
        for canonical_nan in [false, true] {
            let host = Host { canonical_nan, ..host };
            let (old, new) = f16_pair(host);
            let mut slots = Vec::new();
            for (x, want) in named {
                check_f16(&old, &new, x, &mut slots, host);
                assert_eq!(new.run(x, &mut slots), want, "{x:#010x} {host:?}");
            }
            for x in [0x7FC0_0000u32, 0x7FC0_1234, 0x7FFF_FFFF, 0xFF80_2000, 0xFFC0_0000] {
                check_f16(&old, &new, x, &mut slots, host);
            }
        }
    }
}

/// INVARIANT (#261, review of #305): on a driver that takes float values as never NaN or
/// infinite (fast-math; Vulkan allows it without `SignedZeroInfNanPreserve`), the step
/// sequence still gives the IEEE half, and a NaN's own conversion: its NaN and overflow
/// tests are on the bits and its infinity is made from them, so no folded `fcmp uno` or
/// poisoned `f * inf` reaches the result. (With `fcmp uno` and `f * inf`, a NaN gave the
/// half of the evaluator's `POISON` (1.0), 0x3C00, and 65520 and up too.)
#[test]
fn f16_step_holds_on_a_finite_only_host() {
    let mut cases = f16_cases();
    cases.extend([0x7F80_0000, 0xFF80_0000, 0x7F80_0001, 0x7FC0_0000, 0x7FFF_FFFF, 0xFFBF_FFFF]);
    for host in hosts() {
        for canonical_nan in [false, true] {
            let host = Host {
                canonical_nan,
                finite_only: true,
                ..host
            };
            let (old, new) = f16_pair(host);
            let mut slots = Vec::new();
            for &x in &cases {
                check_f16(&old, &new, x, &mut slots, host);
            }
        }
    }
}

/// Every f32 on the four conversion hosts, and every NaN with canonical NaNs too, and every
/// f32 on a host that folds NaN and infinity away ([`Host::finite_only`]).
#[test]
#[ignore = "minutes in release: every f32 on five hosts"]
fn f16_step_every_f32() {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16) as u64;
    let mut runs: Vec<(Host, bool)> = hosts().into_iter().map(|h| (h, false)).collect();
    runs.push((
        Host {
            canonical_nan: true,
            ..Host::default()
        },
        true,
    ));
    runs.push((
        Host {
            canonical_nan: true,
            finite_only: true,
            ..Host::default()
        },
        false,
    ));
    for (host, nans_only) in runs {
        let started = std::time::Instant::now();
        std::thread::scope(|scope| {
            for t in 0..threads {
                scope.spawn(move || {
                    let (old, new) = f16_pair(host);
                    let mut slots = Vec::new();
                    let mut x = t;
                    while x < 1 << 32 {
                        let bits = x as u32;
                        if !nans_only || is_nan(bits) {
                            check_f16(&old, &new, bits, &mut slots, host);
                        }
                        x += threads;
                    }
                });
            }
        });
        eprintln!("every f32 on {host:?}: {:?}", started.elapsed());
    }
}

/// The hosts of the normalized quotient: fused or not, denormals kept or flushed.
fn norm_hosts() -> Vec<Host> {
    let mut out = Vec::new();
    for fuse in 0..3 {
        for flush in [false, true] {
            out.push(Host {
                fuse,
                flush,
                ..Host::default()
            });
        }
    }
    out
}

/// INVARIANT (#261): for every width 1..=16 and every code, the split quotient is the
/// integer one, bit for bit, and the nearest float to `a / (2^w - 1)`, fused or not.
#[test]
fn norm_split_is_the_integer_quotient_for_every_code() {
    for w in 1..=16u32 {
        let d = (1u32 << w) - 1;
        for host in norm_hosts() {
            let channel = |opt: u32| {
                with_opt(opt, || sequence(host, false, |s, b, a| unorm_channel(s, b, a, w)))
            };
            let (old, new) = (channel(DEFAULT), channel(DEFAULT | NORMDIV));
            let split = sequence(host, false, |s, b, a| split_norm(s, b, a, w));
            let mut slots = Vec::new();
            for a in 0..=d {
                let want = ((f64::from(a) / f64::from(d)) as f32).to_bits();
                let (o, n) = (old.run(a, &mut slots), new.run(a, &mut slots));
                assert_eq!((o, n), (want, want), "unorm {a}/{d} {host:?}");
                assert_eq!(split.run(a, &mut slots), want, "split {a}/{d} {host:?}");
            }
        }
    }
}

/// The same for the signed channels, widths 2..=17 (magnitudes of 1..=16 bits), every code
/// sign-extended as the load extends it.
#[test]
fn snorm_split_is_the_integer_quotient_for_every_code() {
    for w in 2..=17u32 {
        let top = (1i32 << (w - 1)) - 1;
        for host in norm_hosts() {
            let channel = |opt: u32| {
                with_opt(opt, || sequence(host, false, |s, b, a| snorm_channel(s, b, a, w)))
            };
            let (old, new) = (channel(DEFAULT), channel(DEFAULT | NORMDIV));
            let mut slots = Vec::new();
            for code in -top - 1..=top {
                let want = if code <= -top {
                    -1.0f32
                } else {
                    (f64::from(code) / f64::from(top)) as f32
                };
                let (o, n) = (old.run(code as u32, &mut slots), new.run(code as u32, &mut slots));
                assert_eq!((o, n), (want.to_bits(), want.to_bits()), "snorm {code}/{top} {host:?}");
            }
        }
    }
}

/// The instructions each sequence costs (bitcasts not counted): the #261 op-count deltas.
#[test]
fn the_step_sequences_are_shorter() {
    let (old, new) = f16_pair(Host::default());
    assert_eq!((old.ops, new.ops), (25, 15), "f16: halves vs step");
    let mut report = String::new();
    for w in 1..=16u32 {
        let channel = |opt: u32| {
            let make = |s: &mut Shader, b: usize, a: V| unorm_channel(s, b, a, w);
            with_opt(opt, || sequence(Host::default(), false, make)).ops
        };
        let (old, new) = (channel(DEFAULT), channel(DEFAULT | NORMDIV));
        assert!(new < old || w == 1, "width {w}: {old} -> {new}");
        assert_eq!(sequence(Host::default(), false, |s, b, a| split_norm(s, b, a, w)).ops, 4);
        report += &format!(" {w}:{old}->{new}");
    }
    eprintln!("unorm channel ops by width:{report}");
}

// ---- through the lowering and dxil-spirv ----

/// `ds_write_b32 v0, v<reg>`, so the value has an effect.
const fn keep(reg: u32) -> [u32; 2] {
    [0xD834_0000, reg << 8]
}

/// `s_load_dwordx4 s[4:7], s[2:3], 0`.
const DESCRIPTOR: [u32; 4] = [0xBE83_0380, 0xF408_0101, 0xFA00_0000, 0xBF8C_C07F];

/// `words` lowered with `BOXON_SHADER_OPT` as `opt`, and validated.
fn lowered(words: &[u32], opt: u32, tag: &str) -> Lowered {
    super::set_vkback_host();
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
    let out = with_opt(opt, || lower_with(words, layout, vec![uav]));
    let out = out.unwrap_or_else(|e| panic!("{tag}: {e}"));
    probe_and_validate_spirv(&out, tag);
    out
}

fn calls(l: &Lowered, name: &str) -> usize {
    l.op_names.iter().filter(|n| *n == name).count()
}

/// `F16STEP` changes `v_add_f16`'s rounding on an AMD GPU only, and validates.
#[test]
fn f16_step_lowering_validates_on_amd_only() {
    // v_add_f16 v1, v0, v0
    let mut words = vec![0x6402_0100];
    words.extend(keep(1));
    words.push(S_ENDPGM);
    TEST_F16_NEAREST.set(Some(true));
    let arm = |opt: u32, amd: bool, tag: &str| {
        TEST_HOST_AMD.set(Some(amd));
        let l = lowered(&words, opt, tag);
        TEST_HOST_AMD.set(None);
        l
    };
    let before = arm(DEFAULT, true, "f16-before");
    let before_other = arm(DEFAULT, false, "f16-before-other-host");
    let after = arm(DEFAULT | F16STEP, true, "f16-after");
    let other = arm(DEFAULT | F16STEP, false, "f16-other-host");
    TEST_F16_NEAREST.set(None);
    // The halves sequence widens three halves back to compare them; the step one none.
    assert_eq!(calls(&after, "legacyF16ToF32") + 3, calls(&before, "legacyF16ToF32"));
    assert!(calls(&after, "unary.f32") > 0 && calls(&after, "binary.i32") > 0);
    assert_ne!(after.dxil, before.dxil);
    // INVARIANT (#261): without the bit the vendor changes nothing, and a GPU that is not
    // AMD's (NVIDIA, or one the process does not know) keeps the halves sequence with it,
    // byte for byte.
    assert_eq!(before_other.dxil, before.dxil);
    assert_eq!(other.dxil, before.dxil);
}

/// INVARIANT (#261): the vendor is a fact of its own. `set_vkback_host` (every vkback process,
/// every vendor) leaves it alone and its RDNA declaration does not stand in for it; only
/// `set_host_vendor_amd` moves it.
#[test]
fn the_vendor_is_said_apart_from_the_vkback_host() {
    use super::wave_analysis::host_is_amd;
    use super::{host_vendor_amd, set_host_vendor_amd, set_vkback_host, vendor_is_amd};
    // The parse of what vkback hands translate-dir (`{:04x}`).
    assert!(vendor_is_amd(Some("1002")) && vendor_is_amd(Some(" 0x1002 ")));
    for other in [None, Some(""), Some("10de"), Some("8086"), Some("amd"), Some("0")] {
        assert!(!vendor_is_amd(other), "{other:?}");
    }
    set_vkback_host();
    let was = host_vendor_amd();
    set_host_vendor_amd(true);
    set_vkback_host();
    assert!(host_vendor_amd() && host_is_amd(), "set_vkback_host reset the vendor");
    set_host_vendor_amd(false);
    set_vkback_host();
    assert!(!host_vendor_amd() && !host_is_amd(), "set_vkback_host declared AMD");
    set_host_vendor_amd(was);
}

/// `NORMDIV` changes every normalized format's load, and each validates.
#[test]
fn normalized_loads_without_division_validate() {
    // 8_UNORM, 8_SNORM, 16_16_SNORM, 10_11_11 UNORM/SNORM (11-bit codes take the
    // remainder path), 2_10_10_10 UNORM/SNORM, 8_8_8_8_UNORM, 16_16_16_16_UNORM.
    for format in [1u32, 2, 24, 30, 31, 50, 51, 56, 65] {
        let mut words = DESCRIPTOR.to_vec();
        // tbuffer_load_format_xyzw v[1:4], v0, s[4:7], 0 offen
        words.extend([0xE800_1000 | format << 19 | 3 << 16, 0x8001_0100]);
        for reg in 1..=4 {
            words.extend(keep(reg));
        }
        words.push(S_ENDPGM);
        let before = lowered(&words, DEFAULT, &format!("norm-before-{format}"));
        let after = lowered(&words, DEFAULT | NORMDIV, &format!("norm-after-{format}"));
        let (b, a) = (before.dxil.len(), after.dxil.len());
        assert!(a < b, "format {format}: {b} -> {a} bytes");
    }
}

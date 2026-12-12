//! Tests of `sse4a_thunk` (#271): semantics against the reference model, encoder / decoder
//! round trips, patch eligibility, the store sequence, unwind arithmetic, the site table, and
//! (on x86-64 Linux) the emitted thunks executed natively against the reference.

use super::*;

/// A deterministic xorshift stream for register values.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn regs(&mut self) -> [Xmm; 16] {
        std::array::from_fn(|_| [self.next(), self.next()])
    }
}

/// Every form, on registers `d` and `s`, with immediates `len` and `idx` where it has them.
fn forms(d: u8, s: u8, len: u8, idx: u8) -> [ConsoleOnly; 4] {
    [
        ConsoleOnly::Extrq {
            dst: d,
            src: None,
            len,
            idx,
        },
        ConsoleOnly::Extrq {
            dst: d,
            src: Some(s),
            len: 0,
            idx: 0,
        },
        ConsoleOnly::Insertq {
            dst: d,
            src: s,
            reg: false,
            len,
            idx,
        },
        ConsoleOnly::Insertq {
            dst: d,
            src: s,
            reg: true,
            len: 0,
            idx: 0,
        },
    ]
}

#[test]
fn the_encoder_and_the_decoder_agree_on_every_form_and_register() {
    for d in 0..16 {
        for s in 0..16 {
            for (len, idx) in [(0, 0), (1, 63), (63, 1), (16, 16), (0xff, 0xc0)] {
                for what in forms(d, s, len, idx) {
                    let code = encode(what).unwrap();
                    assert_eq!(
                        decode::decode(&code),
                        Some((what, code.len())),
                        "{code:02x?}"
                    );
                    // 66/F2, REX when a register is 8..15, 0F, op, ModRM, two immediates.
                    let (rex, imm) = match what {
                        ConsoleOnly::Extrq { src: None, .. } => (d >= 8, 2),
                        ConsoleOnly::Insertq { reg: false, .. } => (d >= 8 || s >= 8, 2),
                        _ => (d >= 8 || s >= 8, 0),
                    };
                    assert_eq!(code.len(), 4 + usize::from(rex) + imm, "{what:?}");
                }
            }
        }
    }
    // A prefix the CPU ignores in front still decodes to the same instruction.
    let code = [0x2e, 0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x10];
    assert_eq!(
        decode::decode(&code),
        Some((
            ConsoleOnly::Insertq {
                dst: 0,
                src: 1,
                reg: false,
                len: 8,
                idx: 16
            },
            7
        ))
    );
}

/// AMD's definitions on the low quadword, written out a second way: bit by bit.
fn extrq_bits(v: u64, len: u8, idx: u8) -> u64 {
    let len = if len & 63 == 0 {
        64
    } else {
        u32::from(len & 63)
    };
    let idx = u32::from(idx & 63);
    (0..len)
        .filter(|&b| idx + b < 64 && v >> (idx + b) & 1 == 1)
        .fold(0, |r, b| r | 1 << b)
}

fn insertq_bits(dst: u64, src: u64, len: u8, idx: u8) -> u64 {
    let len = if len & 63 == 0 {
        64
    } else {
        u32::from(len & 63)
    };
    let idx = u32::from(idx & 63);
    (0..len).filter(|&b| idx + b < 64).fold(dst, |r, b| {
        r & !(1 << (idx + b)) | (src >> b & 1) << (idx + b)
    })
}

/// `apply` follows the bit-by-bit model for every length and index (length 0 is 64; a field past
/// bit 63 is cut off, AMD's undefined case, as the trap path always did), keeps the destination's
/// high quadword and every other register, and reads only bits 5:0 / 13:8 of the fields.
#[test]
fn apply_is_the_reference_model_for_every_length_and_index() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for len in 0..=255u8 {
        for idx in (0..=255u8).step_by(3) {
            let x = rng.regs();
            let (d, s) = ((len % 16), (idx % 16));
            for what in forms(d, s, len, idx) {
                let mut y = x;
                assert!(apply(what, &mut y));
                let mut want = x;
                let (l, i) = match what {
                    ConsoleOnly::Extrq { src: Some(s), .. } => (
                        x[usize::from(s)][0] as u8,
                        (x[usize::from(s)][0] >> 8) as u8,
                    ),
                    ConsoleOnly::Insertq { reg: true, src, .. } => (
                        x[usize::from(src)][1] as u8,
                        (x[usize::from(src)][1] >> 8) as u8,
                    ),
                    _ => (len, idx),
                };
                want[usize::from(d)][0] = match what {
                    ConsoleOnly::Extrq { .. } => extrq_bits(x[usize::from(d)][0], l, i),
                    _ => insertq_bits(x[usize::from(d)][0], x[usize::from(s)][0], l, i),
                };
                assert_eq!(y, want, "{what:?}");
            }
        }
    }
    let mut x = [[0u64; 2]; 16];
    assert!(!apply(ConsoleOnly::Ud2, &mut x));
}

#[test]
fn eligibility_needs_five_bytes_and_room_for_a_trap_in_the_first_word() {
    let at = 0x1000;
    // insertq / extrq with immediates: 6 bytes, 7 with REX.
    assert!(plan(at, &[0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x10]).is_ok());
    assert!(plan(at, &[0x66, 0x41, 0x0f, 0x78, 0xc1, 0x08, 0x04]).is_ok());
    // Register forms: 4 bytes without REX (never: the jump would cover the next instruction,
    // here a RIP-relative load, `mov rax, [rip+0x10]`, which is never moved), 5 with it.
    let short = [0x66, 0x0f, 0x79, 0xca, 0x48, 0x8b, 0x05, 0x10, 0, 0, 0];
    assert_eq!(plan(at, &short), Err(Refusal::TooShort));
    assert_eq!(
        plan(at, &[0xf2, 0x0f, 0x79, 0xc1, 0xe8, 0, 0, 0, 0]),
        Err(Refusal::TooShort),
        "even before a call"
    );
    assert!(plan(at, &[0xf2, 0x45, 0x0f, 0x79, 0xc1]).is_ok());
    // The last byte of an aligned 16: no room for even the two-byte trap.
    assert_eq!(
        plan(at + 15, &[0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x10]),
        Err(Refusal::WordEnd)
    );
    assert!(plan(at + 14, &[0xf2, 0x0f, 0x78, 0xc1, 0x08, 0x10]).is_ok());
    // Not SSE4a, or not whole.
    assert_eq!(
        plan(at, &[0x0f, 0x0b, 0x90, 0x90, 0x90]),
        Err(Refusal::NotSse4a)
    );
    assert_eq!(
        plan(at, &[0x0f, 0x01, 0xfc, 0x90, 0x90]),
        Err(Refusal::NotSse4a)
    );
    assert_eq!(
        plan(at, &[0x66, 0x0f, 0x79, 0x00, 0x90]),
        Err(Refusal::NotSse4a),
        "a memory operand"
    );
    assert_eq!(
        plan(at, &[0xf2, 0x0f, 0x78, 0xc1, 0x08]),
        Err(Refusal::NotSse4a),
        "an immediate missing"
    );
}

/// The bytes a thread can find at `at` and run or trap on: the original instruction, `ud2`, or
/// the whole jump.
fn runnable_or_trapping(code: &[u8], original: (ConsoleOnly, usize), jump: [u8; 5]) -> bool {
    code.starts_with(&jump) || code.starts_with(&UD2) || decode::decode(code) == Some(original)
}

// INVARIANT (#271): checked here for every offset in a 16-byte word and every length.
#[test]
fn every_store_leaves_a_runnable_or_trapping_site() {
    for len in 5..=8 {
        for off in 0..16usize {
            let at = 0x4000 + off;
            // 5: a register form with REX; 6: immediates; 7: with REX; 8: and a segment prefix.
            let (what, prefix) = match len {
                5 => (
                    ConsoleOnly::Insertq {
                        dst: 8,
                        src: 9,
                        reg: true,
                        len: 0,
                        idx: 0,
                    },
                    None,
                ),
                6 => (
                    ConsoleOnly::Insertq {
                        dst: 3,
                        src: 4,
                        reg: false,
                        len: 9,
                        idx: 33,
                    },
                    None,
                ),
                7 => (
                    ConsoleOnly::Extrq {
                        dst: 12,
                        src: None,
                        len: 9,
                        idx: 33,
                    },
                    None,
                ),
                _ => (
                    ConsoleOnly::Extrq {
                        dst: 12,
                        src: None,
                        len: 9,
                        idx: 33,
                    },
                    Some(0x2e),
                ),
            };
            let mut code: Vec<u8> = prefix.into_iter().collect();
            code.extend(encode(what).unwrap());
            assert_eq!(code.len(), len);
            let code = code.as_slice();
            let Ok(original) = plan(at, code) else {
                assert_eq!(off, 15);
                continue;
            };
            // Memory around the site: neighbours (a branch target before, a RIP-relative
            // instruction after) must not change.
            let mut mem = vec![0x90u8; 64];
            let base = 0x4000 - 16;
            mem[16 + off..16 + off + len].copy_from_slice(code);
            mem[16 + off + len..16 + off + len + 7]
                .copy_from_slice(&[0x48, 0x8b, 0x05, 1, 2, 3, 4]);
            let before = mem.clone();
            let jump = jump(at, 0x7000_0000).unwrap();
            let stores = stores(at, jump).unwrap();
            assert_eq!(stores.len(), if off <= 11 { 2 } else { 3 }, "offset {off}");
            // Never over the live instruction: a trap goes down first.
            assert_eq!(
                stores[0],
                Store {
                    at,
                    bytes: UD2.to_vec()
                },
                "offset {off}"
            );
            for st in &stores {
                let word_at = st.at & !15;
                let word = u128::from_le_bytes(
                    mem[word_at - base..word_at - base + 16].try_into().unwrap(),
                );
                let new = store_into(word, word_at, st).expect("inside one word");
                mem[word_at - base..word_at - base + 16].copy_from_slice(&new.to_le_bytes());
                assert!(
                    runnable_or_trapping(&mem[16 + off..], original, jump),
                    "offset {off} after {st:?}"
                );
                for (k, (&a, &b)) in mem.iter().zip(&before).enumerate() {
                    if !(16 + off..16 + off + 5).contains(&k) {
                        assert_eq!(a, b, "byte {k} outside the jump changed");
                    }
                }
            }
            assert_eq!(&mem[16 + off..16 + off + 5], &jump);
        }
    }
    assert!(stores(0x400f, [0xe9, 0, 0, 0, 0]).is_none());
    assert!(
        store_into(
            0,
            0x4000,
            &Store {
                at: 0x400e,
                bytes: vec![0; 3]
            }
        )
        .is_none(),
        "leaves the word"
    );
}

#[test]
fn a_site_mid_patch_is_recognised_only_with_the_bytes_a_thread_can_fault_on() {
    let what = ConsoleOnly::Extrq {
        dst: 9,
        src: None,
        len: 7,
        idx: 3,
    };
    let code = encode(what).unwrap();
    let jump = [0xe9, 1, 2, 3, 4];
    let saved = (what, code.len());
    assert!(mid_patch(&code, saved, jump));
    assert!(mid_patch(&[0x0f, 0x0b, 0x41, 0x0f, 0x78], saved, jump));
    assert!(mid_patch(&[0xe9, 1, 2, 3, 4, 7, 3], saved, jump));
    assert!(
        !mid_patch(&[0xe9, 1, 2, 3, 5, 7, 3], saved, jump),
        "another jump"
    );
    let other = encode(ConsoleOnly::Extrq {
        dst: 9,
        src: None,
        len: 7,
        idx: 4,
    })
    .unwrap();
    assert!(
        !mid_patch(&other, saved, jump),
        "another instruction (the code was replaced)"
    );
}

#[test]
fn unwind_entries_are_indirect_and_relative_to_the_parent_s_base() {
    let base = 0x1_4000_0000usize;
    let entry = indirect_entry(base + 0x20_0000, base + 0x20_0040, base, base + 0x1000).unwrap();
    assert_eq!(entry, [0x20_0000, 0x20_0040, 0x1001]);
    assert!(
        indirect_entry(base - 0x100, base + 0x40, base, base + 0x1000).is_none(),
        "below the base"
    );
    assert!(
        indirect_entry(base + (1 << 32), base + (1 << 32) + 64, base, base + 0x1000).is_none(),
        "over 4 GiB"
    );
    assert!(
        indirect_entry(base + 64, base + 64, base, base + 0x1000).is_none(),
        "empty"
    );
    assert!(
        indirect_entry(base + 64, base + 128, base, base + 0x1002).is_none(),
        "a misaligned parent"
    );
    // `sub rsp, 0x28` is the 4-byte prologue of a function at rva 0x100.
    assert!(!past_prolog(base + 0x100, base, 0x100, 4));
    assert!(!past_prolog(base + 0x103, base, 0x100, 4));
    assert!(past_prolog(base + 0x104, base, 0x100, 4));
    assert!(
        !past_prolog(base + 0xff, base, 0x100, 0),
        "before the function"
    );
}

/// Two images and their arenas: an arena must lie in exactly one table's range.
#[test]
fn an_arena_is_placed_where_one_table_alone_holds_it() {
    let mb = 1 << 20;
    // Image A at 0x1_4000_0000 (16 MiB), its arena right above.
    let a = (0x1_4000_0000usize, 0x1_4100_0000usize, 0x1_4100_0000 + mb);
    assert!(arena_is_unambiguous(a.0, a.1, mb, &[]));
    // Image B right above A's arena: its arena above it is fine.
    assert!(arena_is_unambiguous(0x1_4200_0000, 0x1_4300_0000, mb, &[a]));
    // Image B between A and A's arena: B's range would hold A's arena.
    assert!(!arena_is_unambiguous(
        0x1_4080_0000,
        0x1_4200_0000,
        mb,
        &[a]
    ));
    // An arena inside A's range (below A's arena) for an image below A.
    assert!(!arena_is_unambiguous(
        0x1_3000_0000,
        0x1_4050_0000,
        mb,
        &[a]
    ));
    // Below A altogether, for an image below A.
    assert!(arena_is_unambiguous(0x1_3000_0000, 0x1_3100_0000, mb, &[a]));
}

#[test]
fn the_threshold_comes_from_the_switch_and_is_never_on_with_sse4a() {
    // INVARIANT (#271): unset is `auto`: on without SSE4a, a no-op with it.
    assert_eq!(threshold_from(None, false), AUTO_THRESHOLD, "Intel: auto is on");
    assert_eq!(threshold_from(None, true), 0, "AMD: auto is a no-op");
    assert_eq!(threshold_from(Some("auto"), false), AUTO_THRESHOLD);
    assert_eq!(threshold_from(Some(" Auto "), false), AUTO_THRESHOLD);
    assert_eq!(threshold_from(Some("auto"), true), 0);
    // `0` forces it off everywhere.
    assert_eq!(threshold_from(Some("0"), false), 0);
    assert_eq!(threshold_from(Some("0"), true), 0);
    // `1` and an explicit threshold force it on (without SSE4a).
    assert_eq!(threshold_from(Some("1"), false), 1);
    assert_eq!(threshold_from(Some("64"), false), 64);
    assert_eq!(threshold_from(Some(" 3 "), false), 3);
    // A typo is off, never a silent patch.
    assert_eq!(threshold_from(Some("on"), false), 0);
    assert_eq!(
        threshold_from(Some("64"), true),
        0,
        "an AMD CPU never traps: nothing to patch"
    );
    assert_eq!(threshold_from(Some("1"), true), 0);
}

#[test]
fn packing_keeps_every_field() {
    for d in [0, 7, 15] {
        for what in forms(d, 15 - d, 0xc5, 0x7f) {
            assert_eq!(unpack(pack(what, 7)), Some((what, 7)));
        }
    }
    assert_eq!(unpack(pack(ConsoleOnly::Ud2, 2)), None);
}

#[test]
fn a_site_is_claimed_once_at_its_threshold_and_emulated_from_what_was_saved() {
    let sites = Sites::<64>::new();
    let at = 0x5000;
    let what = ConsoleOnly::Insertq {
        dst: 1,
        src: 2,
        reg: false,
        len: 8,
        idx: 8,
    };
    let code = encode(what).unwrap();
    let mut claimed = 0;
    for n in 1..=10 {
        match sites.trap(at, &code, 4) {
            Trap::Emulate { what: w, len, then } => {
                assert_eq!((w, len), (what, code.len()));
                if let Then::Patch(site) = then {
                    assert_eq!(n, 4);
                    claimed += 1;
                    assert_eq!(site.state.load(Ordering::Relaxed), PATCHING);
                    site.set_jump([0xe9, 9, 9, 9, 9]);
                }
            }
            Trap::NotOurs => panic!("ours"),
        }
    }
    assert_eq!(claimed, 1);
    // Mid-patch: the `ud2` is emulated as the saved instruction; so is the finished jump.
    for bytes in [
        vec![0x0f, 0x0b, 0x0f, 0x78, 0xc1, 0x08, 0x08],
        vec![0xe9, 9, 9, 9, 9, 0x08],
    ] {
        let Trap::Emulate {
            what: w,
            then: Then::Nothing,
            ..
        } = sites.trap(at, &bytes, 4)
        else {
            panic!()
        };
        assert_eq!(w, what);
    }
    // A `ud2` anywhere else is not ours.
    assert!(matches!(
        sites.trap(at + 64, &[0x0f, 0x0b], 4),
        Trap::NotOurs
    ));
    // Off (threshold 0): emulated, never counted or claimed.
    let at2 = 0x6000;
    for _ in 0..100 {
        assert!(matches!(
            sites.trap(at2, &code, 0),
            Trap::Emulate {
                then: Then::Nothing,
                ..
            }
        ));
    }
    assert_eq!(sites.state(at2), None);
}

// INVARIANT (#271): a thread that read the `ud2` before a rollback is still emulated.
#[test]
fn a_site_refused_after_a_rolled_back_patch_still_emulates_the_ud2() {
    let sites = Sites::<64>::new();
    let at = 0x5800;
    let what = ConsoleOnly::Extrq {
        dst: 10,
        src: None,
        len: 0,
        idx: 63,
    };
    let code = encode(what).unwrap();
    let Trap::Emulate {
        then: Then::Patch(site),
        ..
    } = sites.trap(at, &code, 1)
    else {
        panic!("claimed at the first trap")
    };
    site.set_jump([0xe9, 5, 6, 7, 8]);
    // The patch wrote its `ud2`, a later store failed, the rollback restored the bytes: refused.
    site.state.store(REFUSED, Ordering::Release);
    let Trap::Emulate {
        what: w,
        len,
        then: Then::Nothing,
    } = sites.trap(at, &[0x0f, 0x0b, 0x78, 0xc2], 1)
    else {
        panic!("a stale ud2 is emulated as the saved instruction")
    };
    assert_eq!((w, len), (what, code.len()));
    // The restored instruction is emulated as always, never claimed again.
    assert!(matches!(
        sites.trap(at, &code, 1),
        Trap::Emulate {
            then: Then::Nothing,
            ..
        }
    ));
    // A site refused before any claim saved nothing: a `ud2` there is not ours.
    let short = [0x66, 0x0f, 0x79, 0xca];
    assert!(matches!(
        sites.trap(0x5900, &short, 1),
        Trap::Emulate {
            then: Then::Refused(Refusal::TooShort),
            ..
        }
    ));
    assert!(matches!(
        sites.trap(0x5900, &[0x0f, 0x0b], 1),
        Trap::NotOurs
    ));
}

#[test]
fn a_site_that_cannot_be_patched_is_refused_once() {
    let sites = Sites::<64>::new();
    let short = [0x66, 0x0f, 0x79, 0xca];
    let mut refused = 0;
    for _ in 0..10 {
        if let Trap::Emulate {
            then: Then::Refused(why),
            ..
        } = sites.trap(0x7000, &short, 2)
        {
            assert_eq!(why, Refusal::TooShort);
            refused += 1;
        }
    }
    assert_eq!(refused, 1);
    assert_eq!(sites.state(0x7000), Some(REFUSED));
}

#[test]
fn threads_faulting_together_claim_a_site_exactly_once() {
    static SITES: Sites<256> = Sites::new();
    let code = encode(ConsoleOnly::Extrq {
        dst: 0,
        src: None,
        len: 4,
        idx: 4,
    })
    .unwrap();
    let claims = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for k in 0..2000usize {
                    let at = 0x10_0000 + (k % 32) * 0x40;
                    if let Trap::Emulate {
                        then: Then::Patch(_),
                        ..
                    } = SITES.trap(at, &code, 100)
                    {
                        claims.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert_eq!(claims.load(Ordering::Relaxed), 32, "one claim per site");
}

#[test]
fn thunks_fit_their_room_and_end_in_a_jo_jno_pair() {
    let scratch = Scratch {
        lo: [0x1480, 0x1488, 0x1490],
        hi: [0x1498, 0x14a0, 0x14a8],
    };
    for d in 0..16 {
        for s in 0..16 {
            for what in forms(d, s, 13, 50) {
                for at in [0x10_0000usize, 0x10_0008] {
                    let t = thunk(what, at, 0x20_0000, &scratch).unwrap();
                    assert!(t.bytes.len() <= MAX_THUNK, "{what:?}: {}", t.bytes.len());
                    let tail = &t.bytes[t.code_len - 12..t.code_len];
                    assert_eq!(
                        (tail[0], tail[1], tail[6], tail[7]),
                        (0x0f, 0x80, 0x0f, 0x81)
                    );
                    for k in [2, 8] {
                        let rel = i32::from_le_bytes(tail[k..k + 4].try_into().unwrap());
                        assert_eq!(
                            (at + t.code_len - 12 + k + 4) as i64 + i64::from(rel),
                            0x20_0000
                        );
                    }
                }
            }
        }
    }
    assert!(thunk(ConsoleOnly::Rdpru, 0x1000, 0x2000, &scratch).is_none());
    assert!(
        thunk(forms(0, 1, 1, 1)[0], 0x1000, 0x9000_0000_0000, &scratch).is_none(),
        "out of reach"
    );
}

/// The thunks run natively against the reference: a harness loads all sixteen XMM registers,
/// the general registers and the flags from a state block, jumps into a thunk (as a patched
/// site does), and stores them all back where the thunk returns. `gs` points at a fake TEB, so
/// the very bytes a title thread runs are run here.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod native {
    use super::*;
    use std::arch::asm;

    /// A raw Linux system call (no libc in this crate).
    unsafe fn syscall(n: usize, a: [usize; 3]) -> isize {
        let ret: isize;
        // SAFETY: the caller passes a call and arguments valid for it.
        unsafe {
            asm!("syscall", inlateout("rax") n as isize => ret, in("rdi") a[0], in("rsi") a[1], in("rdx") a[2],
                in("r10") 0usize, in("r8") usize::MAX, in("r9") 0usize, lateout("rcx") _, lateout("r11") _, options(nostack));
        }
        ret
    }

    /// Anonymous memory for code: written while read-write, run while read-execute.
    struct Code {
        at: usize,
        len: usize,
    }

    impl Code {
        fn new(len: usize) -> Self {
            // SAFETY: mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0).
            let at = unsafe {
                let ret: isize;
                asm!("syscall", inlateout("rax") 9isize => ret, in("rdi") 0usize, in("rsi") len, in("rdx") 3usize,
                    in("r10") 0x22usize, in("r8") usize::MAX, in("r9") 0usize, lateout("rcx") _, lateout("r11") _, options(nostack));
                ret
            };
            assert!(at > 0, "mmap: {at}");
            Self {
                at: at as usize,
                len,
            }
        }

        fn write(&self, parts: &[(usize, &[u8])]) {
            // SAFETY: our own mapping: made writable, written inside, made executable.
            unsafe {
                assert_eq!(syscall(10, [self.at, self.len, 3]), 0);
                for (off, bytes) in parts {
                    assert!(off + bytes.len() <= self.len);
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        (self.at + off) as *mut u8,
                        bytes.len(),
                    );
                }
                assert_eq!(syscall(10, [self.at, self.len, 5]), 0);
            }
        }
    }

    impl Drop for Code {
        fn drop(&mut self) {
            // SAFETY: unmaps our own mapping, which nothing runs any more.
            unsafe { syscall(11, [self.at, self.len, 0]) };
        }
    }

    /// This thread's `gs` base pointed at `teb` until dropped.
    struct Gs(u64);

    impl Gs {
        fn set(teb: usize) -> Self {
            let mut old = 0u64;
            // SAFETY: arch_prctl(ARCH_GET_GS / ARCH_SET_GS); nothing in a Rust test uses `gs`.
            unsafe {
                assert_eq!(syscall(158, [0x1004, &raw mut old as usize, 0]), 0);
                assert_eq!(syscall(158, [0x1001, teb, 0]), 0, "arch_prctl(ARCH_SET_GS)");
            }
            Self(old)
        }
    }

    impl Drop for Gs {
        fn drop(&mut self) {
            // SAFETY: as in `set`: the base this thread had.
            unsafe { syscall(158, [0x1001, self.0 as usize, 0]) };
        }
    }

    #[repr(C, align(16))]
    struct State {
        xmm: [Xmm; 16],
        flags_in: u64,
        flags_out: u64,
        gpr_in: [u64; 16],
        gpr_out: [u64; 16],
        target: u64,
    }

    /// General registers the harness sets and checks: all but `rsp` and `rdi` (the state).
    const GPRS: [u8; 14] = [0, 1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15];
    /// The arithmetic flags (CF PF AF ZF SF OF).
    const FLAGS: u64 = 0x8d5;

    /// The harness (System V: the state in `rdi`) and the offset where thunks return to it.
    fn harness() -> (Vec<u8>, usize) {
        let mut c: Vec<u8> = vec![0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57];
        let mem = |c: &mut Vec<u8>, prefix: &[u8], rex: u8, op: &[u8], reg: u8, disp: u32| {
            c.extend(prefix);
            if rex != 0x40 {
                c.push(rex);
            }
            c.extend(op);
            c.push(0x80 | (reg & 7) << 3 | 7);
            c.extend(disp.to_le_bytes());
        };
        for k in 0..16u8 {
            mem(
                &mut c,
                &[0xf3],
                0x40 | (k >> 3) << 2,
                &[0x0f, 0x6f],
                k,
                16 * u32::from(k),
            ); // movdqu xmm, [rdi+]
        }
        for g in GPRS {
            mem(
                &mut c,
                &[],
                0x48 | (g >> 3) << 2,
                &[0x8b],
                g,
                272 + 8 * u32::from(g),
            ); // mov r64, [rdi+]
        }
        mem(&mut c, &[], 0x40, &[0xff], 6, 256); // push qword [rdi+256]
        c.push(0x9d); // popfq
        mem(&mut c, &[], 0x40, &[0xff], 4, 528); // jmp qword [rdi+528]
        let back = c.len();
        c.push(0x9c); // pushfq
        mem(&mut c, &[], 0x40, &[0x8f], 0, 264); // pop qword [rdi+264]
        for g in GPRS {
            mem(
                &mut c,
                &[],
                0x48 | (g >> 3) << 2,
                &[0x89],
                g,
                400 + 8 * u32::from(g),
            ); // mov [rdi+], r64
        }
        for k in 0..16u8 {
            mem(
                &mut c,
                &[0xf3],
                0x40 | (k >> 3) << 2,
                &[0x0f, 0x7f],
                k,
                16 * u32::from(k),
            ); // movdqu [rdi+], xmm
        }
        c.extend([
            0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5d, 0x5b, 0xc3,
        ]);
        (c, back)
    }

    /// Scratch slots scattered over a fake TEB's TLS slots, as TlsAlloc hands them out.
    const SCRATCH: Scratch = Scratch {
        lo: [0x1480 + 8 * 5, 0x1480 + 8 * 40, 0x1480 + 8 * 63],
        hi: [0x1480 + 8 * 2, 0x1480 + 8, 0x1480 + 8 * 17],
    };

    /// Runs each `(what, inputs)` through its own thunk and checks every input against `apply`.
    fn run(cases: &[(ConsoleOnly, Vec<[Xmm; 16]>)]) {
        let code = Code::new(8 << 20);
        let (h, back) = harness();
        let mut parts: Vec<(usize, Vec<u8>)> = vec![(0, h)];
        let mut off = 0x1000;
        let mut at = Vec::new();
        for (what, _) in cases {
            let t = thunk(*what, code.at + off, code.at + back, &SCRATCH).unwrap();
            at.push(code.at + off);
            let room = t.bytes.len().next_multiple_of(16);
            parts.push((off, t.bytes));
            off += room;
        }
        let refs: Vec<(usize, &[u8])> = parts.iter().map(|(o, b)| (*o, b.as_slice())).collect();
        code.write(&refs);
        let mut teb = vec![0xa5u8; 0x2000];
        let _gs = Gs::set(teb.as_mut_ptr() as usize);
        // SAFETY: the harness is System V code that keeps the callee-saved registers.
        let harness: extern "sysv64" fn(*mut State) = unsafe { std::mem::transmute(code.at) };
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for ((what, inputs), &thunk_at) in cases.iter().zip(&at) {
            for (n, x) in inputs.iter().enumerate() {
                let flags = if n % 2 == 0 {
                    0x202 | FLAGS
                } else {
                    0x202 | (rng.next() & FLAGS & !0x800)
                };
                let mut st = State {
                    xmm: *x,
                    flags_in: flags,
                    flags_out: 0,
                    gpr_in: std::array::from_fn(|_| rng.next()),
                    gpr_out: [0; 16],
                    target: thunk_at as u64,
                };
                harness(&mut st);
                let mut want = *x;
                apply(*what, &mut want);
                assert_eq!(st.xmm, want, "{what:?} on {x:x?}");
                assert_eq!(st.flags_out & FLAGS, flags & FLAGS, "{what:?}: flags");
                for g in GPRS {
                    assert_eq!(
                        st.gpr_out[usize::from(g)],
                        st.gpr_in[usize::from(g)],
                        "{what:?}: register {g}"
                    );
                }
            }
        }
    }

    /// Immediate forms: every length and index (raw bytes, so 0 is 64, and bits 7:6 set as
    /// well), across register pairs including `insertq x, x` and xmm8..15.
    #[test]
    fn thunks_match_the_trap_path_for_every_immediate() {
        let pairs = [
            (0, 1),
            (1, 0),
            (3, 3),
            (8, 9),
            (15, 0),
            (2, 13),
            (14, 14),
            (7, 8),
        ];
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let mut cases = Vec::new();
        for len in 0..64u8 {
            for idx in 0..64u8 {
                let (d, s) = pairs[usize::from(len ^ idx) % pairs.len()];
                let (l, i) = if (len + idx) % 5 == 0 {
                    (len | 0xc0, idx | 0x40)
                } else {
                    (len, idx)
                };
                for what in [forms(d, s, l, i)[0], forms(d, s, l, i)[2]] {
                    cases.push((what, vec![rng.regs(), rng.regs()]));
                }
            }
        }
        run(&cases);
    }

    /// Register forms: one thunk per register pair (all 256), each run with fields covering every
    /// length and index (and junk in the bits the instruction ignores).
    #[test]
    fn thunks_match_the_trap_path_for_fields_in_a_register() {
        let mut rng = Rng(0x0dd_b1a5_e5ba_d5e7);
        let mut cases = Vec::new();
        for d in 0..16u8 {
            for s in 0..16u8 {
                for (k, what) in [forms(d, s, 0, 0)[1], forms(d, s, 0, 0)[3]]
                    .into_iter()
                    .enumerate()
                {
                    let full = d == 5 && s == 11;
                    let n = if full { 64 * 64 } else { 48 };
                    let inputs = (0..n)
                        .map(|j| {
                            let mut x = rng.regs();
                            let (len, idx) = if full {
                                (j / 64, j % 64)
                            } else {
                                (rng.next() % 64, rng.next() % 64)
                            };
                            let junk = rng.next() & !0x3f3f;
                            let fields = junk | len | idx << 8;
                            x[usize::from(s)][k] = fields;
                            x
                        })
                        .collect();
                    cases.push((what, inputs));
                }
            }
        }
        run(&cases);
    }
}

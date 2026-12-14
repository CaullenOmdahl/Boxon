//! Generic frame-rate patching engine (`BOXON_FRAME_INTERVAL_MS`, off without
//! it or an overlay `fps_limit`).
//!
//! Zero target binary RVAs, `.text` slices, or titles are hardcoded here;
//! callers pass [`Site`] descriptors and optional live frame-time RVAs loaded
//! from an external `TitleProfile`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// Live FPS values read by patched sites (`0` = uncapped for `LIVE_TITLE_FPS`,
/// `1000` for `LIVE_SIM_FPS`).
static LIVE_TITLE_FPS: AtomicU32 = AtomicU32::new(30);
static LIVE_SIM_FPS: AtomicU32 = AtomicU32::new(30);
#[cfg_attr(not(windows), allow(dead_code))]
static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
#[cfg_attr(not(windows), allow(dead_code))]
static LIVE_FRAME_US_RVA: AtomicUsize = AtomicUsize::new(0);
#[cfg_attr(not(windows), allow(dead_code))]
static SITES_PATCHED: AtomicBool = AtomicBool::new(false);

/// The switch: interval in milliseconds our frame clock ticks at
/// (`boxon-gpu`/`boxon-gpu-vk`), 0 for no wait at all. Falls back to
/// `overlay.conf` `fps_limit` if the env switch is unset.
pub fn asked_interval_ms() -> Option<f64> {
    if let Ok(spec) = boxon_core::env::var_result("BOXON_FRAME_INTERVAL_MS") {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("native") || trimmed.eq_ignore_ascii_case("title") {
            return None;
        }
        let ms = parse_interval_ms(trimmed);
        if ms.is_none() {
            eprintln!(
                "Boxon: BOXON_FRAME_INTERVAL_MS={spec}: expected milliseconds from 0 (no wait) to 1000"
            );
        }
        return ms;
    }
    let fps = boxon_core::live_config::load_overlay_defaults().fps_limit?;
    Some(if fps == 0 {
        0.0
    } else {
        1000.0 / f64::from(fps)
    })
}

/// `16.667` -> `16.667`; `0` is allowed (no wait), more than a second is not.
pub fn parse_interval_ms(spec: &str) -> Option<f64> {
    spec.trim()
        .parse::<f64>()
        .ok()
        .filter(|ms| ms.is_finite() && (0.0..=1000.0).contains(ms))
}

/// Target frame rate for an interval: `1000 / ms` rounded (`16.667` -> `60`,
/// `8.333` -> `120`, `33.333` -> `30`), `0` for no wait. `BOXON_TITLE_FPS=<rate>`
/// overrides it outright, while `"off"` leaves the target binary untouched.
pub fn title_rate(interval_ms: f64, title_fps: Option<&str>) -> Option<u32> {
    match title_fps.map(str::trim) {
        Some("off") => None,
        Some(rate) => rate.parse::<u32>().ok().filter(|r| *r <= 1000),
        None if interval_ms <= 0.0 => Some(0),
        None => Some(((1000.0 / interval_ms).round() as u32).clamp(1, 1000)),
    }
}

/// Frame time derived from a rate, in microseconds (single-precision division, truncated).
pub fn title_frame_us(rate: u32) -> u32 {
    let clamped = if rate == 0 || rate >= 1000 { 1000 } else { rate };
    (1_000_000.0_f32 / clamped as f32) as u32
}

/// Swapchain frame interval corresponding to `rate`, in microseconds, on a
/// 60 Hz or 120 Hz display.
pub fn title_interval_us(rate: u32, display_120: bool) -> u32 {
    const TABLE: [[u32; 5]; 2] = [
        [16667, 16667, 33333, 50000, 66667],
        [8333, 8333, 16667, 25000, 33333],
    ];
    let fps = (1_000_000.0_f32 / title_frame_us(rate) as f32) as u32 & 0xffff;
    let display = if display_120 { 120 } else { 60 };
    let index = if fps <= display {
        (display / fps.max(1)).min(4)
    } else {
        1
    };
    TABLE[usize::from(display_120)][index as usize]
}

/// A setting read site to patch: image offset, instruction kind, expected
/// bytes, and (for `SimRate`) offset from site start to the `vcvtsi2ss` resume
/// instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    pub at: usize,
    pub kind: Kind,
    pub bytes: Vec<u8>,
    pub sim_resume_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Setting load (`mov eax, [reg+disp]`) replaced by `mov eax, rate ; nop` (6 bytes)
    /// or a jump to a live-atomic stub.
    Load,
    /// Simulation step rate check replaced by `mov eax, rate ; jmp rel8` or a live-atomic load.
    SimRate,
}

/// Static replacement bytes for a [`Site`] at `rate`.
pub fn replacement(kind: Kind, rate: u32, sim_resume_offset: usize) -> Option<Vec<u8>> {
    match kind {
        // mov eax, rate ; nop
        Kind::Load => {
            let r = rate.to_le_bytes();
            Some(vec![0xb8, r[0], r[1], r[2], r[3], 0x90])
        }
        // mov eax, rate ; jmp rel8 to sim_resume_offset
        Kind::SimRate => {
            let disp = sim_resume_offset
                .checked_sub(7)
                .and_then(|d| i8::try_from(d).ok())?;
            let r = (if rate == 0 { 1000 } else { rate }).to_le_bytes();
            Some(vec![0xb8, r[0], r[1], r[2], r[3], 0xeb, disp as u8])
        }
    }
}

/// Live `SimRate` replacement: loads `LIVE_SIM_FPS` from `fps_addr` into `eax`,
/// jumps to `sim_resume_offset`, and pads the remainder with NOPs.
pub fn sim_rate_live_code_at(fps_addr: usize, sim_resume_offset: usize) -> Option<Vec<u8>> {
    let jmp_disp = sim_resume_offset
        .checked_sub(14)
        .and_then(|d| i8::try_from(d).ok())?;
    let mut c = Vec::with_capacity(sim_resume_offset);
    c.extend([0x48, 0xb8]); // mov rax, fps_addr
    c.extend((fps_addr as u64).to_le_bytes());
    c.extend([0x8b, 0x00]); // mov eax, [rax]
    c.extend([0xeb, jmp_disp as u8]); // jmp to sim_resume_offset
    c.resize(sim_resume_offset, 0x90);
    Some(c)
}

/// Live `Load` stub and 6-byte site jump (`jmp rel32 ; nop`) reading `LIVE_TITLE_FPS` at `fps_addr`.
pub fn load_live_code(at: usize, stub_addr: usize, fps_addr: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    let jmp_to_stub = i32::try_from(stub_addr as i64 - (at as i64 + 5)).ok()?;
    let mut site_code = vec![0xe9];
    site_code.extend(jmp_to_stub.to_le_bytes());
    site_code.push(0x90);

    let mut stub = Vec::with_capacity(17);
    stub.extend([0x48, 0xb8]); // mov rax, fps_addr
    stub.extend((fps_addr as u64).to_le_bytes());
    stub.extend([0x8b, 0x00]); // mov eax, [rax]
    let back_from = stub_addr + stub.len();
    let jmp_back = i32::try_from((at + 6) as i64 - (back_from as i64 + 5)).ok()?;
    stub.push(0xe9);
    stub.extend(jmp_back.to_le_bytes());
    Some((site_code, stub))
}

fn set_live_fps_values(rate: u32) {
    LIVE_TITLE_FPS.store(rate, Ordering::Relaxed);
    let sim = if rate == 0 || rate >= 1000 { 1000 } else { rate };
    LIVE_SIM_FPS.store(sim, Ordering::Relaxed);
}

/// Updates the live FPS target mid-scene (`0` = uncapped).
pub fn set_live_fps(fps: u32) {
    set_live_fps_values(fps);
    #[cfg(windows)]
    if SITES_PATCHED.load(Ordering::Acquire) {
        let base = IMAGE_BASE.load(Ordering::Acquire);
        let frame_us_rva = LIVE_FRAME_US_RVA.load(Ordering::Acquire);
        if base != 0 && frame_us_rva != 0 {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
                VirtualQuery,
            };
            let target = (base + frame_us_rva) as *mut u32;
            // SAFETY: zeroed MEMORY_BASIC_INFORMATION is valid before VirtualQuery.
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: querying the mapped target data page before writing `frame_us`.
            let ok = unsafe {
                VirtualQuery(target.cast(), &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) != 0
            };
            if ok
                && mbi.State == MEM_COMMIT
                && matches!(mbi.Protect & 0xff, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
            {
                let us = title_frame_us(fps);
                // SAFETY: `target` is inside a committed writable page of the mapped image.
                unsafe { target.write_volatile(us) };
            }
        }
    }
}

/// Returns the currently active live title FPS value (`0` = uncapped).
pub fn live_fps() -> u32 {
    LIVE_TITLE_FPS.load(Ordering::Relaxed)
}

/// Ensures caller-supplied frame-rate sites are patched to read the live atomics
/// even when `BOXON_FRAME_INTERVAL_MS` was not set at boot.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn ensure_live_patched(
    base: usize,
    size: usize,
    sites: &[Site],
    frame_us_rva: Option<usize>,
    default_fps: u32,
) {
    if !sites.is_empty() && !SITES_PATCHED.load(Ordering::Acquire) {
        // SAFETY: caller guarantees the image is mapped and idle.
        unsafe { apply(base, size, default_fps, sites, frame_us_rva, true) };
    }
}

/// What became of a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Returns `true` when `there` matches either `site.bytes` (unpatched) or a
/// known static/live patch emitted for `site.kind` with unchanged trailing bytes.
pub fn site_matches_expected_or_patched(site: &Site, there: &[u8]) -> bool {
    if there == site.bytes {
        return true;
    }
    if there.len() != site.bytes.len() {
        return false;
    }
    match site.kind {
        Kind::Load => {
            site.bytes.len() >= 6
                && there[6..] == site.bytes[6..]
                && matches!((there[0], there[5]), (0xb8, 0x90) | (0xe9, 0x90))
        }
        Kind::SimRate => {
            let resume = site.sim_resume_offset;
            if resume < 14 || resume > site.bytes.len() {
                return false;
            }
            let Ok(static_disp) = i8::try_from(resume as isize - 7) else {
                return false;
            };
            let Ok(live_disp) = i8::try_from(resume as isize - 14) else {
                return false;
            };
            there[resume..] == site.bytes[resume..]
                && ((there[0] == 0xb8
                    && there[5..7] == [0xeb, static_disp as u8]
                    && there[7..resume] == site.bytes[7..resume])
                    || (there[0..2] == [0x48, 0xb8]
                        && there[10..14] == [0x8b, 0x00, 0xeb, live_disp as u8]
                        && there[14..resume].iter().all(|&b| b == 0x90)))
        }
    }
}

/// Patches `sites` in the image of `size` bytes at `base` to load `rate` (or
/// read live atomics when `live` is `true`).
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(
    base: usize,
    size: usize,
    rate: u32,
    sites: &[Site],
    frame_us_rva: Option<usize>,
    live: bool,
) -> Vec<Patched> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if sites.is_empty() {
        return Vec::new();
    }

    let mut stub_cursor = if live {
        IMAGE_BASE.store(base, Ordering::Release);
        LIVE_FRAME_US_RVA.store(frame_us_rva.unwrap_or(0), Ordering::Release);
        set_live_fps_values(rate);
        boxon_core::live_config::register_fps_hook(set_live_fps);
        crate::console_insn::near(base + sites[0].at)
            .map(|p| (p, p + crate::console_insn::STUBS_LEN))
    } else {
        None
    };

    let mut any_done = false;
    let out: Vec<Patched> = sites
        .iter()
        .map(|site| {
            let code_opt = if live {
                match site.kind {
                    Kind::SimRate => {
                        sim_rate_live_code_at(&raw const LIVE_SIM_FPS as usize, site.sim_resume_offset)
                    }
                    Kind::Load => {
                        let fps_addr = &raw const LIVE_TITLE_FPS as usize;
                        if let Some((cur, end)) = stub_cursor
                            && let Some((site_code, stub)) =
                                load_live_code(base + site.at, cur, fps_addr)
                            && cur + stub.len() <= end
                        {
                            // SAFETY: `cur` is inside RWX memory allocated by `console_insn::near`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    stub.as_ptr(),
                                    cur as *mut u8,
                                    stub.len(),
                                );
                                FlushInstructionCache(
                                    GetCurrentProcess(),
                                    cur as *const _,
                                    stub.len(),
                                );
                            }
                            stub_cursor = Some((cur + stub.len(), end));
                            Some(site_code)
                        } else {
                            replacement(site.kind, rate, site.sim_resume_offset)
                        }
                    }
                }
            } else {
                replacement(site.kind, rate, site.sim_resume_offset)
            };
            let done = (|| {
                let Some(code) = code_opt else {
                    return Patched::Failed("invalid site layout");
                };
                let len = code.len();
                if site.bytes.len() < len
                    || site
                        .at
                        .checked_add(site.bytes.len())
                        .is_none_or(|end| end > size)
                {
                    return Patched::Failed("outside the image");
                }
                let at = base + site.at;
                // SAFETY: inside the mapped image (checked above).
                let there = unsafe { std::slice::from_raw_parts(at as *const u8, site.bytes.len()) };
                if !site_matches_expected_or_patched(site, there) {
                    return Patched::Differs;
                }
                let mut old = 0;
                // SAFETY: the load's bytes, made writable for this and put
                // back; nothing runs them yet.
                unsafe {
                    if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                        return Patched::Failed("Windows would not make it writable");
                    }
                    std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, len);
                    VirtualProtect(at as *const _, len, old, &mut old);
                    FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
                }
                Patched::Done
            })();
            if done == Patched::Done {
                any_done = true;
            }
            let offset = format_args!("{:#x}", site.at);
            match done {
                Patched::Done => tracing::info!(
                    site = %offset,
                    kind = ?site.kind,
                    rate,
                    "frame rate: setting load patched (BOXON_FRAME_INTERVAL_MS)"
                ),
                Patched::Differs => tracing::warn!(
                    site = %offset,
                    "frame rate: not patched, bytes at site do not match expected profile"
                ),
                Patched::Failed(why) => tracing::warn!(site = %offset, why, "frame rate: not patched"),
            }
            done
        })
        .collect();
    if live && any_done {
        SITES_PATCHED.store(true, Ordering::Release);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_load_site(at: usize) -> Site {
        // mov eax, [rdi+0x20] ; nop ; nop ; mov [rip+0], eax
        Site {
            at,
            kind: Kind::Load,
            bytes: vec![
                0x8b, 0x47, 0x20, 0x90, 0x90, 0x90, // 6 bytes replaced
                0x89, 0x05, 0x00, 0x00, 0x00, 0x00, // trailing preserved
            ],
            sim_resume_offset: 0,
        }
    }

    fn synthetic_sim_site(at: usize) -> Site {
        // cmp dword [rax+0x20], 0 (7 bytes)
        // je +6 (2 bytes -> jumps to +15? No, +9..+15 is 6 bytes mov)
        // nop ; nop ; nop ; nop ; nop (5 bytes -> offset 14)
        // mov eax, [rax+0x20] (6 bytes -> offset 20)
        // vcvtsi2ss xmm0, xmm0, rax (5 bytes -> total 25)
        Site {
            at,
            kind: Kind::SimRate,
            bytes: vec![
                0x83, 0xb8, 0x20, 0x00, 0x00, 0x00, 0x00, // cmp dword [rax+0x20], 0
                0x74, 0x05, // je +5 (to mov eax, [rax+0x20])
                0x90, 0x90, 0x90, 0x90, 0x90, // 5 nops
                0x8b, 0x80, 0x20, 0x00, 0x00, 0x00, // mov eax, [rax+0x20]
                0xc4, 0xe1, 0xfa, 0x2a, 0xc0, // vcvtsi2ss xmm0, xmm0, rax
            ],
            sim_resume_offset: 20,
        }
    }

    #[test]
    fn intervals_and_rates() {
        assert_eq!(parse_interval_ms("16.667"), Some(16.667));
        assert_eq!(parse_interval_ms(" 0 "), Some(0.0));
        assert_eq!(parse_interval_ms("-1"), None);
        assert_eq!(parse_interval_ms("fast"), None);
        assert_eq!(parse_interval_ms("1001"), None);
        assert_eq!(title_rate(16.667, None), Some(60));
        assert_eq!(title_rate(8.333, None), Some(120));
        assert_eq!(title_rate(33.333, None), Some(30));
        assert_eq!(title_rate(0.0, None), Some(0));
        assert_eq!(title_rate(0.5, None), Some(1000));
        assert_eq!(title_rate(16.667, Some("off")), None);
        assert_eq!(title_rate(0.0, Some("90")), Some(90));
        assert_eq!(title_rate(0.0, Some("lots")), None);
    }

    #[test]
    fn computed_frame_and_swapchain_intervals() {
        assert_eq!(title_frame_us(30), 33333);
        assert_eq!(title_frame_us(60), 16666);
        assert_eq!(title_frame_us(0), 1000);
        assert_eq!(title_frame_us(5000), 1000);
        assert_eq!(title_interval_us(30, false), 33333);
        assert_eq!(title_interval_us(30, true), 33333);
        assert_eq!(title_interval_us(40, true), 25000);
        assert_eq!(title_interval_us(60, false), 16667);
        assert_eq!(title_interval_us(60, true), 16667);
        assert_eq!(title_interval_us(120, true), 8333);
        assert_eq!(title_interval_us(120, false), 16667);
        assert_eq!(title_interval_us(0, false), 16667);
        assert_eq!(title_interval_us(0, true), 8333);
        assert_eq!(title_interval_us(20, false), 50000);
    }

    #[test]
    fn replacements_match_expected_encodings() {
        assert_eq!(
            replacement(Kind::Load, 60, 0).unwrap(),
            [0xb8, 60, 0, 0, 0, 0x90]
        );
        let sim = replacement(Kind::SimRate, 60, 20).unwrap();
        assert_eq!(sim.len() + usize::from(sim[6]), 20);
        assert_eq!(
            replacement(Kind::SimRate, 0, 20).unwrap()[1..5],
            1000u32.to_le_bytes()
        );
    }

    #[cfg(windows)]
    #[test]
    fn sites_take_the_rate_and_others_are_left_alone() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: allocates private RWX memory for synthetic test.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!place.is_null());

            let load_site = synthetic_load_site(0x100);
            std::ptr::copy_nonoverlapping(
                load_site.bytes.as_ptr(),
                place.add(0x100),
                load_site.bytes.len(),
            );

            let mut mismatch = load_site.bytes.clone();
            mismatch[2] = 0x24;
            std::ptr::copy_nonoverlapping(mismatch.as_ptr(), place.add(0x200), mismatch.len());

            let settings = [30u32; 0x20];
            let sim_site = synthetic_sim_site(0);
            let mut f = vec![0x48, 0xb8];
            f.extend((settings.as_ptr() as u64).to_le_bytes());
            let window_at = f.len();
            f.extend(&sim_site.bytes);
            f.push(0xc3);
            std::ptr::copy_nonoverlapping(f.as_ptr(), place.add(0x300), f.len());

            let mine = [
                load_site.clone(),
                Site {
                    at: 0x200,
                    ..load_site.clone()
                },
                Site {
                    at: 0x300 + window_at,
                    ..sim_site
                },
                Site {
                    at: 0xfff8,
                    ..load_site.clone()
                },
            ];
            let done = apply(place as usize, 0x10000, 60, &mine, None, false);
            assert_eq!(done[..3], [Patched::Done, Patched::Differs, Patched::Done]);
            assert!(matches!(done[3], Patched::Failed(_)));

            let after = std::slice::from_raw_parts(place.add(0x100), load_site.bytes.len());
            assert_eq!(after[..6], replacement(Kind::Load, 60, 0).unwrap()[..]);
            assert_eq!(after[6..], load_site.bytes[6..]);
            assert_eq!(
                std::slice::from_raw_parts(place.add(0x200), mismatch.len()),
                &mismatch[..]
            );
            let rate: extern "system" fn() -> f32 = std::mem::transmute(place.add(0x300));
            assert_eq!(rate(), 60.0);
            VirtualFree(place.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn live_frame_rate_codes_and_updates() {
        let sim = sim_rate_live_code_at(0x1234_5678_9abc_def0, 20).unwrap();
        assert_eq!(sim.len(), 20);
        assert_eq!(&sim[..2], &[0x48, 0xb8]);
        assert_eq!(&sim[2..10], &0x1234_5678_9abc_def0u64.to_le_bytes());
        assert_eq!(&sim[10..14], &[0x8b, 0x00, 0xeb, 0x06]);
        assert_eq!(&sim[14..], &[0x90; 6]);

        let (site_code, stub) = load_live_code(0x1000, 0x2000, 0xaaaa_bbbb_cccc_dddd).unwrap();
        assert_eq!(site_code.len(), 6);
        assert_eq!(site_code[0], 0xe9);
        assert_eq!(site_code[5], 0x90);
        assert_eq!(
            i32::from_le_bytes(site_code[1..5].try_into().unwrap()),
            0x2000 - 0x1005
        );
        assert_eq!(stub[stub.len() - 5], 0xe9);
        let back_disp = i32::from_le_bytes(stub[stub.len() - 4..].try_into().unwrap());
        assert_eq!(0x2000 + stub.len() as i64 + i64::from(back_disp), 0x1006);

        set_live_fps(60);
        assert_eq!(live_fps(), 60);
        assert_eq!(LIVE_SIM_FPS.load(Ordering::Relaxed), 60);
        set_live_fps(0);
        assert_eq!(live_fps(), 0);
        assert_eq!(LIVE_SIM_FPS.load(Ordering::Relaxed), 1000);
    }

    #[test]
    fn site_matches_expected_or_patched_accepts_and_rejects() {
        let load = synthetic_load_site(0x1000);
        assert!(site_matches_expected_or_patched(&load, &load.bytes));

        let mut static_patched = load.bytes.clone();
        let rep = replacement(Kind::Load, 60, 0).unwrap();
        static_patched[..rep.len()].copy_from_slice(&rep);
        assert!(site_matches_expected_or_patched(&load, &static_patched));

        let (live_code, _) = load_live_code(0x1000, 0x2000, 0xdead_beef).unwrap();
        let mut live_patched = load.bytes.clone();
        live_patched[..live_code.len()].copy_from_slice(&live_code);
        assert!(site_matches_expected_or_patched(&load, &live_patched));

        let mut bad_tail = static_patched.clone();
        *bad_tail.last_mut().unwrap() ^= 0xff;
        assert!(!site_matches_expected_or_patched(&load, &bad_tail));

        let mut bad_opcode = static_patched.clone();
        bad_opcode[0] = 0x90;
        assert!(!site_matches_expected_or_patched(&load, &bad_opcode));

        let mut bad_nop = live_patched.clone();
        bad_nop[5] = 0x00;
        assert!(!site_matches_expected_or_patched(&load, &bad_nop));

        assert!(!site_matches_expected_or_patched(
            &load,
            &load.bytes[..load.bytes.len() - 1]
        ));

        let sim = synthetic_sim_site(0x2000);
        assert!(site_matches_expected_or_patched(&sim, &sim.bytes));

        let mut sim_static = sim.bytes.clone();
        let rep = replacement(Kind::SimRate, 120, sim.sim_resume_offset).unwrap();
        sim_static[..rep.len()].copy_from_slice(&rep);
        assert!(site_matches_expected_or_patched(&sim, &sim_static));

        let mut sim_live = sim.bytes.clone();
        let live = sim_rate_live_code_at(0x1234_5678_9abc_def0, sim.sim_resume_offset).unwrap();
        sim_live[..live.len()].copy_from_slice(&live);
        assert!(site_matches_expected_or_patched(&sim, &sim_live));

        let mut sim_bad_tail = sim_live.clone();
        sim_bad_tail[24] ^= 0xff;
        assert!(!site_matches_expected_or_patched(&sim, &sim_bad_tail));

        let mut sim_bad_mid = sim_static.clone();
        sim_bad_mid[10] ^= 0xff;
        assert!(!site_matches_expected_or_patched(&sim, &sim_bad_mid));

        let mut sim_bad_static_op = sim_static;
        sim_bad_static_op[5] = 0x90;
        assert!(!site_matches_expected_or_patched(&sim, &sim_bad_static_op));

        let mut sim_bad_live_op = sim_live.clone();
        sim_bad_live_op[10] = 0x90;
        assert!(!site_matches_expected_or_patched(&sim, &sim_bad_live_op));

        let mut sim_bad_live_nop = sim_live;
        sim_bad_live_nop[19] = 0xcc;
        assert!(!site_matches_expected_or_patched(&sim, &sim_bad_live_nop));
    }

    #[test]
    fn site_matches_expected_or_patched_accepts_exact_6_byte_load() {
        let site = Site {
            at: 0x1000,
            kind: Kind::Load,
            bytes: vec![0x8b, 0x47, 0x20, 0x90, 0x90, 0x90],
            sim_resume_offset: 0,
        };
        assert!(site_matches_expected_or_patched(&site, &site.bytes));

        let rep = replacement(Kind::Load, 60, 0).unwrap();
        assert_eq!(rep.len(), 6);
        assert!(site_matches_expected_or_patched(&site, &rep));

        let (live_code, _) = load_live_code(0x1000, 0x2000, 0xdead_beef).unwrap();
        assert_eq!(live_code.len(), 6);
        assert!(site_matches_expected_or_patched(&site, &live_code));

        let mut bad = rep;
        bad[5] = 0xcc;
        assert!(!site_matches_expected_or_patched(&site, &bad));
    }

    #[test]
    fn sim_rate_rejects_usize_max_offset() {
        assert!(replacement(Kind::SimRate, 60, usize::MAX).is_none());
        assert!(sim_rate_live_code_at(0x1000, usize::MAX).is_none());
    }

    #[test]
    fn parse_interval_ms_accepts_bounds_and_rejects_non_numeric() {
        assert_eq!(parse_interval_ms("0"), Some(0.0));
        assert_eq!(parse_interval_ms("16.667"), Some(16.667));
        assert_eq!(parse_interval_ms("native"), None);
    }
}

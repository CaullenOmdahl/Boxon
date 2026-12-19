//! Wine `RtlWaitOnAddress` timeout/wake race workaround (Wine bug 60682, fixed in wine-11.20).
//!
//! Wine before 11.20 keeps each waiter's wait entry on the waiting thread's stack and
//! links it into one of the process-wide futex queues. On wake it can clear the entry's
//! address before removing the entry from the queue; a waiter whose timeout expires in
//! that window reads NULL, returns without unlinking, and its stack slot is reused while
//! the waker is still unlinking. The reused bytes corrupt the queue list. The v0.17.5
//! crash report showed the exact signature: a queue link of `0xfffffffffffffffe`, so
//! `RtlWakeAddressSingle`'s `mov 0x10(%rax)` faulted at `0xe`, called from Boxon's
//! `audio::submit` -> `Thread::unpark` -> `WakeByAddressSingle` for the XMA decoder's
//! 2 ms `park_timeout` loop.
//!
//! Boxon cannot depend on a Wine upgrade (stock Wine 8/9/10+ is a supported fallback), so
//! under Wine this module forces the waiter's post-wait path through the queue lock.
//! `RtlWaitOnAddress` normally tests the entry address without the lock and skips taking
//! it when the address is NULL; rewriting that conditional jump to an unconditional jump
//! makes the waiter take the lock and recheck, which cannot return while the waker still
//! owns the entry. The rewrite is sound on fixed Wine too (it only takes a lock that the
//! recheck already handles).
//!
//! The scanner finds every direct call to `NtWaitForAlertByThreadId` in ntdll's `.text`
//! (both `RtlWaitOnAddress` and its internal clones) and, within the following bytes, the
//! entry-address test (`test r64, r64` or `cmp qword ptr [...], 0`) plus its `jne`; only
//! sites that match are patched, and native Windows (`ntdll` has no `wine_get_version`)
//! is untouched.
//!
//! **Switch.** `BOXON_WINE_WAIT_PATCH=0` disables the patch (A/B and diagnostics); default
//! on.

/// Queue-lock precheck branch after `NtWaitForAlertByThreadId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Precheck {
    /// `jne rel8` (`0x75`, taken -> lock path), opcode at this offset in `.text`.
    ShortJne(usize),
    /// `jne rel32` (`0x0f 0x85`, taken -> lock path), first opcode byte at this offset.
    NearJne(usize),
    /// `je rel8` (`0x74`, not taken -> lock path), opcode at this offset in `.text`.
    ShortJe(usize),
    /// `je rel32` (`0x0f 0x84`, not taken -> lock path), first opcode byte at this offset.
    NearJe(usize),
}

impl Precheck {
    /// Byte offset of the branch opcode in the scanned code.
    #[cfg(windows)]
    pub(crate) fn offset(self) -> usize {
        match self {
            Self::ShortJne(at) | Self::ShortJe(at) | Self::NearJne(at) | Self::NearJe(at) => at,
        }
    }
}

/// The entry-address test before a short `jne` at `at`: `test r64, r64` (`48 85 modrm`,
/// mod=11), emitted by GCC for the loaded pointer.
fn test64_before(code: &[u8], at: usize) -> bool {
    at >= 3 && code[at - 3] == 0x48 && code[at - 2] == 0x85 && (code[at - 1] & 0xC0) == 0xC0
}

/// The entry-address test before `jne` at `at`: `cmp qword ptr [mem], 0` (`48 83 /7 ib`
/// with immediate 0), as emitted by some Wine builds/compilers.
fn cmp_mem_zero_before(code: &[u8], at: usize, lo: usize) -> bool {
    if at == 0 || code[at - 1] != 0 {
        return false;
    }
    let imm = at - 1;
    // `48 83 /7 ib` is 4..=10 bytes with an operand (ModRM, optional SIB, optional disp).
    for len in 4..=10usize {
        if at < len {
            continue;
        }
        let start = at - len;
        if start < lo || code[start] != 0x48 || code[start + 1] != 0x83 {
            continue;
        }
        let modrm = code[start + 2];
        let mod_bits = modrm >> 6;
        let rm = modrm & 7;
        let reg = (modrm >> 3) & 7;
        if reg != 7 || mod_bits == 3 {
            continue;
        }
        let mut end = start + 3;
        match mod_bits {
            0 if rm == 4 => end += 1,
            0 if rm == 5 => end += 4,
            1 => {
                if rm == 4 {
                    end += 1;
                }
                end += 1;
            }
            2 => {
                if rm == 4 {
                    end += 1;
                }
                end += 4;
            }
            _ => {}
        }
        if end == imm {
            return true;
        }
    }
    false
}

/// Whether the branch at `at` (`0x75` for short, or `0x0f 0x85` for near) is the
/// `entry.addr` queue-lock precheck.
fn is_precheck(code: &[u8], at: usize, lo: usize) -> bool {
    test64_before(code, at) || cmp_mem_zero_before(code, at, lo)
}

/// Find the queue-lock precheck branches that follow each direct call to
/// `NtWaitForAlertByThreadId` in `code` (an image section starting at `code_rva`).
pub(crate) fn wait_prechecks(code: &[u8], code_rva: u64, nt_wait_rva: u64) -> Vec<Precheck> {
    let mut found = Vec::new();
    let mut at = 0usize;
    while at + 5 <= code.len() {
        if code[at] == 0xE8 {
            let rel =
                i32::from_le_bytes([code[at + 1], code[at + 2], code[at + 3], code[at + 4]]) as i64;
            let target = code_rva as i64 + at as i64 + 5 + rel;
            if target == nt_wait_rva as i64 {
                let lo = at + 5;
                let hi = (lo + 64).min(code.len());
                // INVARIANT (wine-wait-race): the waiter must take the futex queue lock
                // before leaving the wait, otherwise an early return on a NULL entry address
                // can reuse the stack slot while the waker is still unlinking it.
                if let Some(p) = first_precheck(code, lo, hi) {
                    found.push(p);
                }
            }
        }
        at += 1;
    }
    found
}

/// First precheck branch in `code[lo..hi]`.
fn first_precheck(code: &[u8], lo: usize, hi: usize) -> Option<Precheck> {
    let mut at = lo;
    while at < hi {
        if at + 1 < code.len() && is_precheck(code, at, lo) {
            match code[at] {
                0x75 => return Some(Precheck::ShortJne(at)),
                0x74 => return Some(Precheck::ShortJe(at)),
                _ => {}
            }
        }
        if at + 6 <= code.len() && is_precheck(code, at, lo) {
            match (code[at], code[at + 1]) {
                (0x0F, 0x85) => return Some(Precheck::NearJne(at)),
                (0x0F, 0x84) => return Some(Precheck::NearJe(at)),
                _ => {}
            }
        }
        at += 1;
    }
    None
}

/// Replacement bytes that make the conditional branch at `p` always reach the queue-lock
/// path: `jne` becomes an unconditional jump to the same target, `je` becomes NOPs so
/// control falls through to the lock.
pub(crate) fn patch_bytes(code: &[u8], p: Precheck) -> Option<Vec<u8>> {
    match p {
        Precheck::ShortJne(at) => {
            if at + 2 > code.len() {
                return None;
            }
            Some(vec![0xEB])
        }
        Precheck::ShortJe(at) => {
            if at + 2 > code.len() {
                return None;
            }
            Some(vec![0x90, 0x90])
        }
        Precheck::NearJne(at) => {
            if at + 6 > code.len() {
                return None;
            }
            let disp =
                i32::from_le_bytes([code[at + 2], code[at + 3], code[at + 4], code[at + 5]]) as i64;
            // `0f 85 disp32` is 6 bytes; `e9 disp32` is 5. Target = at + 6 + disp; the
            // unconditional form needs disp' = target - (at + 5) = disp + 1, then a pad.
            let new_disp = i32::try_from(disp + 1).ok()?;
            let mut bytes = Vec::with_capacity(6);
            bytes.push(0xE9);
            bytes.extend_from_slice(&new_disp.to_le_bytes());
            bytes.push(0x90);
            Some(bytes)
        }
        Precheck::NearJe(at) => {
            if at + 6 > code.len() {
                return None;
            }
            Some(vec![0x90; 6])
        }
    }
}

#[cfg(windows)]
mod host {
    use super::*;
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::{FlushProcessWriteBuffers, GetCurrentProcess};

    /// Find the `.text` section of the in-memory PE image at `base`.
    ///
    /// # Safety
    /// `base` must point to a mapped PE image at its load address.
    unsafe fn text_section(base: *const u8) -> Option<(usize, usize)> {
        // SAFETY: the DOS/PE headers are mapped with the image; offsets are fixed header
        // fields checked against the image's own section table.
        unsafe {
            let e_lfanew = std::ptr::read_unaligned(base.add(0x3C) as *const u32) as usize;
            if e_lfanew == 0 || std::ptr::read_unaligned(base as *const u16) != 0x5A4D {
                return None;
            }
            let nt = base.add(e_lfanew);
            if std::ptr::read_unaligned(nt as *const u32) != 0x0000_4550 {
                return None;
            }
            let sections = std::ptr::read_unaligned(nt.add(6) as *const u16) as usize;
            let opt_size = std::ptr::read_unaligned(nt.add(20) as *const u16) as usize;
            let opt = nt.add(24);
            let table = opt.add(opt_size);
            for i in 0..sections.min(64) {
                let s = table.add(i * 40);
                let raw = std::slice::from_raw_parts(s, 8);
                let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                if &raw[..end] != b".text" {
                    continue;
                }
                let size = std::ptr::read_unaligned(s.add(8) as *const u32) as usize;
                let rva = std::ptr::read_unaligned(s.add(12) as *const u32) as usize;
                return (size != 0 && rva != 0).then_some((rva, size));
            }
            None
        }
    }

    /// Patch Wine's timed `RtlWaitOnAddress` precheck so a waiter always takes the queue
    /// lock before returning. No-op on native Windows, or when no exact site matches.
    pub fn patch_wait_on_address_race() {
        if !boxon_core::env::enabled_unless_zero("WINE_WAIT_PATCH") {
            tracing::info!(
                "wine: RtlWaitOnAddress race workaround disabled (BOXON_WINE_WAIT_PATCH=0)"
            );
            return;
        }
        // SAFETY: ntdll.dll is loaded in every Win32 process; a null results is checked.
        let ntdll: HMODULE = unsafe { GetModuleHandleW(windows_sys::core::w!("ntdll.dll")) };
        if ntdll.is_null() {
            return;
        }
        // SAFETY: ntdll is a valid module handle; only Wine exports wine_get_version.
        let wine = unsafe { GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()) };
        if wine.is_none() {
            return;
        }
        // SAFETY: same valid module handle; check the exports we need.
        let Some(wait) =
            (unsafe { GetProcAddress(ntdll, c"NtWaitForAlertByThreadId".as_ptr().cast()) })
        else {
            return;
        };
        let base = ntdll as *const u8;
        // SAFETY: ntdll is a mapped PE image.
        let Some((text_rva, text_len)) = (unsafe { text_section(base) }) else {
            return;
        };
        // SAFETY: `.text` is mapped read-execute for the life of the process.
        let text = unsafe { std::slice::from_raw_parts(base.add(text_rva), text_len) };
        let wait_rva = wait as usize - ntdll as usize;
        let sites = wait_prechecks(text, text_rva as u64, wait_rva as u64);
        let mut applied = 0usize;
        for site in sites {
            let Some(bytes) = patch_bytes(text, site) else {
                continue;
            };
            let off = site.offset();
            if off + bytes.len() > text.len() {
                continue;
            }
            let at = base.wrapping_add(text_rva + off);
            let page = (at as usize) & !0xFFF;
            let span = (at as usize - page) + bytes.len();
            let mut old = 0u32;
            // SAFETY: makes the enclosing code page(s) writable for this store.
            let ok = unsafe {
                VirtualProtect(
                    page as *const c_void,
                    span,
                    PAGE_EXECUTE_READWRITE,
                    &mut old,
                )
            };
            if ok == 0 {
                continue;
            }
            // SAFETY: the page(s) covering `at..at + bytes.len()` are writable above.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
            }
            let mut old2 = 0u32;
            // SAFETY: restores the page protection read above.
            unsafe {
                VirtualProtect(page as *const c_void, span, old, &mut old2);
            }
            // SAFETY: `GetCurrentProcess` is a pseudo-handle and `at` is in ntdll code.
            unsafe {
                FlushInstructionCache(GetCurrentProcess(), at as *const c_void, bytes.len());
            }
            applied += 1;
        }
        if applied > 0 {
            // SAFETY: flushes instruction fetches on every processor running this process.
            unsafe {
                FlushProcessWriteBuffers();
            }
            tracing::info!(
                applied,
                "wine: patched RtlWaitOnAddress post-wait precheck to hold its queue lock (Wine 60682 workaround)"
            );
        } else {
            tracing::debug!(
                "wine: RtlWaitOnAddress post-wait precheck not found; no patch applied"
            );
        }
    }
}

#[cfg(windows)]
pub use host::patch_wait_on_address_race;

#[cfg(test)]
mod tests {
    use super::*;

    fn call_to(call_at: usize, call_rva: u64, target_rva: u64) -> [u8; 5] {
        let rel = target_rva as i64 - (call_rva + call_at as u64 + 5) as i64;
        let rel = rel as i32;
        let mut out = [0u8; 5];
        out[0] = 0xE8;
        out[1..].copy_from_slice(&rel.to_le_bytes());
        out
    }

    #[test]
    fn finds_short_test_precheck_after_wait_call() {
        let code_rva = 0x1000u64;
        let nt_wait_rva = 0x10CA0u64;
        let mut code = vec![0x90u8; 0x40];
        code[0x10..0x15].copy_from_slice(&call_to(0x10, code_rva, nt_wait_rva));
        // mov -0x10(%rbp), %rax; test %rax,%rax; jne
        code[0x16..0x1D].copy_from_slice(&[0x48, 0x8B, 0x45, 0xF0, 0x48, 0x85, 0xC0]);
        code[0x1D] = 0x75;
        code[0x1E] = 0x56;
        assert_eq!(
            wait_prechecks(&code, code_rva, nt_wait_rva),
            vec![Precheck::ShortJne(0x1D)]
        );
    }

    #[test]
    fn finds_short_cmp_precheck_after_wait_call() {
        let code_rva = 0x1000u64;
        let nt_wait_rva = 0x10CA0u64;
        let mut code = vec![0x90u8; 0x40];
        code[0x08..0x0D].copy_from_slice(&call_to(0x08, code_rva, nt_wait_rva));
        // cmp qword ptr [rsp+0x50], 0; jne
        code[0x0D..0x13].copy_from_slice(&[0x48, 0x83, 0x7C, 0x24, 0x50, 0x00]);
        code[0x13] = 0x75;
        code[0x14] = 0x0A;
        assert_eq!(
            wait_prechecks(&code, code_rva, nt_wait_rva),
            vec![Precheck::ShortJne(0x13)]
        );
    }

    #[test]
    fn finds_je_precheck_and_nops_it_to_fall_into_lock() {
        let code_rva = 0x1000u64;
        let nt_wait_rva = 0x10CA0u64;
        let mut code = vec![0x90u8; 0x60];
        code[0x10..0x15].copy_from_slice(&call_to(0x10, code_rva, nt_wait_rva));
        code[0x15..0x1A].copy_from_slice(&[0x48, 0x8B, 0x45, 0xF0, 0x48]);
        code[0x1A..0x1D].copy_from_slice(&[0x85, 0xC0, 0x74]);
        code[0x1D] = 0x2C;
        let found = wait_prechecks(&code, code_rva, nt_wait_rva);
        assert_eq!(found, vec![Precheck::ShortJe(0x1C)]);
        assert_eq!(patch_bytes(&code, found[0]).unwrap(), vec![0x90, 0x90]);
    }

    #[test]
    fn finds_near_precheck_and_rewrites_to_unconditional_jump() {
        let code_rva = 0x1000u64;
        let nt_wait_rva = 0x10CA0u64;
        let mut code = vec![0x90u8; 0x60];
        code[0x10..0x15].copy_from_slice(&call_to(0x10, code_rva, nt_wait_rva));
        code[0x15..0x19].copy_from_slice(&[0x48, 0x8B, 0x44, 0x24]);
        // mov rax, [rsp+0x50] (needs the SIB byte), test, then near jne.
        code[0x19] = 0x50;
        code[0x1A..0x1D].copy_from_slice(&[0x48, 0x85, 0xC0]);
        let jne = 0x1Dusize;
        let target = 0x50usize;
        let disp = target as i64 - (jne as i64 + 6);
        code[jne] = 0x0F;
        code[jne + 1] = 0x85;
        code[jne + 2..jne + 6].copy_from_slice(&(disp as i32).to_le_bytes());
        let found = wait_prechecks(&code, code_rva, nt_wait_rva);
        assert_eq!(found, vec![Precheck::NearJne(jne)]);
        let patch = patch_bytes(&code, found[0]).unwrap();
        assert_eq!(patch.len(), 6);
        assert_eq!(patch[0], 0xE9);
        let new_disp = i32::from_le_bytes(patch[1..5].try_into().unwrap()) as i64;
        let new_target = jne as i64 + 5 + new_disp;
        assert_eq!(new_target, target as i64);
        assert_eq!(patch[5], 0x90);
    }

    #[test]
    fn ignores_trace_branch_and_unrelated_calls() {
        let code_rva = 0x1000u64;
        let nt_wait_rva = 0x10CA0u64;
        let mut code = vec![0x90u8; 0x60];
        // A call to another ntdll function is not scanned.
        code[0x08..0x0D].copy_from_slice(&call_to(0x08, code_rva, 0x10A00));
        code[0x0D..0x16].copy_from_slice(&[0x48, 0x8B, 0x45, 0xF0, 0x48, 0x85, 0xC0, 0x75, 0x10]);
        // The real wait call followed by a trace test and branch only.
        code[0x20..0x25].copy_from_slice(&call_to(0x20, code_rva, nt_wait_rva));
        code[0x25..0x2C].copy_from_slice(&[0xF6, 0x05, 0x00, 0x00, 0x00, 0x00, 0x08]);
        code[0x2C] = 0x75;
        code[0x2D] = 0x20;
        assert!(wait_prechecks(&code, code_rva, nt_wait_rva).is_empty());
    }

    #[test]
    fn finds_both_waitonaddress_copies() {
        let code_rva = 0x1000u64;
        let nt_wait_rva = 0x10CA0u64;
        let mut code = vec![0x90u8; 0x100];
        for (call_at, pat) in [
            (0x10usize, [0x48u8, 0x8B, 0x45, 0xF0, 0x48, 0x85, 0xC0]),
            (0x80usize, [0x48u8, 0x8B, 0x44, 0x24, 0x50, 0x48, 0x85]),
        ] {
            code[call_at..call_at + 5].copy_from_slice(&call_to(call_at, code_rva, nt_wait_rva));
            code[call_at + 5..call_at + 12].copy_from_slice(&pat);
            if call_at == 0x10 {
                code[call_at + 12] = 0x75;
                code[call_at + 13] = 0x30;
            } else {
                code[call_at + 12] = 0xC0; // test %rax,%rax
                code[call_at + 13] = 0x75;
                code[call_at + 14] = 0x2A;
            }
        }
        let found = wait_prechecks(&code, code_rva, nt_wait_rva);
        assert_eq!(
            found,
            vec![Precheck::ShortJne(0x1C), Precheck::ShortJne(0x8D)]
        );
    }
}

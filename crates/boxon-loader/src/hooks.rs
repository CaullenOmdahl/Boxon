//! Generic opt-in code patching primitives for mapped target binaries.
//!
//! No build hashes, RVAs, or target byte slices are stored in this module;
//! callers supply [`CodePatch`] entries loaded from an external profile.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Environment variable that enables profile-supplied watchdog patches (`=1`).
pub const NO_WATCHDOG_ENV: &str = "BOXON_NO_WATCHDOG";

/// Returns `true` when `BOXON_NO_WATCHDOG` (or legacy fallback) is enabled (`1`).
pub fn no_watchdog_requested() -> bool {
    boxon_core::env::flag(NO_WATCHDOG_ENV)
}

/// One generic code patch: `rva` must match masked `expect` before `new` is written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodePatch {
    pub what: String,
    pub rva: usize,
    pub expect: Vec<Option<u8>>,
    pub new: Vec<u8>,
}

/// Applies every patch in `patches` whose bounds are inside `size` and whose
/// existing bytes match `expect`. Returns the number of applied patches.
///
/// # Safety
/// `base` is a mapped image of at least `size` bytes, and no target code is
/// executing concurrently.
pub unsafe fn apply_patches(base: usize, size: usize, patches: &[CodePatch]) -> usize {
    patches
        .iter()
        // SAFETY: forwarded from this function's contract.
        .filter(|p| unsafe { apply_one(base, size, p) })
        .count()
}

/// # Safety
/// See [`apply_patches`].
unsafe fn apply_one(base: usize, size: usize, p: &CodePatch) -> bool {
    if p.new.is_empty()
        || p.new.len() != p.expect.len()
        || p.rva.checked_add(p.expect.len()).is_none_or(|end| end > size)
    {
        tracing::warn!(what = %p.what, rva = format_args!("{:#x}", p.rva), "patch skipped: invalid bounds or length");
        return false;
    }
    let at = (base + p.rva) as *mut u8;
    // SAFETY: `p.rva + p.expect.len() <= size` was verified above.
    let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
    let matches = now
        .iter()
        .zip(&p.expect)
        .all(|(actual, expected)| expected.is_none_or(|b| b == *actual));
    if !matches {
        tracing::warn!(what = %p.what, "patch skipped: the bytes do not match expected pattern");
        return false;
    }
    let mut old = 0;
    // SAFETY: changing protection on the verified range only, restored below.
    if unsafe { VirtualProtect(at as _, p.new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: memory is writable now and verified within bounds above.
    unsafe {
        std::ptr::copy_nonoverlapping(p.new.as_ptr(), at, p.new.len());
        VirtualProtect(at as _, p.new.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, p.new.len());
    }
    tracing::info!(what = %p.what, "patch applied");
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn apply_patches_checks_masked_expect_and_bounds() {
        // SAFETY: allocates a private page, writes synthetic bytes, and frees it.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!page.is_null());
            let code = [0x48, 0x8B, 0x05, 0x11, 0x22, 0x33, 0x44, 0x90];
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(0x100), code.len());
            let mut old = 0;
            VirtualProtect(page.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old);

            let patches = [
                CodePatch {
                    what: "synthetic masked patch".to_owned(),
                    rva: 0x100,
                    expect: vec![
                        Some(0x48),
                        Some(0x8B),
                        Some(0x05),
                        None,
                        None,
                        None,
                        None,
                        Some(0x90),
                    ],
                    new: vec![0xEB, 0x06, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90],
                },
                CodePatch {
                    what: "mismatch".to_owned(),
                    rva: 0x200,
                    expect: vec![Some(0xCC), Some(0xCC)],
                    new: vec![0x90, 0x90],
                },
                CodePatch {
                    what: "out of bounds".to_owned(),
                    rva: 0xFFE,
                    expect: vec![Some(0x00); 4],
                    new: vec![0x90; 4],
                },
            ];

            let applied = apply_patches(page as usize, 0x1000, &patches);
            assert_eq!(applied, 1);
            assert_eq!(
                std::slice::from_raw_parts(page.add(0x100), 8),
                &[0xEB, 0x06, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]
            );
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }
}

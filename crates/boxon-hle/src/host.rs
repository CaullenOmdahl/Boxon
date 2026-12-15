//! Pass-through to the host's own implementation of shared APIs.

use boxon_pe::ImportSymbol;

/// Which DLLs may be satisfied by the host's own implementation.
///
/// Console titles link mostly against Windows API sets that behave the same
/// on PC. Passing those through lets bring-up focus on what really differs.
/// Anything whose semantics differ on console (memory, files, threads) is
/// overridden in `modules`, which always wins over the host.
#[derive(Debug, Clone)]
pub struct HostPolicy {
    /// Lower-case patterns; a trailing `*` matches a prefix.
    pub allow: Vec<String>,
}

const DEFAULT_ALLOW: &[&str] = &[
    "api-ms-win-core-*",
    "api-ms-win-eventing-*",
    "api-ms-win-security-*",
    "api-ms-win-crt-*",
    "kernel32.dll",
    "kernelbase.dll",
    "ntdll.dll",
    "ucrtbase.dll",
    "vcruntime140*",
    "msvcp140*",
    // Off-machine traffic is refused in `modules::net`.
    "ws2_32.dll",
    "bcrypt.dll",
    "crypt32.dll",
    "ncrypt.dll",
    "winhttp.dll",
    "sspicli.dll",
    "cabinet.dll",
    "avrt.dll",
    // Window, message and shell APIs: the host's desktop window
    // stands in for the console's single core window.
    "ext-ms-win-rtcore-ntuser-*",
    "api-ms-win-shcore-*",
    "msvcp_win.dll",
    "ole32.dll",
    "advapi32.dll",
    "iphlpapi.dll",
    // The title's crash handler writes minidumps with it (loaded by name).
    "dbghelp.dll",
    // Same APIs as the console's (XAudio2 ordinal 1 is XAudio2Create
    // on both); Media Foundation reads local media files.
    "xaudio2_9.dll",
    "mfplat.dll",
    "mfreadwrite.dll",
];

pub(crate) fn allows_ascii_ci(patterns: &[&str], dll: &str) -> bool {
    patterns.iter().any(|&pattern| match pattern.strip_suffix('*') {
        Some(prefix) => dll
            .get(..prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix)),
        None => dll.eq_ignore_ascii_case(pattern),
    })
}

impl Default for HostPolicy {
    fn default() -> Self {
        HostPolicy {
            allow: DEFAULT_ALLOW.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

impl HostPolicy {
    /// No pass-through at all: shows the full surface a title needs.
    pub fn none() -> Self {
        HostPolicy { allow: Vec::new() }
    }

    pub(crate) fn default_allows(dll: &str) -> bool {
        allows_ascii_ci(DEFAULT_ALLOW, dll)
    }

    pub fn allows(&self, dll: &str) -> bool {
        self.allow
            .iter()
            .any(|pattern| match pattern.strip_suffix('*') {
                Some(prefix) => dll
                    .get(..prefix.len())
                    .is_some_and(|head| head.eq_ignore_ascii_case(prefix)),
                None => dll.eq_ignore_ascii_case(pattern),
            })
    }

    pub(crate) fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        if !self.allows(dll) {
            return None;
        }
        let address = imp::resolve(dll, symbol)?;
        #[cfg(windows)]
        if let ImportSymbol::Name { name, .. } = symbol {
            let ours = boxon_gpu_vk::titlewrite::import(name, address);
            let ours = boxon_gpu_vk::port_descriptors::import(name, ours);
            if ours != address {
                return Some(ours);
            }
            return Some(boxon_gpu_vk::timeline::import(name, address));
        }
        Some(address)
    }
}

/// The host's own `name` from the System32 DLL `dll`: what a title import
/// of it is bound to when we do not override it.
#[cfg(windows)]
pub(crate) fn function(dll: &str, name: &str) -> Option<usize> {
    let name = ImportSymbol::Name {
        hint: 0,
        name: name.into(),
    };
    imp::resolve(dll, &name)
}

/// Returns `true` when `dll` is a standard Microsoft Visual C++ 2015–2022 Redistributable
/// runtime DLL (`vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140*.dll`) that may fall back to
/// `LOAD_LIBRARY_SEARCH_APPLICATION_DIR` if absent from `System32` (`#527`).
///
/// Core OS DLLs (`kernel32.dll`, `ntdll.dll`, `ucrtbase.dll`, ...) and private .NET Framework
/// copies (`vcruntime140_clr0400.dll`, `msvcp140_clr0400.dll`) always return `false`.
// INVARIANT (#527): Core OS passthrough DLLs in `crates/boxon-hle/src/host.rs` remain strictly
// `LOAD_LIBRARY_SEARCH_SYSTEM32`-only (no CWD/PATH DLL hijacking); only `vcruntime140*` /
// `msvcp140*` redistributable DLLs may fall back to `LOAD_LIBRARY_SEARCH_APPLICATION_DIR`, and
// missing VC++ redistributable DLLs must be diagnosed explicitly rather than silently binding
// hundreds of reporting thunks.
#[cfg_attr(not(windows), allow(dead_code))]
pub fn is_vc_redist_dll(dll: &str) -> bool {
    matches!(
        dll.to_ascii_lowercase().as_str(),
        "vcruntime140.dll"
            | "vcruntime140_1.dll"
            | "msvcp140.dll"
            | "msvcp140_1.dll"
            | "msvcp140_2.dll"
            | "msvcp140_atomic_wait.dll"
            | "msvcp140_codecvt_ids.dll"
    )
}

#[cfg(windows)]
mod imp {
    use std::collections::{HashMap, HashSet};
    use std::ffi::CString;
    use std::sync::{LazyLock, Mutex};

    use boxon_pe::ImportSymbol;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExA,
    };

    /// Module handles by lower-case DLL name (stored as usize: Send + Sync).
    static MODULES: LazyLock<Mutex<HashMap<String, usize>>> = LazyLock::new(Default::default);
    /// Missing VC++ redistributable DLLs already logged once to avoid spamming per-import.
    static LOGGED_MISSING_VC: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Default::default);

    pub(super) fn resolve(dll: &str, symbol: &ImportSymbol) -> Option<usize> {
        let module = module(dll)?;
        let proc = match symbol {
            ImportSymbol::Name { name, .. } => {
                let name = CString::new(name.as_str()).ok()?;
                // SAFETY: valid module handle, NUL-terminated name.
                unsafe { GetProcAddress(module as _, name.as_ptr().cast()) }
            }
            // SAFETY: MAKEINTRESOURCE-style ordinal lookup on a valid module.
            ImportSymbol::Ordinal(o) => unsafe { GetProcAddress(module as _, *o as usize as _) },
        };
        proc.map(|f| f as *const () as usize)
    }

    fn module(dll: &str) -> Option<usize> {
        let key = dll.to_ascii_lowercase();
        let mut cache = MODULES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&m) = cache.get(&key) {
            return Some(m);
        }
        let name = CString::new(key.as_str()).ok()?;
        // System32 only for all core OS DLLs: never pick up a same-named DLL from CWD or PATH.
        // SAFETY: NUL-terminated DLL name; only allow-listed system DLLs get here.
        let mut handle = unsafe {
            LoadLibraryExA(
                name.as_ptr().cast(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        } as usize;
        // INVARIANT (#527): Narrow application-directory fallback strictly for official VC++
        // 2015-2022 Redistributable DLLs when System32 lacks them (never CWD or PATH).
        if handle == 0 && super::is_vc_redist_dll(&key) {
            // SAFETY: NUL-terminated DLL name restricted by `is_vc_redist_dll`.
            handle = unsafe {
                LoadLibraryExA(
                    name.as_ptr().cast(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_APPLICATION_DIR,
                )
            } as usize;
            if handle == 0 {
                let mut logged = LOGGED_MISSING_VC.lock().unwrap_or_else(|e| e.into_inner());
                if logged.insert(key.clone()) {
                    tracing::error!(
                        dll = %key,
                        "missing Microsoft Visual C++ 2015-2022 Redistributable (x64) DLL — install via `winget install Microsoft.VCRedist.2015+.x64` or https://aka.ms/vs/17/release/vc_redist.x64.exe"
                    );
                }
            }
        }
        (handle != 0).then(|| *cache.entry(key).or_insert(handle))
    }
}

#[cfg(not(windows))]
mod imp {
    pub(super) fn resolve(_dll: &str, _symbol: &boxon_pe::ImportSymbol) -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod vc_redist_tests {
    use super::is_vc_redist_dll;

    #[test]
    fn is_vc_redist_dll_matches_official_redist_and_rejects_os_and_clr_527() {
        for ok in [
            "vcruntime140.dll",
            "VCRUNTIME140.DLL",
            "vcruntime140_1.dll",
            "VCRUNTIME140_1.dll",
            "msvcp140.dll",
            "MSVCP140.DLL",
            "msvcp140_atomic_wait.dll",
        ] {
            assert!(is_vc_redist_dll(ok), "expected VC++ redist match for {ok}");
        }
        for bad in [
            "kernel32.dll",
            "ntdll.dll",
            "ucrtbase.dll",
            "vcruntime140_clr0400.dll",
            "msvcp140_clr0400.dll",
            "advapi32.dll",
            "",
        ] {
            assert!(!is_vc_redist_dll(bad), "must reject non-redist DLL {bad}");
        }
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn port_descriptors_hooks_rtl_copy_and_move_memory() {
        let policy = HostPolicy::default();
        for (dll, name) in [
            ("ntdll.dll", "RtlCopyMemory"),
            ("ntdll.dll", "RtlMoveMemory"),
            ("ucrtbase.dll", "memcpy"),
            ("ucrtbase.dll", "memmove"),
        ] {
            let sym = ImportSymbol::Name {
                hint: 0,
                name: name.into(),
            };
            let resolved = policy.resolve(dll, &sym).expect(name);
            let host_fn = function(dll, name).expect(name);
            let expected = boxon_gpu_vk::port_descriptors::import(name, host_fn);
            assert_eq!(resolved, expected, "{dll}!{name}");
            assert_ne!(resolved, host_fn, "{dll}!{name} must route to port_descriptors");
        }

        // Exercise the resolved RtlMoveMemory hook on an overlapping region.
        let move_fn: unsafe extern "system" fn(*mut u8, *const u8, usize) -> *mut u8 = {
            let sym = ImportSymbol::Name {
                hint: 0,
                name: "RtlMoveMemory".into(),
            };
            let ptr = policy.resolve("ntdll.dll", &sym).unwrap();
            // SAFETY: resolved pointer has `copied(..., overlap=true)` C/system-unwind signature.
            unsafe { std::mem::transmute(ptr) }
        };
        let mut buf: Vec<u8> = (0u8..48).collect();
        // SAFETY: both slices lie inside `buf` for 32 bytes.
        unsafe { move_fn(buf.as_mut_ptr().add(8), buf.as_ptr(), 32) };
        let mut expected_buf: Vec<u8> = (0u8..48).collect();
        expected_buf.copy_within(0..32, 8);
        assert_eq!(buf, expected_buf);

        // Verify WARN throttling caps at first 20 warnings, then powers of two.
        for i in 0..20u64 {
            assert!(boxon_gpu_vk::port_descriptors::should_warn_missed(i), "{i}");
        }
        assert!(!boxon_gpu_vk::port_descriptors::should_warn_missed(20));
        assert!(boxon_gpu_vk::port_descriptors::should_warn_missed(32));
        assert!(!boxon_gpu_vk::port_descriptors::should_warn_missed(33));
        assert!(boxon_gpu_vk::port_descriptors::should_warn_missed(64));
    }

    #[test]
    fn port_descriptors_four_unrolled_vmovups_applies_on_d3d12() {
        use boxon_loader::descriptor_sites::{Hooked, Site, StoreKind, apply};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let site = Site {
            window: 0x1000,
            store: 7,
            len: 19,
            kind: StoreKind::FourUnrolled { base_reg: 3 },
            bytes: vec![
                0xc4, 0xc1, 0x7c, 0x10, 0x5c, 0x24, 0x60, // vmovups ymm3, [r12+0x60]
                0xc5, 0xfc, 0x11, 0x5b, 0x60, // vmovups [rbx+0x60], ymm3
                0xc5, 0xfc, 0x11, 0x53, 0x40, // vmovups [rbx+0x40], ymm2
                0xc5, 0xfc, 0x11, 0x4b, 0x20, // vmovups [rbx+0x20], ymm1
                0xc5, 0xfc, 0x11, 0x03, // vmovups [rbx], ymm0
                0x31, 0xc0, // xor eax, eax
            ],
        };

        // SAFETY: allocates private RWX memory to test D3D12 4-slot vmovups patching.
        unsafe {
            let place = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(place, 0);
            std::ptr::copy_nonoverlapping(
                site.bytes.as_ptr(),
                (place + site.window) as *mut u8,
                site.bytes.len(),
            );
            let res = apply(
                place,
                0x10000,
                crate::port_descriptors::marks_address(),
                &[site],
            );
            assert_eq!(res, vec![Hooked::Done]);
            let _ = VirtualFree(place as *mut _, 0, MEM_RELEASE);
        }
    }
}

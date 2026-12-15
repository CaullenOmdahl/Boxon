//! Calls into the Wine unix library (vkback-unix: umem and vkback live) and the end of the process.
//!
//! A thread that is inside a unix call when the process ends is ended by Wine with a forced unwind
//! (`pthread_exit`). That unwind runs into the library's `extern "C"` entry, which cannot unwind, and
//! Rust aborts the process: "panic in a function that cannot unwind" (port2 vk35 at the window's
//! close, vk38 and perf5 b-85a6021f after a title crash; correct/c1 with `RUST_BACKTRACE=1`:
//! `panic_cannot_unwind` <- `vkback_unix::live_done` <- `__wine_unix_call_dispatcher`). Making the
//! entries `extern "C-unwind"` is no fix: a forced unwind through frames with destructors or
//! `catch_unwind` (both are in the entries) is undefined behaviour.
//!
//! So every call goes through [`dispatch`], and every way the process ends calls [`close`] first:
//! from then on calls are refused at once, and `close` waits for the calls under way to come back
//! (the longest wait inside is the fence watcher's, 50 ms). No thread is in the library when the
//! threads end. Exits that call [`close`]: the title's `TerminateProcess` of itself and its
//! unhandled-exception filter (boxon-hle kernel.rs), the end after a suspend (lifecycle.rs),
//! a removed device (d3d12x.rs), and the CRT's `exit` before the other threads end (the loader's
//! `detach_all`, through `boxon_loader::before_threads_end`). Not covered: the loader's
//! `end_process` after its 5 s detach deadline (it may not take locks or the heap) and a crash of
//! our own code.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
#[cfg(windows)]
use std::sync::OnceLock;

/// The unix/bridge library's call codes and argument block: one definition for both sides.
#[allow(dead_code)]
pub(crate) mod codes {
    include!("../../../greenfield/wine/codes.rs");
}

/// The status a refused call returns (`STATUS_PROCESS_IS_TERMINATING`).
pub const ENDING: i32 = 0xC000_010A_u32 as i32;

/// How long [`close`] waits for the calls under way.
const DRAIN: std::time::Duration = std::time::Duration::from_secs(2);

/// Calls under way, and whether the gate is closed.
static INSIDE: AtomicU32 = AtomicU32::new(0);
static CLOSED: AtomicBool = AtomicBool::new(false);

/// The library's dispatcher, in ntdll's `__wine_unix_call_dispatcher` form.
pub type Dispatcher = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;

#[cfg(windows)]
#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    fn NtQueryVirtualMemory(
        process: *mut c_void,
        at: *const c_void,
        class: u32,
        out: *mut c_void,
        len: usize,
        returned: *mut usize,
    ) -> i32;
}

#[cfg(windows)]
#[repr(C)]
struct UnicodeString {
    length: u16,
    max: u16,
    buffer: *const u16,
}

/// Returns `true` when running under Wine (`ntdll.dll` exports `wine_get_version`).
pub fn on_wine() -> bool {
    #[cfg(windows)]
    {
        static WINE: OnceLock<bool> = OnceLock::new();
        *WINE.get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // SAFETY: lookups in ntdll.dll, which is always loaded in Win32/Wine processes.
            unsafe {
                let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
            }
        })
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn use_in_process_for(wine: bool, unix_disabled: bool) -> bool {
    !wine || unix_disabled
}

/// INVARIANT (legacy-gate): Routing switches in `use_in_process_for` between native Windows /
/// `BOXON_VKBACK_UNIX_DISABLE` (`vkback-bridge`) and Wine `libvkback_unix.so`; never hardcode one path.
/// Returns `true` when `vkback`/`umem` should route in-process via `vkback-bridge` instead of
/// Wine `NtQueryVirtualMemory(1002)` + `libvkback_unix.so`.
///
/// Active automatically on native Windows (`!on_wine()`) and when `BOXON_VKBACK_UNIX_DISABLE=1`.
pub fn use_in_process() -> bool {
    use_in_process_for(on_wine(), boxon_core::env::flag("BOXON_VKBACK_UNIX_DISABLE"))
}

/// Formats an `OP_INIT` bridge/umem failure message, preserving driver diagnostics such as
/// `VK_EXT_external_memory_host` requirements.
pub fn format_bridge_init_error(status: i32, ret: i64, last_error: &str) -> String {
    let trimmed = last_error.trim();
    if trimmed.is_empty() {
        format!("umem: init failed (status={status:#x}, ret={ret})")
    } else {
        format!("umem: init failed (status={status:#x}, ret={ret}): {trimmed}")
    }
}

#[cfg(windows)]
unsafe extern "system" fn bridge_dispatch(_funcs: u64, op: u32, args: *mut c_void) -> i32 {
    vkback_bridge::dispatch(op, args.cast())
}

#[cfg(any(windows, test))]
fn normalize_unix_path(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in [r"\\?\unix", r"\??\unix", r"\\?\Z:", r"\\?\z:", r"\??\Z:", r"\??\z:"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    if s.len() >= 2 && s.as_bytes()[1] == b':' && matches!(s.as_bytes()[0], b'Z' | b'z') {
        s = &s[2..];
    }
    let replaced = s.replace('\\', "/");
    if replaced.starts_with('/') {
        replaced
    } else {
        format!("/{replaced}")
    }
}

#[cfg(any(windows, test))]
fn resolve_unix_so(
    env_override: Option<&str>,
    home: Option<&str>,
    wine_home: Option<&str>,
    is_file: impl Fn(&str) -> bool,
) -> String {
    resolve_lib("libvkback_unix.so", env_override, home, wine_home, is_file)
        .unwrap_or_else(|| "/tmp/libvkback_unix.so".into())
}

/// A unix library's path: the override (normalized from a Wine path), else
/// `$HOME/.cache/boxon-vulkan/bin/<file>` when it is there, else `None`.
#[cfg(any(windows, test))]
pub fn resolve_lib(
    file: &str,
    env_override: Option<&str>,
    home: Option<&str>,
    wine_home: Option<&str>,
    is_file: impl Fn(&str) -> bool,
) -> Option<String> {
    if let Some(v) = env_override.map(str::trim).filter(|v| !v.is_empty()) {
        return Some(normalize_unix_path(v));
    }
    if let Some(raw_home) = home.or(wine_home).map(str::trim).filter(|v| !v.is_empty()) {
        let h = normalize_unix_path(raw_home);
        let cand = format!("{}/.cache/boxon-vulkan/bin/{file}", h.trim_end_matches('/'));
        let win = format!("Z:{}", cand.replace('/', "\\"));
        if is_file(&cand) || is_file(&win) {
            return Some(cand);
        }
    }
    None
}

/// The builtin-stub fallback: `LoadLibraryA(stub_dll)` (a Wine builtin PE stub on `WINEDLLPATH`
/// paired with `x86_64-unix/<stub>.so`), then `MemoryWineLoadUnixLib` (class 1000) on it.
#[cfg(windows)]
fn load_unixlib_builtin(
    dispatch: Dispatcher,
    stub_dll: &std::ffi::CStr,
    who: &str,
) -> Option<(Dispatcher, u64)> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryA;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // INVARIANT: Older Wine/Proton builds (Ubuntu 24.04 wine 9.0, Steam Proton 9/10, UMU-Proton)
    // lack `MemoryWineLoadUnixLibByName` (class 1002 -> STATUS_INVALID_INFO_CLASS 0xc0000003) but
    // universally implement `MemoryWineLoadUnixLib` (class 1000) for builtin PE stub DLLs paired
    // with `x86_64-unix/<stub>.so` on `WINEDLLPATH` (`boxon_vkback`, `boxon_input` #296).
    const MEMORY_WINE_LOAD_UNIX_LIB: u32 = 1000;
    let stub = stub_dll.to_string_lossy();
    // SAFETY: `LoadLibraryA` takes a NUL-terminated ASCII module name; `NtQueryVirtualMemory`
    // class 1000 fills an 8-byte `unixlib_handle_t` for that loaded builtin module.
    unsafe {
        let hmod = LoadLibraryA(stub_dll.as_ptr().cast());
        if hmod.is_null() {
            tracing::error!(
                "{who}: fallback LoadLibraryA({stub}) failed (ensure WINEDLLPATH includes /usr/lib/boxon/wine or <boxon>/lib/boxon/wine)"
            );
            return None;
        }
        let mut handle: u64 = 0;
        let st = NtQueryVirtualMemory(
            GetCurrentProcess(),
            hmod.cast(),
            MEMORY_WINE_LOAD_UNIX_LIB,
            (&raw mut handle).cast(),
            std::mem::size_of::<u64>(),
            std::ptr::null_mut(),
        );
        if st != 0 || handle == 0 {
            tracing::error!(
                status = format_args!("{st:#x}"),
                handle,
                "{who}: fallback NtQueryVirtualMemory(MemoryWineLoadUnixLib=1000) for {stub} failed"
            );
            return None;
        }
        tracing::info!("{who}: loaded unix library via {stub} builtin fallback (class 1000)");
        Some((dispatch, handle))
    }
}

/// Loads the Wine unix library at `so` (a Unix path): `MemoryWineLoadUnixLibByName` (class 1002),
/// else the builtin stub `stub_dll` (class 1000; the only try when `so` is `None`). Returns
/// ntdll's dispatcher and the library's handle, or `None` (logged as `{who}: the unix library
/// did not load`). One loader for `libvkback_unix.so` and `libboxon_input_unix.so` (#296).
#[cfg(windows)]
pub fn load_unixlib(
    so: Option<&str>,
    stub_dll: &std::ffi::CStr,
    who: &str,
) -> Option<(Dispatcher, u64)> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let stub = stub_dll.to_string_lossy();
    // SAFETY: lookups in ntdll; the query fills 16 bytes.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        let var = GetProcAddress(ntdll, c"__wine_unix_call_dispatcher".as_ptr().cast())?;
        let dispatch_ptr: u64 = *(var as *const u64);
        let dispatch = std::mem::transmute::<u64, Dispatcher>(dispatch_ptr);
        let Some(so) = so else {
            return load_unixlib_builtin(dispatch, stub_dll, who);
        };
        // "/a/b.so" -> "\??\Z:\a\b.so"
        let name: Vec<u16> = format!("\\??\\Z:{}", so.replace('/', "\\"))
            .encode_utf16()
            .collect();
        let us = UnicodeString {
            length: (name.len() * 2) as u16,
            max: (name.len() * 2) as u16,
            buffer: name.as_ptr(),
        };
        let mut res = [0u64; 2];
        let st = NtQueryVirtualMemory(
            GetCurrentProcess(),
            (&raw const us).cast(),
            1002,
            res.as_mut_ptr().cast(),
            16,
            std::ptr::null_mut(),
        );
        if st == 0 {
            return Some((dispatch, res[1]));
        }
        tracing::warn!(
            status = format_args!("{st:#x}"),
            %so,
            "{who}: direct unixlib load (class 1002) unsupported or failed; trying {stub} builtin fallback"
        );
        if let Some(loaded) = load_unixlib_builtin(dispatch, stub_dll, who) {
            return Some(loaded);
        }
        tracing::error!(
            status = format_args!("{st:#x}"),
            %so,
            "{who}: the unix library did not load (neither class 1002 nor {stub} class 1000 succeeded)"
        );
        None
    }
}

#[cfg(windows)]
fn load_wine_unixlib() -> Option<(Dispatcher, u64)> {
    let env_so = boxon_core::env::var("BOXON_UMEM_SO")
        .or_else(|| boxon_core::env::var("BOXON_VKB_UNIX"))
        .or_else(|| std::env::var("VKB_UNIX_LIB").ok());
    let home = std::env::var("HOME").ok();
    let wine_home = std::env::var("WINEHOMEDIR").ok();
    let so = resolve_unix_so(
        env_so.as_deref(),
        home.as_deref(),
        wine_home.as_deref(),
        |p| std::path::Path::new(p).is_file(),
    );
    load_unixlib(Some(&so), c"boxon_vkback.dll", "vkback")
}

#[cfg(windows)]
fn open_vkback_with(in_process: bool) -> Option<(Dispatcher, u64)> {
    if in_process {
        tracing::info!(on_wine = on_wine(), "vkback: routing in-process via vkback-bridge");
        Some((bridge_dispatch, 0))
    } else {
        load_wine_unixlib()
    }
}

/// Opens the `vkback`/`umem` transport (`vkback-bridge` in-process on native Windows or when
/// `BOXON_VKBACK_UNIX_DISABLE=1`, otherwise Wine's `libvkback_unix.so`).
#[cfg(windows)]
pub fn open_vkback() -> Option<(Dispatcher, u64)> {
    static VKBACK: OnceLock<Option<(Dispatcher, u64)>> = OnceLock::new();
    *VKBACK.get_or_init(|| open_vkback_with(use_in_process()))
}

/// Calls entry `op` of the unix library `funcs` through ntdll's dispatcher `f`, unless the process
/// is ending ([`ENDING`]).
///
/// # Safety
/// As the dispatcher: `funcs` is the library's handle and `args` what entry `op` takes.
pub unsafe fn dispatch(f: Dispatcher, funcs: u64, op: u32, args: *mut c_void) -> i32 {
    // Counted before the look at the gate: a `close` that sees no call under way after closing
    // is never followed by a call that got in.
    INSIDE.fetch_add(1, SeqCst);
    if CLOSED.load(SeqCst) {
        INSIDE.fetch_sub(1, SeqCst);
        return ENDING;
    }
    // SAFETY: forwarded from the caller.
    let r = unsafe { f(funcs, op, args) };
    INSIDE.fetch_sub(1, SeqCst);
    r
}

/// The process is ending: refuses further calls and waits (2 s at most) for those under way.
/// Later calls do nothing.
///
/// INVARIANT (#513): `lifecycle::end()` sets `boxon_core::live_config::mark_shutting_down()`
/// before calling `close()`, and `vk_hle/umem.rs` + `boxon-loader/src/crash.rs` consult both
/// flags so still-running title threads never turn refused drain-window calls into false
/// `0x80000003` crash reports.
pub fn close() {
    if CLOSED.swap(true, SeqCst) {
        return;
    }
    let started = std::time::Instant::now();
    while INSIDE.load(SeqCst) != 0 && started.elapsed() < DRAIN {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    match INSIDE.load(SeqCst) {
        0 => tracing::info!(ms = started.elapsed().as_millis() as u64, "process ending: no thread is in the unix library"),
        n => tracing::warn!(threads = n, "process ending: threads still in the unix library after 2 s; the process may abort on the way out"),
    }
}

/// Whether [`close`] was called.
pub fn closed() -> bool {
    CLOSED.load(SeqCst)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "system" fn fake(_: u64, op: u32, _: *mut c_void) -> i32 {
        op as i32
    }

    #[test]
    fn resolves_home_via_win32_z_drive_without_override() {
        let win_expected = r"Z:\home\user\.cache\boxon-vulkan\bin\libvkback_unix.so";
        let resolved = resolve_unix_so(None, Some("/home/user"), None, |p| p == win_expected);
        assert_eq!(resolved, "/home/user/.cache/boxon-vulkan/bin/libvkback_unix.so");
    }

    #[test]
    fn resolves_winehomedir_and_normalizes_override() {
        let win_expected = r"Z:\home\wineuser\.cache\boxon-vulkan\bin\libvkback_unix.so";
        let from_winehome = resolve_unix_so(None, None, Some(r"\??\unix\home\wineuser"), |p| p == win_expected);
        assert_eq!(from_winehome, "/home/wineuser/.cache/boxon-vulkan/bin/libvkback_unix.so");

        let from_env = resolve_unix_so(Some(r"Z:\custom\dir\libvkback_unix.so"), Some("/home/user"), None, |_| false);
        assert_eq!(from_env, "/custom/dir/libvkback_unix.so");

        let fallback = resolve_unix_so(None, Some("/home/user"), None, |_| false);
        assert_eq!(fallback, "/tmp/libvkback_unix.so");
    }

    #[test]
    fn other_unix_libraries_resolve_the_same_way_or_not_at_all() {
        let input = r"Z:\home\user\.cache\boxon-vulkan\bin\libboxon_input_unix.so";
        assert_eq!(
            resolve_lib(
                "libboxon_input_unix.so",
                None,
                Some("/home/user"),
                None,
                |p| p == input
            )
            .as_deref(),
            Some("/home/user/.cache/boxon-vulkan/bin/libboxon_input_unix.so")
        );
        assert_eq!(
            resolve_lib(
                "libboxon_input_unix.so",
                Some(r"Z:\opt\in.so"),
                None,
                None,
                |_| false
            )
            .as_deref(),
            Some("/opt/in.so")
        );
        // Not found: no guess (the stub fallback is tried instead).
        assert_eq!(
            resolve_lib(
                "libboxon_input_unix.so",
                None,
                Some("/home/user"),
                None,
                |_| false
            ),
            None
        );
    }

    #[test]
    fn in_process_routing_matrix_matches_native_and_disable_flag() {
        assert!(!use_in_process_for(true, false));
        assert!(use_in_process_for(true, true));
        assert!(use_in_process_for(false, false));
        assert!(use_in_process_for(false, true));
    }

    #[cfg(windows)]
    #[test]
    fn external_memory_host_diagnostic_and_in_process_routing() {
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        struct EnvRestore {
            key: &'static str,
            prev: Option<std::ffi::OsString>,
        }
        impl Drop for EnvRestore {
            fn drop(&mut self) {
                // SAFETY: guarded by `ENV_LOCK` within unit tests.
                unsafe {
                    match &self.prev {
                        Some(v) => std::env::set_var(self.key, v),
                        None => std::env::remove_var(self.key),
                    }
                }
            }
        }
        let _r1 = EnvRestore {
            key: "BOXON_VKBACK_UNIX_DISABLE",
            prev: std::env::var_os("BOXON_VKBACK_UNIX_DISABLE"),
        };
        let _r2 = EnvRestore {
            key: "VKB_UNIX_LIB",
            prev: std::env::var_os("VKB_UNIX_LIB"),
        };

        // SAFETY: guarded by `ENV_LOCK`.
        unsafe {
            std::env::set_var("BOXON_VKBACK_UNIX_DISABLE", "1");
            std::env::set_var("VKB_UNIX_LIB", "/nonexistent/libvkback_unix.so");
        }
        assert!(use_in_process());

        let (disp, funcs) = open_vkback_with(use_in_process())
            .expect("BOXON_VKBACK_UNIX_DISABLE=1 must route in-process without opening libvkback_unix.so");
        assert_eq!(funcs, 0);

        let mut call = codes::Call::default();
        // SAFETY: `OP_HELLO` populates `call.o[0..2]` with pid/tid without touching `/dev/dri`.
        let st = unsafe { disp(funcs, codes::OP_HELLO, (&raw mut call).cast()) };
        assert_eq!(st, 0);
        assert_eq!(call.ret, 0);
        assert_ne!(call.o[0], 0);

        let missing_ext = umem::Error::Setup(
            "missing device extension \"VK_EXT_external_memory_host\"".into(),
        );
        let propagated = format_bridge_init_error(0, -5, &missing_ext.to_string());
        assert!(propagated.contains("VK_EXT_external_memory_host"), "{propagated}");
        assert!(propagated.contains("ret=-5"), "{propagated}");

        let bad_align = umem::Error::Setup(
            "VK_EXT_external_memory_host min alignment 131072 exceeds 64 KiB".into(),
        );
        let propagated_align = format_bridge_init_error(0, -5, &bad_align.to_string());
        assert!(propagated_align.contains("VK_EXT_external_memory_host"), "{propagated_align}");
        assert!(propagated_align.contains("64 KiB"), "{propagated_align}");
    }

    #[test]
    fn calls_pass_until_closed() {
        // SAFETY: the fake takes nothing.
        assert_eq!(unsafe { dispatch(fake, 0, 7, std::ptr::null_mut()) }, 7);
        close();
        assert!(closed());
        // SAFETY: as above.
        assert_eq!(unsafe { dispatch(fake, 0, 7, std::ptr::null_mut()) }, ENDING);
        assert_eq!(INSIDE.load(SeqCst), 0);
    }
}

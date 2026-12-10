//! PE side (a Windows DLL): loads the Linux library through Wine's
//! `NtQueryVirtualMemory(MemoryWineLoadUnixLibByName)` and calls into it through
//! ntdll's `__wine_unix_call_dispatcher`. A plain DLL: it does not need to be a
//! "builtin" DLL, because the unix library is loaded by explicit path.
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleA(n: *const u8) -> *mut c_void;
    fn GetProcAddress(m: *mut c_void, n: *const u8) -> *mut c_void;
    fn GetCurrentProcess() -> *mut c_void;
}

#[repr(C)]
struct UnicodeString { length: u16, max: u16, buffer: *const u16 }

include!("../../codes.rs");

const MEMORY_WINE_LOAD_UNIX_LIB_BY_NAME: u32 = 1002;

static FUNCS: AtomicU64 = AtomicU64::new(0);
static DISPATCH: AtomicU64 = AtomicU64::new(0);

/// Load the unix library at `path` (a Unix path, e.g. "/tmp/x/libumem_unix.so"). 0 = ok, else NTSTATUS / -1.
///
/// # Safety
/// `path` must point to a valid NUL-terminated byte string.
#[no_mangle]
pub unsafe extern "C" fn umem_init(path: *const u8) -> i32 {
    let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
    let dispatcher = GetProcAddress(ntdll, c"__wine_unix_call_dispatcher".as_ptr().cast()) as *const u64;
    let query = GetProcAddress(ntdll, c"NtQueryVirtualMemory".as_ptr().cast());
    if dispatcher.is_null() || query.is_null() { return -1; }
    DISPATCH.store(*dispatcher, Ordering::Relaxed);
    // "/tmp/x/lib.so" -> "\??\Z:\tmp\x\lib.so"
    let mut s = String::new();
    s.push_str("\\??\\Z:");
    let mut i = 0;
    while *path.add(i) != 0 { let c = *path.add(i) as char; s.push(if c == '/' { '\\' } else { c }); i += 1; }
    let w: Vec<u16> = s.encode_utf16().collect();
    let us = UnicodeString { length: (w.len() * 2) as u16, max: (w.len() * 2) as u16, buffer: w.as_ptr() };
    type Query = unsafe extern "system" fn(*mut c_void, *const c_void, u32, *mut c_void, usize, *mut usize) -> i32;
    let query: Query = std::mem::transmute(query);
    let mut res = [0u64; 2];
    let st = query(GetCurrentProcess(), &us as *const _ as *const c_void, MEMORY_WINE_LOAD_UNIX_LIB_BY_NAME,
        res.as_mut_ptr() as *mut c_void, 16, std::ptr::null_mut());
    if st != 0 { return st; }
    FUNCS.store(res[1], Ordering::Relaxed);
    0
}

/// Call the unix side: code = OP_*, `c` the argument block. Returns the NTSTATUS of the dispatch (0 = ok);
/// the call's own result is `c.ret`.
///
/// # Safety
/// `c` must point to a valid, writable `Call` block for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn umem_call(code: u32, c: *mut Call) -> i32 {
    let disp = DISPATCH.load(Ordering::Relaxed);
    if disp == 0 { (*c).ret = -1000; return -1; }
    type D = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;
    let disp: D = std::mem::transmute(disp);
    disp(FUNCS.load(Ordering::Relaxed), code, c as *mut c_void)
}

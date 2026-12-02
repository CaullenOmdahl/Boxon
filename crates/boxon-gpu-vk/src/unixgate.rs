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

/// The status a refused call returns (`STATUS_PROCESS_IS_TERMINATING`).
pub const ENDING: i32 = 0xC000_010A_u32 as i32;

/// How long [`close`] waits for the calls under way.
const DRAIN: std::time::Duration = std::time::Duration::from_secs(2);

/// Calls under way, and whether the gate is closed.
static INSIDE: AtomicU32 = AtomicU32::new(0);
static CLOSED: AtomicBool = AtomicBool::new(false);

/// The library's dispatcher, in ntdll's `__wine_unix_call_dispatcher` form.
pub type Dispatcher = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;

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

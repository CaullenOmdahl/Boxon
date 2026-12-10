//! `BOXON_UMEM_CPU_PROBE=1` (diagnostic, off by default): which pool pages shown through the title's cached CPU view spaces the
//! title's CPU really reads or writes, and how often.
//!
//! Every [`PERIOD`] a thread takes all access from [`PAGES`] random 64 KiB view pages of the cached CPU spaces
//! (viewspace.rs) for [`WINDOW`]. The first access to such a page faults; the handler (registered ahead of the
//! guards' in boxon-gpu-vk watch.rs) notes read or write, gives the page its old protection back and lets the access
//! run again (a write to a guarded block then faults into the guards as before). Per pool page: windows sampled,
//! windows whose first access was a read, a write. A page touched every frame is hit in nearly every 100 ms window;
//! one touched once per stream-in or at load almost never.
//!
//! Known risks of a probe run (why it is off by default and its runs are not picture runs): a kernel write
//! (ReadFile) into a page while it has no access fails (EFAULT) instead of faulting; a guard that changes a sampled
//! page's protection during the window is overwritten by the restore.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};

const PAGE: usize = 64 << 10;
const PAGES: usize = 64;
const PERIOD: std::time::Duration = std::time::Duration::from_millis(1000);
const WINDOW: std::time::Duration = std::time::Duration::from_millis(100);

/// Sampled now: view page address -> (pool page, old protection).
static ARMED: LazyLock<Mutex<HashMap<usize, (u64, u32)>>> = LazyLock::new(Default::default);
/// Per pool page: (windows, first access read, first access write).
static SEEN: LazyLock<Mutex<HashMap<u64, [u32; 3]>>> = LazyLock::new(Default::default);
static ON: AtomicBool = AtomicBool::new(false);

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Starts the probe if `BOXON_UMEM_CPU_PROBE=1`.
pub(crate) fn start() {
    if !boxon_core::env::flag("BOXON_UMEM_CPU_PROBE") || ON.swap(true, Ordering::Relaxed) {
        return;
    }
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    // SAFETY: a handler that only looks at its own pages.
    unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
    std::thread::Builder::new().name("umem-cpu-probe".into()).spawn(run).ok();
    tracing::warn!("umem CPU probe on (BOXON_UMEM_CPU_PROBE=1): not a picture or performance run");
}

unsafe extern "system" fn on_fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1] & !(PAGE - 1);
    let Some((page, old)) = ARMED.lock().unwrap_or_else(|e| e.into_inner()).remove(&at) else {
        // A page whose window just ended: the probe thread gave the protection back (under ARMED's lock) after this
        // thread faulted. Run the access again if the page allows it now; else it is not the probe's fault.
        return if allowed(r.ExceptionInformation[1], r.ExceptionInformation[0] == 1) { CONTINUE_EXECUTION } else { CONTINUE_SEARCH };
    };
    let mut was = 0;
    // SAFETY: a view page of the title's whose protection the probe took.
    unsafe { VirtualProtect(at as *const _, PAGE, old, &mut was) };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let e = seen.entry(page).or_default();
    e[if r.ExceptionInformation[0] == 1 { 2 } else { 1 }] += 1;
    CONTINUE_EXECUTION
}

fn run() {
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    loop {
        std::thread::sleep(PERIOD - WINDOW);
        let picks = super::viewspace::cpu_view_pages(PAGES, &mut seed);
        {
            let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
            for (at, page) in picks {
                // A page picked twice must not be armed twice: the second call would note PAGE_NOACCESS as its old
                // protection, and the restore would leave the page without access (b4's first retry crashed so).
                if armed.contains_key(&at) {
                    continue;
                }
                let mut old = 0;
                // SAFETY: a view page of the title's, shown through umem; the old protection comes back after.
                if unsafe { VirtualProtect(at as *const _, PAGE, PAGE_NOACCESS, &mut old) } != 0 {
                    armed.insert(at, (page, old));
                    SEEN.lock().unwrap_or_else(|e| e.into_inner()).entry(page).or_default()[0] += 1;
                }
            }
        }
        std::thread::sleep(WINDOW);
        // The protection goes back before the entry leaves the map (both under the lock): a fault in between finds
        // the entry, or, after it, a page that allows the access again (`on_fault`).
        let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
        for (&at, &(_, old)) in armed.iter() {
            let mut was = 0;
            // SAFETY: as above.
            unsafe { VirtualProtect(at as *const _, PAGE, old, &mut was) };
        }
        armed.clear();
    }
}

/// Whether the page at `at` allows a read (or a write) now.
fn allowed(at: usize, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: an all-zero `MEMORY_BASIC_INFORMATION` is a valid value (plain integers and pointers).
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a query into a local.
    if unsafe { VirtualQuery(at as *const _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
        return false;
    }
    let p = m.Protect & 0xff;
    // PAGE_READONLY 2, PAGE_READWRITE 4, PAGE_WRITECOPY 8, PAGE_EXECUTE_READ 0x20, _READWRITE 0x40, _WRITECOPY 0x80.
    if write { matches!(p, 4 | 8 | 0x40 | 0x80) } else { matches!(p, 2 | 4 | 8 | 0x20 | 0x40 | 0x80) }
}

/// Per pool page: (windows, read, write).
pub(crate) fn seen() -> HashMap<u64, [u32; 3]> {
    SEEN.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

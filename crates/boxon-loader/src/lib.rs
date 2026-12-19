//! Runs a target binary's original x86-64 code natively, inside our process.
//!
//! D3D12.X / GDK target executables are x86-64 PE32+ images built for a Zen 2
//! CPU, so the machine code needs no translation. What differs is the
//! platform underneath, so the loader's job is to:
//!
//! 1. [`prepare()`] a lightly patched copy of the image (pure, portable): mark
//!    it as a DLL, remove its entry point and import directory, and detach
//!    its TLS callbacks, so the Windows loader maps it, relocates it,
//!    allocates its static TLS and registers its unwind tables, but runs
//!    none of its code and resolves none of its imports;
//! 2. load that copy as a real module (debuggers, profilers, crash dumps
//!    and stack walks all see it); this step is Windows-only;
//! 3. map the DLLs the title ships beside it the same way
//!    (`load_title_dlls`);
//! 4. bind every import ourselves through an [`ImportResolver`], our
//!    runtime (`boxon-hle`), the host or the title's DLLs, and route
//!    anything unresolved to a generated stub that reports exactly what
//!    was called;
//! 5. initialise the title's DLLs, then run TLS callbacks and the entry
//!    point on a thread with the stack size the image asks for; from then
//!    on, pass every thread start and end on to the attached images.

#[cfg(windows)]
mod crash;
pub mod descriptor_sites;
#[cfg(windows)]
mod console_insn;
#[cfg(any(windows, test))]
mod console_insn_decode;
#[cfg(windows)]
pub mod hooks;
#[cfg(all(windows, feature = "diagnostics"))]
mod patch;
pub mod frame_rate;
pub mod pattern;
pub mod prepare;
pub mod resolution;
pub mod resolution_discover;
pub mod resolve;
#[cfg(windows)]
mod sse4a_patch;
#[cfg(any(windows, test))]
mod sse4a_thunk;
#[cfg(all(windows, feature = "diagnostics"))]
mod stacks;
#[cfg(windows)]
mod threads;
#[cfg(windows)]
mod thunks;
#[cfg(windows)]
mod tls;
#[cfg(windows)]
mod windows;
#[cfg(any(windows, test))]
mod wine_sync;
#[cfg(windows)]
pub use wine_sync::patch_wait_on_address_race;
#[cfg(windows)]
pub mod write_sites;

/// Returns `true` when crash reporting and fatal abort paths should be suppressed in favor of
/// a clean exit (`0`) because intentional process shutdown (`lifecycle::end`) is active (#513).
///
/// Active-session exceptions (`shutting_down == false`) MUST always return `false` so genuine
/// crashes continue to write full crash reports.
#[cfg_attr(not(windows), allow(dead_code))]
#[inline]
pub(crate) fn should_suppress_shutdown_crash(shutting_down: bool) -> bool {
    shutting_down
}

#[cfg(windows)]
pub use crash::{
    locate, log_crash, log_crashes_to, note_title_output, on_crash, report_crashes,
    report_unhandled,
};
#[cfg(all(windows, feature = "diagnostics"))]
pub use crash::save_on_crash;
#[cfg(all(windows, feature = "diagnostics"))]
pub use patch::CodeWrite;
pub use prepare::{PrepareError, PreparedImage, prepare};
pub use resolve::{ImportResolver, Provenance, Resolution};
#[cfg(all(windows, feature = "diagnostics"))]
pub use stacks::{dump_stacks, dump_stacks_on_schedule};
#[cfg(windows)]
pub use threads::{before_threads_end, disable_thread_calls};
#[cfg(windows)]
pub use thunks::{UnimplementedPolicy, unimplemented_call_count};
#[cfg(windows)]
pub use windows::{
    BindReport, LoadedImage, MissingImport, WithTitleDlls, load, load_title_dll, load_title_dlls,
};

/// `DLL_PROCESS_ATTACH`, for TLS callbacks.
pub const DLL_PROCESS_ATTACH: u32 = 1;
/// `DLL_PROCESS_DETACH`.
pub const DLL_PROCESS_DETACH: u32 = 0;

#[cfg(test)]
mod shutdown_crash_tests {
    use super::should_suppress_shutdown_crash;

    #[test]
    fn shutdown_flag_suppresses_crash_reporting_only_when_shutting_down_513() {
        assert!(
            !should_suppress_shutdown_crash(false),
            "active-session exceptions must still report normally"
        );
        assert!(
            should_suppress_shutdown_crash(true),
            "shutdown-phase exceptions must suppress crash reporting and exit cleanly"
        );
    }
}

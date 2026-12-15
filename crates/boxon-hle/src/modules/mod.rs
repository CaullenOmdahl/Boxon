//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `boxon census` over your targets to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

// Built for tests everywhere; registered on Windows only.
#[cfg(any(windows, test))]
pub mod apu;
pub mod audio;
pub mod display;
pub mod dsp;
pub mod dualsense_output;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
pub mod hid_reports;
#[cfg(windows)]
pub mod hidpad;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
pub mod mouse;
#[cfg(windows)]
pub mod net;
pub mod pad_map;
pub mod party;
pub mod sdl_pads;
pub mod speech;
pub mod storage;
pub mod switch_hid;
pub mod vk_hle;
pub mod wgi_triggers;
pub mod xasync;
pub mod xg;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
pub mod xnetworking;
pub mod xpackage;
pub mod xsapi;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

use crate::HleModule;

/// Everything that must happen before the process ends, from every way it
/// does: controllers go still, then the unix library takes no more calls.
/// Safe to call more than once.
pub fn before_process_end() {
    // INVARIANT (#515): release desktop cursor capture on every exit path.
    mouse::release_cursor();
    // INVARIANT (#222): a pad keeps its motors and trigger resistance after
    // its handle closes, so every exit path releases it here. Since #284
    // that is every HID pad's output, not only the DualSense's, and every
    // Xbox pad's impulse trigger motors (`wgi_triggers`, native Windows).
    // INVARIANT (#296): the SDL3 library's pads stop before `unixgate::close`
    // refuses the calls that would stop them.
    sdl_pads::shutdown();
    #[cfg(windows)]
    {
        for output in hidpad::outputs() {
            output.shutdown();
        }
        for output in wgi_triggers::outputs() {
            output.shutdown();
        }
        // INVARIANT (#297): a Switch pad switched to full reports for its
        // factory calibration goes back to simple mode, as it was found; one
        // found in full mode stays there (`switch_hid::FoundMode`).
        hidpad::restore_report_modes();
    }
    boxon_gpu_vk::unixgate::close();
}

/// For a crash the process may not get past: stops controller motors,
/// trigger resistance and impulse triggers without waiting on any lock.
pub fn quiet_controllers() {
    // INVARIANT (#515): release desktop cursor capture even on crash/panic.
    mouse::release_cursor();
    sdl_pads::quiet();
    #[cfg(windows)]
    {
        for output in hidpad::outputs() {
            output.quiet_now();
        }
        for output in wgi_triggers::outputs() {
            output.quiet_now();
        }
    }
}

/// Installs (once) a panic hook that quiets every controller output before
/// the previous hook runs; the first output writer to start calls it.
#[cfg(windows)]
pub(crate) fn quiet_controllers_on_panic() {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            // INVARIANT (#222): a panic never leaves a pad vibrating; since
            // #284 that covers the impulse trigger motors too.
            quiet_controllers();
            previous(info);
        }));
    });
}

pub(crate) fn all() -> Vec<HleModule> {
    vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        vk_hle::d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
        xsapi::module(),
        party::module(),
        #[cfg(windows)]
        apu::module(),
        #[cfg(windows)]
        media::module(),
        #[cfg(windows)]
        vk_hle::dstorage::module(),
        #[cfg(windows)]
        files::module(),
        #[cfg(windows)]
        lifecycle::module(),
        #[cfg(windows)]
        net::module(),
        #[cfg(windows)]
        vk_hle::xmem::module(),
        #[cfg(windows)]
        xsystem::module(),
    ]
}

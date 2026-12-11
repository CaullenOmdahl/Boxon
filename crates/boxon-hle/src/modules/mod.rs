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
#[cfg(windows)]
pub mod dualsense;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub mod net;
pub mod party;
pub mod speech;
pub mod storage;
pub mod vk_hle;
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

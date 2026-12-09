//! The display and what the system shell does for a title: HDR mode, screen
//! timeout deferrals, launching URIs, screenshots.
//!
//! ## Ownership, Threading, and Dataflow
//! Static COM-style runtime singletons ([`HDR_OBJECT`], [`SHELL_OBJECT`], [`CAPTURE_OBJECT`])
//! answer `QueryApiImpl` queries from any title thread without heap allocation. Process-wide HDR
//! capability overrides (`HDR_OVERRIDE`) sit behind a poison-safe `Mutex` so plugins can configure
//! [`set_hdr_override`] on startup or from host callbacks while concurrent title threads invoke
//! `XDisplayTryEnableHdrMode` (`try_enable_hdr`, slot `0x20`), writing `XDisplayHdrModeInfo` into
//! caller-owned buffers when enabled or falling back to default SDR mode when `None`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

#[cfg(windows)]
use super::xgameruntime::put;
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, add_ref, missing, text,
};

/// HDR mode provider GUID; asked for with [`HDR_IID`] since 2020.
pub const HDR_PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
/// HDR mode interface GUID (`XDisplayTryEnableHdrMode`).
pub const HDR_IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);
/// Launching URIs and screen timeout deferrals; the interface id is the
/// provider's.
pub const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);
/// Screenshots and clips.
pub const CAPTURE_PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// 2026 GDK D3D12.X targets use this IID; it calls 0x28 (take a
/// screenshot) with the public API's arguments.
pub const CAPTURE_IID_2026: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);

/// Static COM-style object backing `XDisplayTryEnableHdrMode`.
pub static HDR_OBJECT: Object = Object::new("hdr", &HDR_VTABLE);
/// Static COM-style object backing URI launch and display timeout deferrals.
pub static SHELL_OBJECT: Object = Object::new("shell", &SHELL_VTABLE);
/// Static COM-style object backing GDK screenshot and clip capture queries.
pub static CAPTURE_OBJECT: Object = Object::new("capture", &CAPTURE_VTABLE);

/// `(provider, iid, object)` table registered with `xgameruntime::QueryApiImpl`.
pub const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_PROVIDER, &HDR_OBJECT),
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_PROVIDER, &CAPTURE_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

type This = *const Object;

/// Plugin override for GDK `XDisplayTryEnableHdrMode` (`xmp.display.v1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrOverride {
    /// Whether `XDisplayTryEnableHdrMode` reports `Enabled` (`1`) or `Disabled` (`2`).
    pub enabled: bool,
    /// Minimum tone-map luminance in nits (`minToneMapLuminance`).
    pub min_tone_map_luminance: f32,
    /// Peak tone-map luminance in nits (`maxToneMapLuminance`).
    pub max_tone_map_luminance: f32,
    /// Maximum full-frame tone-map luminance in nits (`maxFullFrameToneMapLuminance`).
    pub max_full_frame_tone_map_luminance: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DisplayHdrModeInfo {
    min_tone_map_luminance: f32,
    max_tone_map_luminance: f32,
    max_full_frame_tone_map_luminance: f32,
}

/// `XDisplayHdrModeResult::Enabled`.
const HDR_MODE_ENABLED: u32 = 1;
/// `XDisplayHdrModeResult::Disabled`.
const HDR_MODE_DISABLED: u32 = 2;

static HDR_OVERRIDE: std::sync::Mutex<Option<HdrOverride>> = std::sync::Mutex::new(None);

/// Sets or clears the GDK HDR capability override (`xmp.display.v1`).
///
/// Passing `None` restores the default SDR behavior (`XDisplayHdrModeResult::Disabled`).
pub fn set_hdr_override(ov: Option<HdrOverride>) {
    *HDR_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner()) = ov;
}

/// Returns the active GDK HDR capability override, or `None` when using default SDR behavior.
pub fn hdr_override() -> Option<HdrOverride> {
    *HDR_OVERRIDE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Answers GDK `XDisplayTryEnableHdrMode` (slot `0x20`): honors [`hdr_override`] when set,
/// otherwise reports `2` (`Disabled`) for default SDR presentation.
extern "system" fn try_enable_hdr(_: This, preference: u32, info: *mut c_void) -> u32 {
    match hdr_override() {
        Some(ov) if ov.enabled => {
            if !info.is_null() {
                // SAFETY: non-null `info` points to a caller-allocated `XDisplayHdrModeInfo`.
                unsafe {
                    info.cast::<DisplayHdrModeInfo>().write(DisplayHdrModeInfo {
                        min_tone_map_luminance: ov.min_tone_map_luminance,
                        max_tone_map_luminance: ov.max_tone_map_luminance,
                        max_full_frame_tone_map_luminance: ov.max_full_frame_tone_map_luminance,
                    });
                }
            }
            tracing::info!(
                preference,
                min_nits = ov.min_tone_map_luminance,
                max_nits = ov.max_tone_map_luminance,
                max_full_frame_nits = ov.max_full_frame_tone_map_luminance,
                "HDR mode: enabled (plugin override)"
            );
            HDR_MODE_ENABLED
        }
        Some(_) => {
            if !info.is_null() {
                // SAFETY: non-null `info` points to a caller-allocated `XDisplayHdrModeInfo`.
                unsafe {
                    info.cast::<DisplayHdrModeInfo>()
                        .write(DisplayHdrModeInfo::default());
                }
            }
            tracing::info!(preference, "HDR mode: disabled (plugin override)");
            HDR_MODE_DISABLED
        }
        None => {
            tracing::info!(preference, "HDR mode: disabled (SDR presentation)");
            HDR_MODE_DISABLED
        }
    }
}

/// Nothing launches URIs for the title: no store, browser or console app
/// exists here, and the console's are online services.
extern "system" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> HRESULT {
    tracing::info!(uri = text(uri).unwrap_or_default(), "URI not launched");
    NOT_SUPPORTED
}

/// A deferral keeps the host display on, as on the console, through a
/// power request; the handle is that request.
#[cfg(windows)]
extern "system" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    use windows_sys::Win32::System::Power::{
        PowerCreateRequest, PowerRequestDisplayRequired, PowerSetRequest,
    };
    use windows_sys::Win32::System::Threading::{
        POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT,
    };
    if out.is_null() {
        return super::xasync::E_INVALIDARG;
    }
    let mut reason: Vec<u16> = "Title display deferral\0".encode_utf16().collect();
    let mut context = REASON_CONTEXT {
        Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
        ..Default::default()
    };
    context.Reason.SimpleReasonString = reason.as_mut_ptr();
    // SAFETY: a valid context; the string is copied by the call.
    let request = unsafe { PowerCreateRequest(&context) };
    if request as isize == -1 {
        return last_error();
    }
    // SAFETY: the request we just created.
    if unsafe { PowerSetRequest(request, PowerRequestDisplayRequired) } == 0 {
        let hr = last_error();
        // SAFETY: as above; not handed out.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(request) };
        return hr;
    }
    put(out, request)
}

#[cfg(windows)]
extern "system" fn close_deferral(_: This, handle: *mut c_void) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Power::{PowerClearRequest, PowerRequestDisplayRequired};
    if !handle.is_null() {
        // SAFETY: a request from `acquire_deferral`.
        unsafe {
            PowerClearRequest(handle, PowerRequestDisplayRequired);
            CloseHandle(handle);
        }
    }
}

#[cfg(windows)]
fn last_error() -> HRESULT {
    // SAFETY: no preconditions.
    let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    (0x8007_0000 | (code & 0xffff)) as i32
}

// shortcut: screenshots fail as if capture were unavailable. Taking one needs
// a hook in the GPU side: the last presented frame read back as BGRA8 (size,
// row pitch, bytes) on request, e.g. `boxon_gpu_vk::last_frame() ->
// Option<Frame>`, copied from the back buffer after `PresentX`.
extern "system" fn take_screenshot(_: This, _user: *const c_void, _result: *mut c_void) -> HRESULT {
    tracing::info!("screenshot not taken");
    NOT_SUPPORTED
}

static HDR_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);

#[cfg(windows)]
static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);
#[cfg(not(windows))]
static SHELL_VTABLE: Methods<4> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),
]);

static CAPTURE_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),    // 0x18 diagnostic screenshot
    missing::<4> as *const (),    // 0x20 diagnostic clip
    take_screenshot as *const (), // 0x28
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    static HDR_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(windows)]
    #[test]
    fn sdr_and_display_deferrals() {
        use crate::modules::xgameruntime::S_OK;
        let _guard = HDR_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_hdr_override(None);
        type Hdr = extern "system" fn(This, u32, *mut c_void) -> u32;
        assert_eq!(
            method::<Hdr>(&HDR_OBJECT, 0x20)(&HDR_OBJECT, 0, std::ptr::null_mut()),
            2
        );
        type Acquire = extern "system" fn(This, *mut *mut c_void) -> HRESULT;
        type Close = extern "system" fn(This, *mut c_void);
        let mut handle = std::ptr::null_mut();
        assert_eq!(
            method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, &mut handle),
            S_OK
        );
        assert!(!handle.is_null());
        method::<Close>(&SHELL_OBJECT, 0x28)(&SHELL_OBJECT, handle);
    }

    #[test]
    fn hdr_override_enables_disables_and_falls_back_to_default() {
        let _guard = HDR_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct ResetHdr;
        impl Drop for ResetHdr {
            fn drop(&mut self) {
                set_hdr_override(None);
            }
        }
        let _reset = ResetHdr;
        set_hdr_override(None);

        type Hdr = extern "system" fn(This, u32, *mut c_void) -> u32;
        let query_hdr = method::<Hdr>(&HDR_OBJECT, 0x20);

        assert_eq!(hdr_override(), None);
        assert_eq!(query_hdr(&HDR_OBJECT, 0, std::ptr::null_mut()), 2);

        let enabled = HdrOverride {
            enabled: true,
            min_tone_map_luminance: 0.01,
            max_tone_map_luminance: 1000.0,
            max_full_frame_tone_map_luminance: 600.0,
        };
        set_hdr_override(Some(enabled));
        assert_eq!(hdr_override(), Some(enabled));

        let mut info = DisplayHdrModeInfo::default();
        assert_eq!(
            query_hdr(&HDR_OBJECT, 0, (&raw mut info).cast::<c_void>()),
            1
        );
        assert_eq!(
            info,
            DisplayHdrModeInfo {
                min_tone_map_luminance: 0.01,
                max_tone_map_luminance: 1000.0,
                max_full_frame_tone_map_luminance: 600.0,
            }
        );
        assert_eq!(query_hdr(&HDR_OBJECT, 1, std::ptr::null_mut()), 1);

        let disabled = HdrOverride {
            enabled: false,
            min_tone_map_luminance: 0.05,
            max_tone_map_luminance: 800.0,
            max_full_frame_tone_map_luminance: 400.0,
        };
        set_hdr_override(Some(disabled));
        assert_eq!(hdr_override(), Some(disabled));
        assert_eq!(
            query_hdr(&HDR_OBJECT, 0, (&raw mut info).cast::<c_void>()),
            2
        );
        assert_eq!(info, DisplayHdrModeInfo::default());

        set_hdr_override(None);
        assert_eq!(hdr_override(), None);
        assert_eq!(query_hdr(&HDR_OBJECT, 0, std::ptr::null_mut()), 2);
    }
}

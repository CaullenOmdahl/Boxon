//! Which input backend a run reads and drives pads with (`#296`), and why.
//!
//! The HLE is a Windows process, native or under Wine / Proton. It reads pads one of three
//! ways ([`InputBackend`]):
//!
//! * **`unixlib`**: under Wine, through Boxon's native SDL3 library (`input-unix`,
//!   `libboxon_input_unix.so`, a Wine unix library like `libvkback_unix.so`). Wine's own
//!   XInput / HID view of the pads is not read at all, so each pad has one owner.
//! * **`native`**: native Windows: XInput, Boxon's HID reader, and `Windows.Gaming.Input` for
//!   Xbox impulse triggers.
//! * **`hid`**: the same XInput + HID reader through Windows APIs, without
//!   `Windows.Gaming.Input`: Wine's translation (`SetupDi*` / `HidD_*` -> winebus -> hidraw)
//!   under Wine, or the native path minus impulse triggers on Windows.
//!
//! `BOXON_INPUT_BACKEND` ([`BackendRequest`], persisted as `[controller] input_backend` and
//! exported by `ControllerSettings::to_env`, Rule 10) asks for one; [`select`] decides with what
//! the run has, and the HLE logs the choice and its reason once. [`InputBackend::platform`] is
//! the [`Platform`] `Family::support` describes features for, so the launcher shows what the
//! chosen backend drives.
//!
//! Threading: values only.

use serde::{Deserialize, Serialize};

use super::family::Platform;

/// The variable a run reads.
pub const BACKEND_VAR: &str = "BOXON_INPUT_BACKEND";

/// What the user asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendRequest {
    /// `unixlib` under Wine when the library loads and SDL3 starts, else `hid`; `native` on
    /// Windows.
    #[default]
    Auto,
    Unixlib,
    Hid,
    Native,
}

impl BackendRequest {
    pub const ALL: [BackendRequest; 4] = [
        BackendRequest::Auto,
        BackendRequest::Unixlib,
        BackendRequest::Hid,
        BackendRequest::Native,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            BackendRequest::Auto => "auto",
            BackendRequest::Unixlib => "unixlib",
            BackendRequest::Hid => "hid",
            BackendRequest::Native => "native",
        }
    }

    /// Parses an id, ignoring case and spaces; anything unknown (or empty) is
    /// [`BackendRequest::Auto`].
    pub fn parse(raw: &str) -> BackendRequest {
        BackendRequest::ALL
            .into_iter()
            .find(|r| r.as_str().eq_ignore_ascii_case(raw.trim()))
            .unwrap_or_default()
    }
}

/// How a run reads pads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputBackend {
    /// Boxon's SDL3 unix library (under Wine only).
    Unixlib,
    /// XInput + HID + `Windows.Gaming.Input` (native Windows only).
    Native,
    /// XInput + HID through Windows APIs, no `Windows.Gaming.Input`.
    Hid,
}

impl InputBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            InputBackend::Unixlib => "unixlib",
            InputBackend::Native => "native",
            InputBackend::Hid => "hid",
        }
    }

    /// What `Family::support` describes this backend with.
    pub fn platform(self) -> Platform {
        match self {
            InputBackend::Unixlib => Platform::Unixlib,
            InputBackend::Native => Platform::NativeWindows,
            InputBackend::Hid => Platform::Wine,
        }
    }

    /// Whether this backend reads Wine's / Windows' XInput slots and HID interfaces.
    ///
    /// INVARIANT (#296): one owner per physical pad. Under `unixlib` SDL3 reads every pad, so
    /// XInput, the HID reader (and its `IG_` interfaces) and `Windows.Gaming.Input` are never
    /// asked: a pad Wine also presents as XInput / HID is not read twice, and its rumble goes
    /// only to SDL (`#222`: rumble follows the device that plays the slot).
    pub fn reads_windows_pads(self) -> bool {
        self != InputBackend::Unixlib
    }

    /// Whether Xbox impulse triggers go through `Windows.Gaming.Input`.
    pub fn uses_wgi(self) -> bool {
        self == InputBackend::Native
    }
}

/// The backend a run uses and why (logged once).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub backend: InputBackend,
    pub reason: String,
}

/// Decides the backend for `request` in a process that runs under Wine (`on_wine`) or not.
/// `unixlib` loads the SDL3 library and starts SDL (`Ok` with a detail such as SDL's version,
/// `Err` with why not); it is called only when its answer can be used, so a run that asks for
/// `hid` or runs natively never loads SDL.
pub fn select(
    request: BackendRequest,
    on_wine: bool,
    unixlib: impl FnOnce() -> Result<String, String>,
) -> Selection {
    let pick = |backend, reason: String| Selection { backend, reason };
    match (request, on_wine) {
        (BackendRequest::Hid, _) => pick(
            InputBackend::Hid,
            "BOXON_INPUT_BACKEND=hid: XInput and HID through Windows APIs".into(),
        ),
        (BackendRequest::Native, false) => pick(
            InputBackend::Native,
            "BOXON_INPUT_BACKEND=native: XInput, HID and Windows.Gaming.Input".into(),
        ),
        (BackendRequest::Native, true) => pick(
            InputBackend::Hid,
            "BOXON_INPUT_BACKEND=native under Wine: Wine has no Windows.Gaming.Input, so XInput and HID through Wine".into(),
        ),
        (BackendRequest::Auto, false) => pick(
            InputBackend::Native,
            "auto on native Windows: XInput, HID and Windows.Gaming.Input".into(),
        ),
        (BackendRequest::Unixlib, false) => pick(
            InputBackend::Native,
            "BOXON_INPUT_BACKEND=unixlib on native Windows: there is no unix library, so XInput, HID and Windows.Gaming.Input".into(),
        ),
        (BackendRequest::Auto | BackendRequest::Unixlib, true) => {
            let asked = if request == BackendRequest::Auto {
                "auto under Wine"
            } else {
                "BOXON_INPUT_BACKEND=unixlib"
            };
            match unixlib() {
                Ok(detail) => pick(
                    InputBackend::Unixlib,
                    format!("{asked}: Boxon's SDL3 input library ({detail})"),
                ),
                Err(why) => pick(
                    InputBackend::Hid,
                    format!(
                        "{asked}: the SDL3 input library is unavailable ({why}); XInput and HID through Wine"
                    ),
                ),
            }
        }
    }
}

/// What a run is expected to pick, for the launcher: whether the runtime will run under Wine
/// and whether the input library file is where the run will look for it. The run itself also
/// needs SDL3 to start; its log says what it picked.
pub fn expected(request: BackendRequest, on_wine: bool, library_found: bool) -> InputBackend {
    select(request, on_wine, || {
        if library_found {
            Ok("expected".into())
        } else {
            Err("library not found".into())
        }
    })
    .backend
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_parse_and_round_trip() {
        for r in BackendRequest::ALL {
            assert_eq!(BackendRequest::parse(r.as_str()), r);
        }
        assert_eq!(BackendRequest::parse(" UnixLib "), BackendRequest::Unixlib);
        assert_eq!(BackendRequest::parse(""), BackendRequest::Auto);
        assert_eq!(BackendRequest::parse("sdl"), BackendRequest::Auto);
        assert_eq!(BackendRequest::default(), BackendRequest::Auto);
    }

    /// The selection table with injected availability: unixlib (Wine + library + SDL3),
    /// native Windows, and Wine HID.
    #[test]
    fn selection_follows_the_table() {
        let ok = || Ok::<_, String>("SDL 3.4.22".into());
        let missing = || Err::<String, _>("SDL3 not found".into());
        let never = || -> Result<String, String> { panic!("must not load SDL here") };
        use BackendRequest as R;
        use InputBackend as B;
        let cases: [(R, bool, Option<bool>, B); 12] = [
            (R::Auto, true, Some(true), B::Unixlib),
            (R::Auto, true, Some(false), B::Hid),
            (R::Auto, false, None, B::Native),
            (R::Unixlib, true, Some(true), B::Unixlib),
            (R::Unixlib, true, Some(false), B::Hid),
            (R::Unixlib, false, None, B::Native),
            (R::Hid, true, None, B::Hid),
            (R::Hid, false, None, B::Hid),
            (R::Native, true, None, B::Hid),
            (R::Native, false, None, B::Native),
            (R::Auto, true, Some(true), B::Unixlib),
            (R::Hid, true, None, B::Hid),
        ];
        for (request, wine, library, want) in cases {
            let got = match library {
                Some(true) => select(request, wine, ok),
                Some(false) => select(request, wine, missing),
                None => select(request, wine, never),
            };
            assert_eq!(
                got.backend, want,
                "{request:?} wine={wine} library={library:?}"
            );
            assert!(!got.reason.is_empty());
        }
        let fallback = select(R::Auto, true, missing);
        assert!(
            fallback.reason.contains("SDL3 not found"),
            "{}",
            fallback.reason
        );
        assert!(select(R::Unixlib, true, ok).reason.contains("SDL 3.4.22"));
    }

    #[test]
    fn backends_map_to_platforms_and_owners() {
        assert_eq!(InputBackend::Unixlib.platform(), Platform::Unixlib);
        assert_eq!(InputBackend::Native.platform(), Platform::NativeWindows);
        assert_eq!(InputBackend::Hid.platform(), Platform::Wine);
        assert!(!InputBackend::Unixlib.reads_windows_pads());
        assert!(
            InputBackend::Hid.reads_windows_pads() && InputBackend::Native.reads_windows_pads()
        );
        assert!(InputBackend::Native.uses_wgi());
        assert!(!InputBackend::Hid.uses_wgi() && !InputBackend::Unixlib.uses_wgi());
        assert_eq!(
            expected(BackendRequest::Auto, true, true),
            InputBackend::Unixlib
        );
        assert_eq!(
            expected(BackendRequest::Auto, true, false),
            InputBackend::Hid
        );
        assert_eq!(
            expected(BackendRequest::Auto, false, true),
            InputBackend::Native
        );
    }
}

//! SDL3 loaded at run time: `dlopen` of the first SDL3 that loads ([`candidates`]) and a table of
//! the functions the library calls (`Fns`), behind [`Sdl`].
//!
//! **Which SDL3** ([`candidates`], tried in order, the first that opens and has every function
//! wins; `op::INIT` reports which one, the PE side logs it):
//! 1. `BOXON_SDL3_LIB` ([`SDL3_VAR`]): an explicit path, for a user or a test.
//! 2. `libSDL3.so.0` **bundled next to this library**: the directory of this library as Wine
//!    loaded it and of its canonical path (the builtin stub's `x86_64-unix/boxon_input.so` is a
//!    symlink to `../../libboxon_input_unix.so`), found with `dladdr` on this library's own
//!    code, never from the working directory. The packages ship the build host's SDL3 there,
//!    because Steam's pressure-vessel runtime container may not expose the host's.
//! 3. The system's `libSDL3.so.0` (the dynamic linker's search).
//!
//! No link-time dependency: a machine without any SDL3 (or with ones too old to have a function in
//! `Fns`) gets an `Err` from [`DlSdl::load`] naming every attempt, which `op::INIT` reports as
//! `input_abi::ST_NO_SDL`, and the PE side falls back to the Wine HID path. SDL is never
//! unloaded once it is used (`SDL_Quit` stops it; the handle stays open for the life of the
//! process, so no function pointer outlives its code); a candidate that lacks a function is
//! closed before the next is tried.
//!
//! Threading: one `DlSdl` lives behind the library's mutex; it holds raw `SDL_Gamepad`
//! pointers, which SDL lets any thread use.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, OsStr, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use input_abi::{
    CAP_PLAYER_LED, CAP_RGB_LED, CAP_RUMBLE, CAP_TRIGGER_RUMBLE, CONNECTION_UNKNOWN,
    CONNECTION_WIRED, CONNECTION_WIRELESS,
};

use crate::sdl::{EVENT_SIZE, PadInfo, Sdl, SdlEvent, decode_event};

/// The soname SDL3 installs (`libsdl3`, SDL 3.2 and later), and the file name a bundled copy has.
pub const SONAME: &str = "libSDL3.so.0";

/// The variable naming an SDL3 to try first.
pub const SDL3_VAR: &str = "BOXON_SDL3_LIB";

/// Where an SDL3 candidate comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// [`SDL3_VAR`].
    Env,
    /// Next to this library.
    Bundled,
    /// The dynamic linker's search for [`SONAME`].
    System,
}

impl Origin {
    pub fn as_str(self) -> &'static str {
        match self {
            Origin::Env => SDL3_VAR,
            Origin::Bundled => "bundled",
            Origin::System => "system",
        }
    }
}

/// The SDL3 libraries to try, in order: `env` ([`SDL3_VAR`], when set and not empty), then
/// [`SONAME`] in each of `lib_dirs` (this library's directories, [`lib_dirs`]) that `is_file`
/// says has one, then the bare [`SONAME`] for the dynamic linker.
///
/// INVARIANT (#296): an explicit path wins, a bundled copy next to this library comes before the
/// system's, and the bundled copy is looked up next to the library, never in the working
/// directory.
pub fn candidates(
    env: Option<&OsStr>,
    lib_dirs: &[PathBuf],
    is_file: impl Fn(&Path) -> bool,
) -> Vec<(Origin, PathBuf)> {
    let mut out = Vec::new();
    if let Some(env) = env.filter(|v| !v.is_empty()) {
        out.push((Origin::Env, PathBuf::from(env)));
    }
    for dir in lib_dirs {
        let bundled = dir.join(SONAME);
        if is_file(&bundled) && !out.iter().any(|(_, p)| *p == bundled) {
            out.push((Origin::Bundled, bundled));
        }
    }
    out.push((Origin::System, PathBuf::from(SONAME)));
    out
}

/// The directories a bundled SDL3 may sit in for a library loaded as `path` (canonically
/// `canonical`): `path`'s directory, then `canonical`'s when it differs (a symlinked stub).
pub fn lib_dirs(path: &Path, canonical: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for dir in [Some(path), canonical]
        .into_iter()
        .flatten()
        .filter_map(Path::parent)
    {
        if !dir.as_os_str().is_empty() && !dirs.iter().any(|d| d == dir) {
            dirs.push(dir.to_path_buf());
        }
    }
    dirs
}

/// Tries `candidates` in order with `open`; the first that opens wins. `Err` names every attempt
/// and why it failed.
pub fn load_first<T>(
    candidates: &[(Origin, PathBuf)],
    mut open: impl FnMut(&Path) -> Result<T, String>,
) -> Result<(T, Origin, PathBuf), String> {
    let mut failed = Vec::new();
    for (origin, path) in candidates {
        match open(path) {
            Ok(loaded) => return Ok((loaded, *origin, path.clone())),
            Err(why) => failed.push(format!("{} {}: {why}", origin.as_str(), path.display())),
        }
    }
    Err(format!("SDL3 not found ({})", failed.join("; ")))
}

/// The file the code at `addr` was loaded from (`dladdr`), as the loader names it.
fn file_of(addr: *const c_void) -> Option<PathBuf> {
    // SAFETY: an all-zero `Dl_info` is valid (null pointers); dladdr fills it.
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    // SAFETY: any address may be asked about; 0 means none.
    if unsafe { libc::dladdr(addr, &mut info) } == 0 || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: the loader's NUL-terminated name, valid while the object is loaded.
    let name = unsafe { CStr::from_ptr(info.dli_fname) };
    Some(PathBuf::from(OsStr::from_bytes(name.to_bytes())))
}

/// This library's directories ([`lib_dirs`] of its own file, found with `dladdr`).
fn this_lib_dirs() -> Vec<PathBuf> {
    let anchor = this_lib_dirs as fn() -> Vec<PathBuf>;
    let Some(path) = file_of(anchor as *const c_void) else {
        return Vec::new();
    };
    let canonical = std::fs::canonicalize(&path).ok();
    lib_dirs(&path, canonical.as_deref())
}

/// `SDL_INIT_GAMEPAD` (implies joystick and events).
const INIT_GAMEPAD: u32 = 0x0000_2000;

/// `SDL_PROP_GAMEPAD_CAP_*` names and the `CAP_*` bit each sets, read per pad from
/// `SDL_GetGamepadProperties` when it opens.
///
/// INVARIANT (#296): `CAP_TRIGGER_RUMBLE` is SDL's own answer for this pad on this connection
/// (`SDL_PROP_GAMEPAD_CAP_TRIGGER_RUMBLE_BOOLEAN`; false over USB through Linux's `xpad`), never
/// the model's, so the PE side folds trigger cues into the grips where SDL has no trigger motors
/// (`sdl_pads::trigger_motors_missing`).
const CAPS: [(&CStr, u32); 4] = [
    (c"SDL.joystick.cap.rumble", CAP_RUMBLE),
    (c"SDL.joystick.cap.trigger_rumble", CAP_TRIGGER_RUMBLE),
    (c"SDL.joystick.cap.rgb_led", CAP_RGB_LED),
    (c"SDL.joystick.cap.player_led", CAP_PLAYER_LED),
];

type Gamepad = *mut c_void;

/// An `SDL_Event`: a 128-byte union, 8-byte aligned (it holds `Uint64` timestamps).
#[repr(C, align(8))]
struct RawEvent([u8; EVENT_SIZE]);

macro_rules! sdl_fns {
    ($($name:ident: $ty:ty = $sym:literal;)*) => {
        /// The SDL3 functions the library calls.
        struct Fns {
            $($name: $ty,)*
        }

        impl Fns {
            /// Looks every function up in `handle`.
            ///
            /// # Safety
            /// `handle` is a live `dlopen` handle of SDL3, whose exports have these C types.
            unsafe fn resolve(handle: *mut c_void) -> Result<Fns, String> {
                Ok(Fns {
                    $($name: {
                        // SAFETY: `handle` is live (caller); the name is NUL terminated.
                        let at = unsafe { libc::dlsym(handle, $sym.as_ptr()) };
                        if at.is_null() {
                            return Err(format!(
                                "no {}: SDL 3.2 or later is needed",
                                $sym.to_string_lossy()
                            ));
                        }
                        // SAFETY: the symbol is SDL3's function of this C signature.
                        unsafe { std::mem::transmute::<*mut c_void, $ty>(at) }
                    },)*
                })
            }
        }
    };
}

sdl_fns! {
    set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool = c"SDL_SetHint";
    init: unsafe extern "C" fn(u32) -> bool = c"SDL_Init";
    quit: unsafe extern "C" fn() = c"SDL_Quit";
    get_error: unsafe extern "C" fn() -> *const c_char = c"SDL_GetError";
    get_version: unsafe extern "C" fn() -> c_int = c"SDL_GetVersion";
    add_mapping: unsafe extern "C" fn(*const c_char) -> c_int = c"SDL_AddGamepadMapping";
    pump_events: unsafe extern "C" fn() = c"SDL_PumpEvents";
    poll_event: unsafe extern "C" fn(*mut RawEvent) -> bool = c"SDL_PollEvent";
    open: unsafe extern "C" fn(u32) -> Gamepad = c"SDL_OpenGamepad";
    close: unsafe extern "C" fn(Gamepad) = c"SDL_CloseGamepad";
    vendor: unsafe extern "C" fn(Gamepad) -> u16 = c"SDL_GetGamepadVendor";
    product: unsafe extern "C" fn(Gamepad) -> u16 = c"SDL_GetGamepadProduct";
    name: unsafe extern "C" fn(Gamepad) -> *const c_char = c"SDL_GetGamepadName";
    kind: unsafe extern "C" fn(Gamepad) -> c_int = c"SDL_GetGamepadType";
    connection: unsafe extern "C" fn(Gamepad) -> c_int = c"SDL_GetGamepadConnectionState";
    properties: unsafe extern "C" fn(Gamepad) -> u32 = c"SDL_GetGamepadProperties";
    get_bool: unsafe extern "C" fn(u32, *const c_char, bool) -> bool = c"SDL_GetBooleanProperty";
    button: unsafe extern "C" fn(Gamepad, c_int) -> bool = c"SDL_GetGamepadButton";
    axis: unsafe extern "C" fn(Gamepad, c_int) -> i16 = c"SDL_GetGamepadAxis";
    rumble: unsafe extern "C" fn(Gamepad, u16, u16, u32) -> bool = c"SDL_RumbleGamepad";
    rumble_triggers: unsafe extern "C" fn(Gamepad, u16, u16, u32) -> bool = c"SDL_RumbleGamepadTriggers";
    set_led: unsafe extern "C" fn(Gamepad, u8, u8, u8) -> bool = c"SDL_SetGamepadLED";
    set_player: unsafe extern "C" fn(Gamepad, c_int) -> bool = c"SDL_SetGamepadPlayerIndex";
    send_effect: unsafe extern "C" fn(Gamepad, *const c_void, c_int) -> bool = c"SDL_SendGamepadEffect";
}

/// SDL3 through `dlopen`.
pub struct DlSdl {
    fns: Fns,
    open: BTreeMap<u32, Gamepad>,
    /// Which SDL3 this is, for `op::INIT` ([`Sdl::origin`]).
    origin: String,
}

// SAFETY: SDL's gamepad functions may be called from any thread; the library calls them under
// its own mutex only, so a `DlSdl` is never used by two threads at once.
unsafe impl Send for DlSdl {}

/// `dlopen`s `path` and resolves `Fns`; a handle without every function is closed again.
fn open_sdl(path: &Path) -> Result<Fns, String> {
    let name = CString::new(path.as_os_str().as_bytes()).map_err(|_| "NUL in path".to_owned())?;
    // SAFETY: a NUL-terminated name; RTLD_LOCAL keeps SDL's symbols out of Wine's way.
    let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        // SAFETY: dlerror returns a message for the failed dlopen, or null.
        let why = unsafe { libc::dlerror() };
        return Err(if why.is_null() {
            "not found".to_owned()
        } else {
            // SAFETY: a NUL-terminated message owned by libdl.
            unsafe { CStr::from_ptr(why) }
                .to_string_lossy()
                .into_owned()
        });
    }
    // SAFETY: a live handle of a library named SDL3; checked symbol by symbol.
    match unsafe { Fns::resolve(handle) } {
        Ok(fns) => Ok(fns),
        Err(why) => {
            // SAFETY: nothing from this handle is kept.
            unsafe { libc::dlclose(handle) };
            Err(why)
        }
    }
}

impl DlSdl {
    /// Loads the first SDL3 of [`candidates`] that has every function in `Fns`. `Err` names
    /// every attempt.
    pub fn load() -> Result<DlSdl, String> {
        let env = std::env::var_os(SDL3_VAR);
        let candidates = candidates(env.as_deref(), &this_lib_dirs(), Path::is_file);
        let (fns, origin, path) = load_first(&candidates, open_sdl)?;
        // The file the dynamic linker picked (for the system search), else the path tried.
        let file = file_of(fns.init as *const c_void).unwrap_or(path);
        Ok(DlSdl {
            fns,
            open: BTreeMap::new(),
            origin: format!("{}: {}", origin.as_str(), file.display()),
        })
    }

    fn error(&self) -> String {
        // SAFETY: SDL_GetError never returns null in SDL3 (an empty string at worst); checked anyway.
        let at = unsafe { (self.fns.get_error)() };
        if at.is_null() {
            return String::new();
        }
        // SAFETY: SDL's NUL-terminated, thread-local error text.
        unsafe { CStr::from_ptr(at) }.to_string_lossy().into_owned()
    }

    fn pad(&self, id: u32) -> Option<Gamepad> {
        self.open.get(&id).copied()
    }

    fn state(&self, pad: Gamepad) -> (u32, [i16; 6]) {
        let mut buttons = 0u32;
        for b in 0..input_abi::button::COUNT {
            // SAFETY: an open gamepad; out-of-range buttons read as up.
            if unsafe { (self.fns.button)(pad, c_int::from(b)) } {
                buttons |= 1 << b;
            }
        }
        // SAFETY: as above, axes 0..6.
        let axes = std::array::from_fn(|a| unsafe { (self.fns.axis)(pad, a as c_int) });
        (buttons, axes)
    }
}

impl Sdl for DlSdl {
    fn origin(&self) -> String {
        self.origin.clone()
    }

    fn set_hint(&mut self, name: &str, value: &str) {
        let (Ok(name), Ok(value)) = (CString::new(name), CString::new(value)) else {
            return;
        };
        // SAFETY: NUL-terminated strings SDL copies.
        unsafe { (self.fns.set_hint)(name.as_ptr(), value.as_ptr()) };
    }

    fn init(&mut self) -> Result<u32, String> {
        // SAFETY: plain call.
        let version = unsafe { (self.fns.get_version)() };
        // SAFETY: plain call.
        if unsafe { (self.fns.init)(INIT_GAMEPAD) } {
            Ok(version as u32)
        } else {
            Err(format!("SDL_Init: {}", self.error()))
        }
    }

    fn add_mapping(&mut self, line: &str) -> bool {
        let Ok(line) = CString::new(line) else {
            return false;
        };
        // SAFETY: a NUL-terminated line SDL copies; -1 is an error.
        unsafe { (self.fns.add_mapping)(line.as_ptr()) >= 0 }
    }

    fn pump(&mut self) {
        // SAFETY: plain call.
        unsafe { (self.fns.pump_events)() };
    }

    fn poll_event(&mut self) -> Option<SdlEvent> {
        let mut raw = RawEvent([0; EVENT_SIZE]);
        // SAFETY: room for one `SDL_Event`.
        unsafe { (self.fns.poll_event)(&mut raw) }.then(|| decode_event(&raw.0))
    }

    fn open(&mut self, id: u32) -> Option<PadInfo> {
        // SAFETY: an id from an ADDED event; null when it does not open.
        let pad = unsafe { (self.fns.open)(id) };
        if pad.is_null() {
            return None;
        }
        self.open.insert(id, pad);
        // SAFETY: an open gamepad.
        let props = unsafe { (self.fns.properties)(pad) };
        let caps = CAPS
            .iter()
            // SAFETY: valid properties id (0 reads every default) and NUL-terminated names.
            .filter(|(name, _)| unsafe { (self.fns.get_bool)(props, name.as_ptr(), false) })
            .fold(0, |all, (_, bit)| all | bit);
        // SAFETY: an open gamepad; the name may be null.
        let name = unsafe { (self.fns.name)(pad) };
        let name = if name.is_null() {
            String::new()
        } else {
            // SAFETY: SDL's NUL-terminated name, valid while the pad is open.
            unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        // SAFETY: an open gamepad.
        let connection = match unsafe { (self.fns.connection)(pad) } {
            1 => CONNECTION_WIRED,
            2 => CONNECTION_WIRELESS,
            _ => CONNECTION_UNKNOWN,
        };
        let (buttons, axes) = self.state(pad);
        Some(PadInfo {
            // SAFETY: an open gamepad.
            vendor: unsafe { (self.fns.vendor)(pad) },
            // SAFETY: as above.
            product: unsafe { (self.fns.product)(pad) },
            name,
            // SAFETY: as above.
            kind: u8::try_from(unsafe { (self.fns.kind)(pad) }).unwrap_or(0),
            connection,
            caps,
            buttons,
            axes,
        })
    }

    fn snapshot(&mut self, id: u32) -> Option<(u32, [i16; 6])> {
        self.pad(id).map(|pad| self.state(pad))
    }

    fn close(&mut self, id: u32) {
        if let Some(pad) = self.open.remove(&id) {
            // SAFETY: a gamepad this table opened, closed once.
            unsafe { (self.fns.close)(pad) };
        }
    }

    fn rumble(&mut self, id: u32, low: u16, high: u16, ms: u32) -> bool {
        // SAFETY: an open gamepad.
        self.pad(id)
            .is_some_and(|pad| unsafe { (self.fns.rumble)(pad, low, high, ms) })
    }

    fn rumble_triggers(&mut self, id: u32, left: u16, right: u16, ms: u32) -> bool {
        // SAFETY: an open gamepad.
        self.pad(id)
            .is_some_and(|pad| unsafe { (self.fns.rumble_triggers)(pad, left, right, ms) })
    }

    fn set_led(&mut self, id: u32, [r, g, b]: [u8; 3]) -> bool {
        // SAFETY: an open gamepad.
        self.pad(id)
            .is_some_and(|pad| unsafe { (self.fns.set_led)(pad, r, g, b) })
    }

    fn set_player(&mut self, id: u32, index: i32) -> bool {
        // SAFETY: an open gamepad.
        self.pad(id)
            .is_some_and(|pad| unsafe { (self.fns.set_player)(pad, index) })
    }

    fn send_effect(&mut self, id: u32, data: &[u8]) -> bool {
        // SAFETY: an open gamepad; SDL copies `data.len()` bytes.
        self.pad(id).is_some_and(|pad| unsafe {
            (self.fns.send_effect)(pad, data.as_ptr().cast(), data.len() as c_int)
        })
    }

    fn quit(&mut self) {
        for (_, pad) in std::mem::take(&mut self.open) {
            // SAFETY: gamepads this table opened, closed once.
            unsafe { (self.fns.close)(pad) };
        }
        // SAFETY: plain call; SDL is not used after it (the library's state is `Shut`).
        unsafe { (self.fns.quit)() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_event_buffer_is_an_sdl_event() {
        assert_eq!(size_of::<RawEvent>(), 128);
        assert_eq!(align_of::<RawEvent>(), 8);
    }

    /// INVARIANT (#296) P7: `BOXON_SDL3_LIB`, then a copy bundled next to the library (as loaded,
    /// then canonical), then the system's; a directory without a copy is skipped.
    #[test]
    fn sdl3_is_searched_explicit_then_bundled_then_system() {
        let dirs = lib_dirs(
            Path::new("/opt/boxon/wine/x86_64-unix/boxon_input.so"),
            Some(Path::new("/opt/boxon/libboxon_input_unix.so")),
        );
        assert_eq!(
            dirs,
            [
                PathBuf::from("/opt/boxon/wine/x86_64-unix"),
                PathBuf::from("/opt/boxon")
            ]
        );
        let bundled = |p: &Path| p == Path::new("/opt/boxon/libSDL3.so.0");
        let env = OsStr::new("/home/me/sdl/libSDL3.so.0");
        assert_eq!(
            candidates(Some(env), &dirs, bundled),
            [
                (Origin::Env, PathBuf::from("/home/me/sdl/libSDL3.so.0")),
                (Origin::Bundled, PathBuf::from("/opt/boxon/libSDL3.so.0")),
                (Origin::System, PathBuf::from("libSDL3.so.0")),
            ]
        );
        // No variable (or an empty one) and nothing bundled: the system's only.
        for env in [None, Some(OsStr::new(""))] {
            assert_eq!(
                candidates(env, &dirs, |_| false),
                [(Origin::System, PathBuf::from("libSDL3.so.0"))]
            );
        }
        // Loaded by its real path: one directory, one bundled candidate.
        let real = Path::new("/opt/boxon/libboxon_input_unix.so");
        let dirs = lib_dirs(real, Some(real));
        assert_eq!(dirs, [PathBuf::from("/opt/boxon")]);
        assert_eq!(candidates(None, &dirs, bundled).len(), 2);
        // A bare name has no directory to look in (never the working directory).
        assert!(lib_dirs(Path::new("libboxon_input_unix.so"), None).is_empty());
    }

    #[test]
    fn the_first_sdl3_that_loads_wins_and_failures_say_why() {
        let list = candidates(
            Some(OsStr::new("/bad/libSDL3.so.0")),
            &[PathBuf::from("/opt/boxon")],
            |_| true,
        );
        let mut tried = Vec::new();
        let (loaded, origin, path) = load_first(&list, |p| {
            tried.push(p.to_path_buf());
            if p.starts_with("/bad") {
                Err("cannot open".to_owned())
            } else {
                Ok(7)
            }
        })
        .unwrap();
        assert_eq!(
            (loaded, origin, path.as_path()),
            (7, Origin::Bundled, Path::new("/opt/boxon/libSDL3.so.0"))
        );
        assert_eq!(tried.len(), 2, "the system's is not tried once one loaded");

        let none = load_first(&list, |_| Err::<(), _>("no".to_owned())).unwrap_err();
        assert_eq!(
            none,
            "SDL3 not found (BOXON_SDL3_LIB /bad/libSDL3.so.0: no; \
             bundled /opt/boxon/libSDL3.so.0: no; system libSDL3.so.0: no)"
        );
    }

    /// `dladdr` names this code's file (the test binary here; the `.so` in a run).
    #[test]
    fn this_library_finds_its_own_directory() {
        let dirs = this_lib_dirs();
        assert!(!dirs.is_empty());
        assert!(dirs.iter().all(|d| d.is_absolute()), "{dirs:?}");
    }
}

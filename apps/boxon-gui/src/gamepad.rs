//! Host gamepad poller for Boxon Launcher navigation and menu haptics (#339).
//!
//! Ownership & threading: owned by the launcher UI thread (`HostGamepad` is polled on a UI timer
//! while the launcher is focused and no game is running). When a game launches, the caller calls
//! `HostGamepad::set_suspended(true)`, which closes all open handles and shuts down the SDL3
//! gamepad subsystem (Unix) or stops XInput polling/rumble (Windows) so the running title owns
//! every controller exclusively.
//!
//! Zero link-time dependency on SDL3 or XInput:
//! - Unix dynamically `dlopen`s `libSDL3.so.0` (`BOXON_SDL3_LIB`, executable-adjacent, system).
//! - Windows dynamically `LoadLibraryW`s `xinput1_4.dll` (fallback `xinput9_1_0.dll`).
//! - Missing libraries degrade to a silent no-op.

use std::time::{Duration, Instant};

use boxon_core::controller::Family;

/// Normalized launcher navigation button event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PadButton {
    Up,
    Down,
    Left,
    Right,
    A,
    B,
    X,
    Y,
    Lb,
    Rb,
    View,
    Menu,
    Guide,
}

impl PadButton {
    const ALL: [PadButton; 13] = [
        PadButton::Up,
        PadButton::Down,
        PadButton::Left,
        PadButton::Right,
        PadButton::A,
        PadButton::B,
        PadButton::X,
        PadButton::Y,
        PadButton::Lb,
        PadButton::Rb,
        PadButton::View,
        PadButton::Menu,
        PadButton::Guide,
    ];

    #[inline]
    const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    #[inline]
    const fn dir_index(self) -> Option<usize> {
        match self {
            PadButton::Up => Some(0),
            PadButton::Down => Some(1),
            PadButton::Left => Some(2),
            PadButton::Right => Some(3),
            _ => None,
        }
    }
}

/// Platform-independent merged snapshot of connected host gamepads.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RawPadSnapshot {
    /// Bitmask of held [`PadButton`]s (`1 << button as u8`).
    pub buttons: u16,
    /// Left stick X in `-1.0..=1.0` (right positive).
    pub left_x: f32,
    /// Left stick Y in `-1.0..=1.0` (up positive).
    pub left_y: f32,
}

impl RawPadSnapshot {
    #[inline]
    pub fn press(&mut self, button: PadButton) {
        self.buttons |= button.bit();
    }
}

/// Pure stick-deadzone + directional repeat-rate state machine.
///
/// Directional inputs (`Up`, `Down`, `Left`, `Right`) combine D-pad and left stick, emit once on
/// rising edge, then repeat after `initial_delay` every `repeat_interval`. Non-directional
/// buttons (`A`, `B`, `X`, `Y`, `Lb`, `Rb`, `View`, `Menu`, `Guide`) are strictly edge-triggered.
#[derive(Debug, Clone)]
pub struct PadRepeatState {
    deadzone: f32,
    initial_delay: Duration,
    repeat_interval: Duration,
    prev_mask: u16,
    dir_next_repeat: [Option<Instant>; 4],
}

impl Default for PadRepeatState {
    fn default() -> Self {
        Self::new(0.45, Duration::from_millis(360), Duration::from_millis(100))
    }
}

impl PadRepeatState {
    /// Creates a new repeat state with custom stick deadzone (`0.05..=0.95`) and repeat timings.
    pub fn new(deadzone: f32, initial_delay: Duration, repeat_interval: Duration) -> Self {
        Self {
            deadzone: deadzone.clamp(0.05, 0.95),
            initial_delay,
            repeat_interval,
            prev_mask: 0,
            dir_next_repeat: [None; 4],
        }
    }

    /// Clears held button and repeat timers (called when suspending/resuming).
    pub fn reset(&mut self) {
        self.prev_mask = 0;
        self.dir_next_repeat = [None; 4];
    }

    /// Returns `true` if `button` (including stick-mapped directions) is currently held.
    pub fn is_held(&self, button: PadButton) -> bool {
        (self.prev_mask & button.bit()) != 0
    }

    /// Advances the state machine with `snap` at timestamp `now` and returns emitted button events.
    pub fn update(&mut self, snap: RawPadSnapshot, now: Instant) -> Vec<PadButton> {
        let mut mask = snap.buttons;
        if snap.left_y >= self.deadzone {
            mask |= PadButton::Up.bit();
        } else if snap.left_y <= -self.deadzone {
            mask |= PadButton::Down.bit();
        }
        if snap.left_x <= -self.deadzone {
            mask |= PadButton::Left.bit();
        } else if snap.left_x >= self.deadzone {
            mask |= PadButton::Right.bit();
        }

        let newly = mask & !self.prev_mask;
        self.prev_mask = mask;

        let mut events = Vec::new();
        for btn in PadButton::ALL {
            let bit = btn.bit();
            let held = (mask & bit) != 0;
            if let Some(di) = btn.dir_index() {
                if (newly & bit) != 0 {
                    events.push(btn);
                    self.dir_next_repeat[di] = Some(now + self.initial_delay);
                } else if held {
                    if let Some(next_at) = self.dir_next_repeat[di]
                        && now >= next_at
                    {
                        events.push(btn);
                        self.dir_next_repeat[di] = Some(now + self.repeat_interval);
                    }
                } else {
                    self.dir_next_repeat[di] = None;
                }
            } else if (newly & bit) != 0 {
                events.push(btn);
            }
        }
        events
    }
}

/// Metadata for a live connected host controller resolved via [`Family`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectedPad {
    /// Raw product string reported by SDL3 / XInput.
    pub raw_name: String,
    /// USB/Bluetooth vendor ID (`0` when unknown).
    pub vendor: u16,
    /// USB/Bluetooth product ID (`0` when unknown).
    pub product: u16,
    /// Resolved Boxon controller family (`DualShock 4`, `DualSense`, `Xbox Series X|S controller`, ...).
    pub family: Family,
    /// `Some(true)` for wireless/Bluetooth, `Some(false)` for wired USB, `None` when unknown.
    pub wireless: Option<bool>,
}

impl ConnectedPad {
    /// Human-friendly display name preferring [`Family::label`] when non-generic.
    pub fn display_label(&self) -> String {
        if self.family != Family::Generic {
            self.family.label().to_owned()
        } else if !self.raw_name.trim().is_empty() {
            self.raw_name.trim().to_owned()
        } else {
            "Controller".to_owned()
        }
    }
}

/// Cross-platform host gamepad poller for launcher UI navigation & menu haptics.
pub struct HostGamepad {
    repeat: PadRepeatState,
    suspended: bool,
    connected_pads: Vec<ConnectedPad>,
    backend: platform::Backend,
}

impl Default for HostGamepad {
    fn default() -> Self {
        Self::new()
    }
}

impl HostGamepad {
    /// Creates a new poller, dynamically probing SDL3 (Unix) or XInput (Windows).
    /// Degrades to a silent no-op if no host gamepad library is available.
    pub fn new() -> Self {
        Self {
            repeat: PadRepeatState::default(),
            suspended: false,
            connected_pads: Vec::new(),
            backend: platform::Backend::new(),
        }
    }

    /// Polls connected gamepads and returns any newly triggered or repeated [`PadButton`] events.
    pub fn poll_events(&mut self) -> Vec<PadButton> {
        if self.suspended {
            return Vec::new();
        }
        let now = Instant::now();
        let (snap, pads) = self.backend.poll(now);
        self.connected_pads = pads;
        self.repeat.update(snap, now)
    }

    /// Triggers short tactile feedback on the primary connected controller (`0.0..=1.0`).
    pub fn rumble(&mut self, low: f32, high: f32, duration_ms: u32) {
        if self.suspended {
            return;
        }
        let lo = (low.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16;
        let hi = (high.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16;
        self.backend.rumble(lo, hi, duration_ms, Instant::now());
    }

    /// Suspends or resumes host gamepad access.
    ///
    /// INVARIANT (#339): While a title is running (`suspended == true`), `HostGamepad` releases
    /// all SDL3/XInput handles so the title's own `gameinput` owns every physical controller.
    pub fn set_suspended(&mut self, suspended: bool) {
        if self.suspended == suspended {
            return;
        }
        self.suspended = suspended;
        self.repeat.reset();
        if suspended {
            self.connected_pads.clear();
            self.backend.suspend();
        } else {
            self.backend.resume();
        }
    }

    /// Metadata for all currently connected host gamepads in backend poll order.
    pub fn connected_pads(&self) -> &[ConnectedPad] {
        &self.connected_pads
    }

    /// Resolved [`Family`] of the primary connected host gamepad, if any.
    pub fn primary_family(&self) -> Option<Family> {
        self.connected_pads.first().map(|p| p.family)
    }

    /// Returns `true` if `button` is currently held after the most recent [`Self::poll_events`].
    pub fn is_button_held(&self, button: PadButton) -> bool {
        !self.suspended && self.repeat.is_held(button)
    }
}

#[cfg(unix)]
mod platform {
    use std::collections::BTreeMap;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use boxon_core::controller::Family;

    use super::{ConnectedPad, PadButton, RawPadSnapshot};

    const SDL_INIT_GAMEPAD: u32 = 0x0000_2000;
    const SDL_AXIS_LEFTX: c_int = 0;
    const SDL_AXIS_LEFTY: c_int = 1;

    const SDL_BUTTONS: [(c_int, PadButton); 13] = [
        (0, PadButton::A),
        (1, PadButton::B),
        (2, PadButton::X),
        (3, PadButton::Y),
        (4, PadButton::View),
        (5, PadButton::Guide),
        (6, PadButton::Menu),
        (9, PadButton::Lb),
        (10, PadButton::Rb),
        (11, PadButton::Up),
        (12, PadButton::Down),
        (13, PadButton::Left),
        (14, PadButton::Right),
    ];

    type GamepadPtr = *mut c_void;

    #[repr(C, align(8))]
    struct RawEvent([u8; 128]);

    struct SdlFns {
        set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
        init: unsafe extern "C" fn(u32) -> bool,
        quit_subsystem: unsafe extern "C" fn(u32),
        pump_events: unsafe extern "C" fn(),
        poll_event: unsafe extern "C" fn(*mut RawEvent) -> bool,
        update_gamepads: unsafe extern "C" fn(),
        get_gamepads: unsafe extern "C" fn(*mut c_int) -> *mut u32,
        free: unsafe extern "C" fn(*mut c_void),
        open: unsafe extern "C" fn(u32) -> GamepadPtr,
        close: unsafe extern "C" fn(GamepadPtr),
        name: unsafe extern "C" fn(GamepadPtr) -> *const c_char,
        vendor: unsafe extern "C" fn(GamepadPtr) -> u16,
        product: unsafe extern "C" fn(GamepadPtr) -> u16,
        connection: unsafe extern "C" fn(GamepadPtr) -> c_int,
        button: unsafe extern "C" fn(GamepadPtr, c_int) -> bool,
        axis: unsafe extern "C" fn(GamepadPtr, c_int) -> i16,
        rumble: unsafe extern "C" fn(GamepadPtr, u16, u16, u32) -> bool,
    }

    unsafe fn sym<T>(handle: *mut c_void, name: &CStr) -> Option<T> {
        // SAFETY: `handle` is an open dlopen handle and `name` is NUL-terminated.
        let ptr = unsafe { libc::dlsym(handle, name.as_ptr()) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: caller ensures `T` matches the exact C function pointer signature of `name`.
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }

    fn candidate_paths() -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Some(env_path) = std::env::var_os("BOXON_SDL3_LIB").filter(|v| !v.is_empty()) {
            out.push(PathBuf::from(env_path));
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            let mut dirs = vec![dir.to_path_buf()];
            if let Some(parent) = dir.parent() {
                dirs.push(parent.join("lib/boxon"));
                dirs.push(parent.join("lib64/boxon"));
            }
            for d in dirs {
                let p = d.join("libSDL3.so.0");
                if p.is_file() && !out.contains(&p) {
                    out.push(p);
                }
            }
        }
        out.push(PathBuf::from("libSDL3.so.0"));
        out
    }

    fn try_open_sdl(path: &Path) -> Option<SdlFns> {
        let cstr = CString::new(path.as_os_str().as_bytes()).ok()?;
        // SAFETY: NUL-terminated library path; RTLD_LOCAL avoids symbol collisions.
        let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return None;
        }
        // SAFETY: `handle` is live; every symbol signature matches SDL3's public C ABI.
        let fns = unsafe {
            Some(SdlFns {
                set_hint: sym(handle, c"SDL_SetHint")?,
                init: sym(handle, c"SDL_Init")?,
                quit_subsystem: sym(handle, c"SDL_QuitSubSystem")?,
                pump_events: sym(handle, c"SDL_PumpEvents")?,
                poll_event: sym(handle, c"SDL_PollEvent")?,
                update_gamepads: sym(handle, c"SDL_UpdateGamepads")?,
                get_gamepads: sym(handle, c"SDL_GetGamepads")?,
                free: sym(handle, c"SDL_free")?,
                open: sym(handle, c"SDL_OpenGamepad")?,
                close: sym(handle, c"SDL_CloseGamepad")?,
                name: sym(handle, c"SDL_GetGamepadName")?,
                vendor: sym(handle, c"SDL_GetGamepadVendor")?,
                product: sym(handle, c"SDL_GetGamepadProduct")?,
                connection: sym(handle, c"SDL_GetGamepadConnectionState")?,
                button: sym(handle, c"SDL_GetGamepadButton")?,
                axis: sym(handle, c"SDL_GetGamepadAxis")?,
                rumble: sym(handle, c"SDL_RumbleGamepad")?,
            })
        };
        if fns.is_none() {
            // SAFETY: no function pointer from `handle` escaped.
            unsafe { libc::dlclose(handle) };
        }
        fns
    }

    /// Scans `/dev/input/js*` for devices currently readable by this user.
    fn scan_readable_js_devices() -> Vec<String> {
        let Ok(entries) = std::fs::read_dir("/dev/input") else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if !name_str.starts_with("js") || !name_str[2..].bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if let Ok(cpath) = CString::new(entry.path().as_os_str().as_bytes()) {
                // SAFETY: NUL-terminated path passed to POSIX `access(R_OK)`.
                if unsafe { libc::access(cpath.as_ptr(), libc::R_OK) } == 0 {
                    out.push(name_str.to_owned());
                }
            }
        }
        out.sort();
        out
    }

    /// Returns `true` if `current` contains at least one readable device absent from `previous`.
    pub(super) fn has_new_readable_device(previous: &[String], current: &[String]) -> bool {
        current.iter().any(|dev| !previous.contains(dev))
    }

    pub(super) struct Backend {
        fns: Option<SdlFns>,
        initialized: bool,
        open: BTreeMap<u32, GamepadPtr>,
        last_js_scan: Option<Instant>,
        last_readable_js: Vec<String>,
    }

    impl Backend {
        pub(super) fn new() -> Self {
            let fns = candidate_paths().into_iter().find_map(|p| try_open_sdl(&p));
            Self {
                fns,
                initialized: false,
                open: BTreeMap::new(),
                last_js_scan: None,
                last_readable_js: scan_readable_js_devices(),
            }
        }

        fn ensure_init(&mut self) -> bool {
            if self.initialized {
                return true;
            }
            let Some(ref fns) = self.fns else {
                return false;
            };
            // INVARIANT (#339, #296): Keep Linux signal handlers intact and allow background gamepad
            // events because Slint/winit owns the window instead of SDL3.
            // INVARIANT (#339): Use Linux kernel evdev (hid-playstation / xpad / hid-nintendo) in the
            // launcher UI rather than raw /dev/hidraw so third-party DualShock pads report live buttons/axes
            // without HIDIOCGFEATURE failures, USB resets, or hidraw contention with Wine.
            // SAFETY: static NUL-terminated hint names/values copied by SDL before `SDL_Init`.
            unsafe {
                (fns.set_hint)(c"SDL_NO_SIGNAL_HANDLERS".as_ptr(), c"1".as_ptr());
                (fns.set_hint)(
                    c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS".as_ptr(),
                    c"1".as_ptr(),
                );
                if std::env::var_os("SDL_JOYSTICK_HIDAPI").is_none() {
                    (fns.set_hint)(c"SDL_JOYSTICK_HIDAPI".as_ptr(), c"0".as_ptr());
                }
            }
            // SAFETY: plain SDL3 subsystem init.
            if unsafe { (fns.init)(SDL_INIT_GAMEPAD) } {
                self.initialized = true;
                true
            } else {
                false
            }
        }

        pub(super) fn suspend(&mut self) {
            let Some(ref fns) = self.fns else {
                return;
            };
            for (_, pad) in std::mem::take(&mut self.open) {
                // SAFETY: handle was opened by `SDL_OpenGamepad`.
                unsafe { (fns.close)(pad) };
            }
            if self.initialized {
                // SAFETY: matches `SDL_Init(SDL_INIT_GAMEPAD)`.
                unsafe { (fns.quit_subsystem)(SDL_INIT_GAMEPAD) };
                self.initialized = false;
            }
        }

        pub(super) fn resume(&mut self) {
            // Lazy re-init on next poll.
        }

        pub(super) fn poll(&mut self, now: Instant) -> (RawPadSnapshot, Vec<ConnectedPad>) {
            // INVARIANT (#339): On Linux seats without `input` group membership, systemd-logind
            // applies `uaccess` ACLs to hotplugged Bluetooth/USB controllers asynchronously after
            // udev emits `add`. If SDL3's udev monitor saw `EACCES` before the ACL landed and dropped
            // the device, recycle `SDL_INIT_GAMEPAD` once when a new readable `/dev/input/js*` node
            // appears while no gamepads are open.
            if self.initialized
                && self.open.is_empty()
                && self
                    .last_js_scan
                    .is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_secs(1))
            {
                self.last_js_scan = Some(now);
                let current_js = scan_readable_js_devices();
                let should_reinit = has_new_readable_device(&self.last_readable_js, &current_js);
                self.last_readable_js = current_js;
                if should_reinit {
                    self.suspend();
                }
            }
            if !self.ensure_init() {
                return (RawPadSnapshot::default(), Vec::new());
            }
            let Some(ref fns) = self.fns else {
                return (RawPadSnapshot::default(), Vec::new());
            };
            // Pump and drain pending SDL events so hotplug and background pad updates flush promptly.
            // SAFETY: SDL3 gamepad subsystem is initialized and `ev` is 8-byte aligned for `SDL_Event`.
            unsafe {
                (fns.pump_events)();
                let mut ev = RawEvent([0u8; 128]);
                for _ in 0..256 {
                    if !(fns.poll_event)(&mut ev) {
                        break;
                    }
                }
                (fns.update_gamepads)();
            }
            let mut count: c_int = 0;
            // SAFETY: `SDL_GetGamepads` returns a heap array of `count` IDs freed via `SDL_free`.
            let ids_ptr = unsafe { (fns.get_gamepads)(&mut count) };
            let mut present = Vec::new();
            if !ids_ptr.is_null() {
                if count > 0 {
                    // SAFETY: `ids_ptr` points to `count` valid `u32` IDs.
                    let slice = unsafe { std::slice::from_raw_parts(ids_ptr, count as usize) };
                    present.extend_from_slice(slice);
                }
                // SAFETY: allocated by `SDL_GetGamepads`.
                unsafe { (fns.free)(ids_ptr.cast()) };
            }

            // Close unplugged gamepads.
            let stale: Vec<u32> = self
                .open
                .keys()
                .copied()
                .filter(|id| !present.contains(id))
                .collect();
            for id in stale {
                if let Some(pad) = self.open.remove(&id) {
                    // SAFETY: valid open gamepad handle.
                    unsafe { (fns.close)(pad) };
                }
            }
            // Open newly connected gamepads.
            for id in present {
                self.open.entry(id).or_insert_with(|| {
                    // SAFETY: `id` came directly from `SDL_GetGamepads`.
                    unsafe { (fns.open)(id) }
                });
            }
            self.open.retain(|_, pad| !pad.is_null());

            let mut snap = RawPadSnapshot::default();
            let mut pads = Vec::with_capacity(self.open.len());
            for &pad in self.open.values() {
                let raw_name = {
                    // SAFETY: valid open gamepad handle.
                    let ptr = unsafe { (fns.name)(pad) };
                    if ptr.is_null() {
                        String::new()
                    } else {
                        // SAFETY: NUL-terminated string owned by SDL while `pad` is open.
                        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
                    }
                };
                // SAFETY: valid open gamepad handle.
                let (vendor, product, conn) =
                    unsafe { ((fns.vendor)(pad), (fns.product)(pad), (fns.connection)(pad)) };
                let family = Family::resolve(vendor, product, &raw_name);
                let wireless = match conn {
                    1 => Some(false),
                    2 => Some(true),
                    _ => None,
                };
                pads.push(ConnectedPad {
                    raw_name,
                    vendor,
                    product,
                    family,
                    wireless,
                });
                for &(sdl_btn, btn) in &SDL_BUTTONS {
                    // SAFETY: valid open gamepad handle.
                    if unsafe { (fns.button)(pad, sdl_btn) } {
                        snap.press(btn);
                    }
                }
                // SAFETY: valid open gamepad handle; SDL Y axis is down-positive, so negate to up-positive.
                let (raw_x, raw_y) = unsafe {
                    ((fns.axis)(pad, SDL_AXIS_LEFTX), (fns.axis)(pad, SDL_AXIS_LEFTY))
                };
                let lx = (f32::from(raw_x) / 32767.0).clamp(-1.0, 1.0);
                let ly = -(f32::from(raw_y) / 32767.0).clamp(-1.0, 1.0);
                if lx.abs() > snap.left_x.abs() {
                    snap.left_x = lx;
                }
                if ly.abs() > snap.left_y.abs() {
                    snap.left_y = ly;
                }
            }
            (snap, pads)
        }

        pub(super) fn rumble(&mut self, low: u16, high: u16, duration_ms: u32, _now: Instant) {
            if !self.initialized {
                return;
            }
            let Some(ref fns) = self.fns else {
                return;
            };
            if let Some(&pad) = self.open.values().next() {
                // SAFETY: valid open gamepad handle.
                unsafe {
                    (fns.rumble)(pad, low, high, duration_ms);
                }
            }
        }
    }

    impl Drop for Backend {
        fn drop(&mut self) {
            self.suspend();
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK, XINPUT_GAMEPAD_DPAD_DOWN,
        XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT, XINPUT_GAMEPAD_DPAD_UP,
        XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION,
    };

    use boxon_core::controller::Family;

    use super::{ConnectedPad, PadButton, RawPadSnapshot};

    const XINPUT_GAMEPAD_GUIDE: u16 = 0x0400;

    type GetStateFn = unsafe extern "system" fn(u32, *mut XINPUT_STATE) -> u32;
    type SetStateFn = unsafe extern "system" fn(u32, *const XINPUT_VIBRATION) -> u32;

    const XINPUT_BUTTONS: [(u16, PadButton); 13] = [
        (XINPUT_GAMEPAD_DPAD_UP, PadButton::Up),
        (XINPUT_GAMEPAD_DPAD_DOWN, PadButton::Down),
        (XINPUT_GAMEPAD_DPAD_LEFT, PadButton::Left),
        (XINPUT_GAMEPAD_DPAD_RIGHT, PadButton::Right),
        (XINPUT_GAMEPAD_A, PadButton::A),
        (XINPUT_GAMEPAD_B, PadButton::B),
        (XINPUT_GAMEPAD_X, PadButton::X),
        (XINPUT_GAMEPAD_Y, PadButton::Y),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, PadButton::Lb),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, PadButton::Rb),
        (XINPUT_GAMEPAD_BACK, PadButton::View),
        (XINPUT_GAMEPAD_START, PadButton::Menu),
        (XINPUT_GAMEPAD_GUIDE, PadButton::Guide),
    ];

    struct XInputFns {
        get_state: GetStateFn,
        set_state: SetStateFn,
    }

    fn load_xinput() -> Option<XInputFns> {
        for dll in ["xinput1_4.dll", "xinput9_1_0.dll"] {
            let wide: Vec<u16> = dll.encode_utf16().chain([0]).collect();
            // SAFETY: NUL-terminated DLL name; stays loaded for process lifetime.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module.is_null() {
                continue;
            }
            // Prefer ordinal 100 (`XInputGetStateEx`) when available so Guide button works too.
            // SAFETY: valid module handle; ordinal 100 or named `XInputGetState`.
            let get_raw = unsafe {
                GetProcAddress(module, 100 as *const u8)
                    .or_else(|| GetProcAddress(module, c"XInputGetState".as_ptr().cast()))
            };
            // SAFETY: valid module handle; named `XInputSetState`.
            let set_raw = unsafe { GetProcAddress(module, c"XInputSetState".as_ptr().cast()) };
            if let (Some(g), Some(s)) = (get_raw, set_raw) {
                // SAFETY: resolved function pointers match XInput's system ABI signatures.
                let get_state = unsafe {
                    std::mem::transmute::<unsafe extern "system" fn() -> isize, GetStateFn>(g)
                };
                // SAFETY: resolved `XInputSetState` matches `SetStateFn`'s system ABI signature.
                let set_state = unsafe {
                    std::mem::transmute::<unsafe extern "system" fn() -> isize, SetStateFn>(s)
                };
                return Some(XInputFns {
                    get_state,
                    set_state,
                });
            }
        }
        None
    }

    pub(super) struct Backend {
        fns: Option<XInputFns>,
        primary_slot: Option<u32>,
        rumble_until: Option<(u32, Instant)>,
    }

    impl Backend {
        pub(super) fn new() -> Self {
            Self {
                fns: load_xinput(),
                primary_slot: None,
                rumble_until: None,
            }
        }

        fn stop_rumble(&mut self) {
            if let (Some(fns), Some((slot, _))) = (&self.fns, self.rumble_until.take()) {
                let zero = XINPUT_VIBRATION {
                    wLeftMotorSpeed: 0,
                    wRightMotorSpeed: 0,
                };
                // SAFETY: valid struct pointer.
                unsafe {
                    (fns.set_state)(slot, &zero);
                }
            }
        }

        pub(super) fn suspend(&mut self) {
            self.stop_rumble();
            self.primary_slot = None;
        }

        pub(super) fn resume(&mut self) {}

        pub(super) fn poll(&mut self, now: Instant) -> (RawPadSnapshot, Vec<ConnectedPad>) {
            if let Some((_, until)) = self.rumble_until
                && now >= until
            {
                self.stop_rumble();
            }
            let Some(ref fns) = self.fns else {
                return (RawPadSnapshot::default(), Vec::new());
            };
            let mut snap = RawPadSnapshot::default();
            let mut first = None;
            let mut pads = Vec::new();
            for slot in 0..4u32 {
                let mut state = XINPUT_STATE::default();
                // SAFETY: `state` is properly initialized and sized for `XINPUT_STATE`.
                if unsafe { (fns.get_state)(slot, &mut state) } != 0 {
                    continue;
                }
                if first.is_none() {
                    first = Some(slot);
                }
                pads.push(ConnectedPad {
                    raw_name: format!("XInput Controller {}", slot + 1),
                    vendor: 0,
                    product: 0,
                    family: Family::XInput,
                    wireless: None,
                });
                for &(mask, btn) in &XINPUT_BUTTONS {
                    if (state.Gamepad.wButtons & mask) != 0 {
                        snap.press(btn);
                    }
                }
                let lx = (f32::from(state.Gamepad.sThumbLX) / 32767.0).clamp(-1.0, 1.0);
                let ly = (f32::from(state.Gamepad.sThumbLY) / 32767.0).clamp(-1.0, 1.0);
                if lx.abs() > snap.left_x.abs() {
                    snap.left_x = lx;
                }
                if ly.abs() > snap.left_y.abs() {
                    snap.left_y = ly;
                }
            }
            self.primary_slot = first;
            (snap, pads)
        }

        pub(super) fn rumble(&mut self, low: u16, high: u16, duration_ms: u32, now: Instant) {
            let Some(ref fns) = self.fns else {
                return;
            };
            let Some(slot) = self.primary_slot else {
                return;
            };
            let vib = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: valid vibration struct.
            unsafe {
                (fns.set_state)(slot, &vib);
            }
            if duration_ms == 0 || (low == 0 && high == 0) {
                self.rumble_until = None;
            } else {
                self.rumble_until = Some((slot, now + Duration::from_millis(u64::from(duration_ms))));
            }
        }
    }

    impl Drop for Backend {
        fn drop(&mut self) {
            self.stop_rumble();
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod platform {
    use std::time::Instant;
    use super::{ConnectedPad, RawPadSnapshot};

    pub(super) struct Backend;
    impl Backend {
        pub(super) fn new() -> Self {
            Self
        }
        pub(super) fn suspend(&mut self) {}
        pub(super) fn resume(&mut self) {}
        pub(super) fn poll(&mut self, _now: Instant) -> (RawPadSnapshot, Vec<ConnectedPad>) {
            (RawPadSnapshot::default(), Vec::new())
        }
        pub(super) fn rumble(&mut self, _low: u16, _high: u16, _duration_ms: u32, _now: Instant) {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stick_deadzone_and_directional_repeat_rate_work_offline() {
        let mut state = PadRepeatState::new(
            0.5,
            Duration::from_millis(300),
            Duration::from_millis(100),
        );
        let t0 = Instant::now();

        // Inside deadzone: no events.
        let inside = RawPadSnapshot {
            buttons: 0,
            left_x: 0.49,
            left_y: -0.49,
        };
        assert!(state.update(inside, t0).is_empty());

        // Cross deadzone right: single rising-edge Right event.
        let right = RawPadSnapshot {
            buttons: 0,
            left_x: 0.75,
            left_y: 0.0,
        };
        assert_eq!(state.update(right, t0 + Duration::from_millis(16)), vec![PadButton::Right]);

        // Held before initial delay elapses: no repeat yet.
        assert!(state.update(right, t0 + Duration::from_millis(250)).is_empty());

        // Past initial delay (16 + 300 = 316 ms): first repeat fires.
        assert_eq!(state.update(right, t0 + Duration::from_millis(320)), vec![PadButton::Right]);

        // Before repeat interval (320 + 100 = 420 ms): quiet.
        assert!(state.update(right, t0 + Duration::from_millis(400)).is_empty());

        // At repeat interval: second repeat fires.
        assert_eq!(state.update(right, t0 + Duration::from_millis(425)), vec![PadButton::Right]);

        // Return stick to neutral, then push up: immediate Up edge.
        assert!(state.update(RawPadSnapshot::default(), t0 + Duration::from_millis(440)).is_empty());
        let up = RawPadSnapshot {
            buttons: 0,
            left_x: 0.0,
            left_y: 0.80,
        };
        assert_eq!(state.update(up, t0 + Duration::from_millis(460)), vec![PadButton::Up]);
    }

    #[test]
    fn non_directional_buttons_are_strictly_edge_triggered_and_reset_clears_state() {
        let mut state = PadRepeatState::default();
        let t0 = Instant::now();

        let mut snap = RawPadSnapshot::default();
        snap.press(PadButton::A);
        snap.press(PadButton::Guide);

        assert_eq!(
            state.update(snap, t0),
            vec![PadButton::A, PadButton::Guide]
        );
        assert!(state.is_held(PadButton::A));
        // Holding past initial delay never repeats A or Guide.
        assert!(state.update(snap, t0 + Duration::from_millis(500)).is_empty());
        assert!(state.update(snap, t0 + Duration::from_secs(2)).is_empty());

        // Release clears is_held; Reset (e.g. suspend/resume) allows fresh rising edge on next press.
        assert!(state.update(RawPadSnapshot::default(), t0 + Duration::from_millis(2500)).is_empty());
        assert!(!state.is_held(PadButton::A));
        state.reset();
        assert_eq!(
            state.update(snap, t0 + Duration::from_secs(3)),
            vec![PadButton::A, PadButton::Guide]
        );
    }

    #[test]
    fn connected_pad_display_label_resolves_usb_ids_to_human_family() {
        let ds4 = ConnectedPad {
            raw_name: "PS4 Controller".to_owned(),
            vendor: 0x054c,
            product: 0x09cc,
            family: Family::resolve(0x054c, 0x09cc, "PS4 Controller"),
            wireless: Some(false),
        };
        assert_eq!(ds4.family, Family::DualShock4);
        assert_eq!(ds4.display_label(), "DualShock 4");

        let generic = ConnectedPad {
            raw_name: "Custom Fightstick".to_owned(),
            vendor: 0x1234,
            product: 0x5678,
            family: Family::resolve(0x1234, 0x5678, "Custom Fightstick"),
            wireless: None,
        };
        assert_eq!(generic.family, Family::Generic);
        assert_eq!(generic.display_label(), "Custom Fightstick");
    }

    #[cfg(unix)]
    #[test]
    fn uaccess_hotplug_detector_triggers_only_on_newly_readable_device() {
        let initial = vec!["js0".to_owned()];
        // Static non-gamepad js0 must never re-trigger SDL re-init.
        assert!(!platform::has_new_readable_device(&initial, &initial));
        // Newly readable Bluetooth/USB pad triggers once.
        let with_pad = vec!["js0".to_owned(), "js1".to_owned()];
        assert!(platform::has_new_readable_device(&initial, &with_pad));
        assert!(!platform::has_new_readable_device(&with_pad, &with_pad));
        // Unplugging does not trigger re-init.
        assert!(!platform::has_new_readable_device(&with_pad, &initial));
    }
}

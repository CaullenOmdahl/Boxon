//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
//!
//! The stand-in pad's keys are matched by **physical scancode**
//! (`boxon_core::key_bindings`, `#274`), never by virtual key: a virtual key
//! follows the label of a key, so on AZERTY or QWERTZ the default WASD cluster
//! landed on the wrong keys. The launcher's rebinding and layout setting reach
//! this module through `BOXON_KEY_BINDINGS`; unset or empty means the defaults
//! of the host's keyboard layout (`auto`): the positional defaults on every
//! layout, the mnemonic ones (X, Y, left trigger) on the key labelled with
//! their letter. The host layout is asked once, per position, with
//! `MapVirtualKeyW(scancode, MAPVK_VSC_TO_VK)` (`host::layout`), and QWERTY is
//! used when the host does not report a recognizable one.
//!
//! Gamepads (`#284`): XInput pads keep their slots; pads Boxon reads over
//! HID (`hidpad`: DualSense, DualShock 4 / 3, Switch, anything a mapping
//! line covers) fill the slots XInput leaves empty. Every pad's reading goes
//! through the user's remap (`pad_map::mapper`, `boxon_core::controller`)
//! before the title sees it, and the pad in slot 0 decides the published
//! prompt style.
//!
//! Rumble goes the other way, on the title's thread under the source lock:
//! `SetRumbleState` -> `Source::rumble` -> [`dispatch_rumble`], then the HID
//! pad's output, the Xbox pad's `Windows.Gaming.Input` output on native
//! Windows (`wgi_triggers`: all four motors, impulse triggers included), or
//! XInput's two grip motors. The outputs (`dualsense_output::Output`) never
//! block the caller on the device.
//!
//! Under Wine / Proton with Boxon's SDL3 input library (`#296`,
//! `BOXON_INPUT_BACKEND`, `sdl_pads`) the library reads every pad instead:
//! the slots go to its pads in connection order, XInput, the HID reader and
//! `Windows.Gaming.Input` are never asked (one owner per physical pad,
//! `sdl_pads::readers`), and rumble goes to the SDL pad's output only.
//!
//! An XInput slot's family (for its remap profile and the prompt style)
//! comes from the slot's own ids (`XInputGetCapabilitiesEx`, read once per
//! connection, `hidpad::slot_family`), so a USB Xbox pad on native Windows,
//! which has no HID interface, still gets its Xbox Series / One / Elite
//! profile.
//!
//! The stand-in pad's keys are matched by **physical scancode**
//! (`boxon_core::key_bindings`, `#274`), never by virtual key: a virtual key
//! follows the label of a key, so on AZERTY or QWERTZ the default WASD cluster
//! landed on the wrong keys. The launcher's rebinding and layout setting reach
//! this module through `BOXON_KEY_BINDINGS`; unset or empty means the defaults
//! of the host's keyboard layout (`auto`): the positional defaults on every
//! layout, the mnemonic ones (X, Y, left trigger) on the key labelled with
//! their letter. The host layout is asked once, per position, with
//! `MapVirtualKeyW(scancode, MAPVK_VSC_TO_VK)` (`host::layout`), and QWERTY is
//! used when the host does not report a recognizable one.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

#[cfg(any(windows, test))]
use super::dualsense_output::{Haptics, Output, ReportSink};
#[cfg(any(windows, test))]
use boxon_core::controller::PadOutput;
use boxon_core::key_bindings::{Action, Bindings, Layout, Scancode, host_position, sc};
use boxon_core::mouse_stick::{
    BTN_MOUSE1, BTN_MOUSE2, BTN_MOUSE3, BTN_MOUSE4, BTN_MOUSE5, MouseStickConfig, MouseStickState,
    SprintToggle,
};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const MOUSE_KIND: u32 = 0x20;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// One-time Phase 0 census logger for distinct `GameInputKind` masks requested
/// by titles (`#515`). Zero overhead after the first occurrence of each bit.
fn record_seen_kind(seen: &AtomicU32, site: &'static str, kind: u32) {
    let prev = seen.fetch_or(kind, Ordering::Relaxed);
    if prev != (prev | kind) {
        tracing::info!(
            site,
            kind = format_args!("{kind:#x}"),
            keyboard = (kind & KEYBOARD_KIND) != 0,
            mouse = (kind & MOUSE_KIND) != 0,
            gamepad = (kind & GAMEPAD_KIND) != 0,
            "GameInput kind census (#515)"
        );
    }
}

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard, the mouse.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const MOUSE: usize = PADS + 2;
const DEVICES: usize = PADS + 3;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 32;
const POLL: Duration = Duration::from_millis(8);

/// The pad button bit an action drives; sticks and triggers are analogue
/// (see [`fallback_with`]) and have none.
fn button_bit(action: Action) -> Option<u32> {
    Some(match action {
        Action::Menu => MENU,
        Action::View => VIEW,
        Action::A => A,
        Action::B => B,
        Action::X => X,
        Action::Y => Y,
        Action::DpadUp => UP,
        Action::DpadDown => DOWN,
        Action::DpadLeft => LEFT,
        Action::DpadRight => RIGHT,
        Action::LeftShoulder => LEFT_SHOULDER,
        Action::RightShoulder => RIGHT_SHOULDER,
        Action::LeftStickClick => LEFT_STICK,
        Action::RightStickClick => RIGHT_STICK,
        _ => return None,
    })
}

/// The keyboard layout of the host, as far as it can be told (`None` for one
/// that is not QWERTY, AZERTY or QWERTZ, or off Windows).
///
/// INVARIANT (#274): only asked for the `auto` layout setting, which is also
/// what a CLI run without `BOXON_KEY_BINDINGS` is, so the launcher on `auto`
/// and the CLI resolve the same way on the same host.
fn host_layout() -> Option<Layout> {
    #[cfg(windows)]
    {
        host::layout()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The layout a host reports by `virtual_key_at(position)`, the virtual key its
/// layout puts on a physical position: letters are their ASCII code, so the
/// five positions that differ between QWERTY, AZERTY and QWERTZ name it.
#[cfg(any(windows, test))]
fn layout_from_virtual_keys(virtual_key_at: impl Fn(Scancode) -> u32) -> Option<Layout> {
    Layout::detect(|scancode| {
        u8::try_from(virtual_key_at(scancode))
            .ok()
            .filter(u8::is_ascii_uppercase)
            .map(char::from)
    })
}

/// The stand-in pad's keys: `BOXON_KEY_BINDINGS` over the defaults of the
/// layout it names (`auto` = the host's), read once.
///
/// INVARIANT (#274): the launcher exports exactly `Bindings::to_env_spec`
/// and this reads it with `Bindings::from_env_spec`, so a CLI run and a
/// launcher run with the same bindings and layout press the same keys.
/// Anything the variable got wrong is logged and dropped, never fatal.
fn bindings() -> &'static Bindings {
    static BINDINGS: LazyLock<Bindings> = LazyLock::new(|| {
        let spec = boxon_core::env::var("KEY_BINDINGS").unwrap_or_default();
        let resolved = Bindings::from_env_spec(&spec, host_layout);
        for note in &resolved.notes {
            tracing::warn!(?note, "BOXON_KEY_BINDINGS");
        }
        tracing::info!(
            layout = resolved.bindings.layout().as_str(),
            "stand-in pad keyboard layout"
        );
        resolved.bindings
    });
    &BINDINGS
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// Motor speeds for one pad, each 0 (off) to `u16::MAX` (full), in the
/// order of the title's four rumble levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Motors {
    /// Low frequency, in the left grip.
    low: u16,
    /// High frequency, in the right grip.
    high: u16,
    left_trigger: u16,
    right_trigger: u16,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

/// Native GDK `GameInputMouseState` (`#515`): button mask + cumulative relative
/// position and wheel counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MouseState {
    buttons: u32,
    position_x: i64,
    position_y: i64,
    wheel_x: i64,
    wheel_y: i64,
}

const _: () = assert!(
    size_of::<KeyState>() == 12
        && size_of::<PadState>() == 28
        && size_of::<MouseState>() == 40
);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Raw mouse snapshot since the previous poll (`#515`).
    fn mouse(&mut self) -> super::mouse::MouseSnapshot {
        super::mouse::MouseSnapshot::default()
    }
    /// Motor speeds for the pad in host slot `slot`; see [`dispatch_rumble`].
    fn rumble(&mut self, slot: usize, motors: Motors);
    /// Whether the system Guide / PS / Home button is currently held on any connected pad (#339).
    ///
    /// INVARIANT (#339): Guide state stays out-of-band from [`PadState`] so
    /// `size_of::<PadState>() == 28` and no undocumented button bit ever leaks into
    /// `GameInputGamepadState` delivered to titles.
    fn guide_held(&self) -> bool {
        false
    }
}

impl<S: Source + ?Sized> Source for Box<S> {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        (**self).pad(slot)
    }
    fn keys(&mut self) -> Vec<KeyState> {
        (**self).keys()
    }
    fn mouse(&mut self) -> super::mouse::MouseSnapshot {
        (**self).mouse()
    }
    fn rumble(&mut self, slot: usize, motors: Motors) {
        (**self).rumble(slot, motors);
    }
    fn guide_held(&self) -> bool {
        (**self).guide_held()
    }
}

/// Sends one pad's four levels where they can play. While a pad Boxon
/// writes to plays the slot (`device`: a HID pad, or an Xbox pad through
/// `Windows.Gaming.Input` on native Windows) they become its output state (a
/// DualSense plays the trigger levels as adaptive-trigger resistance, an Xbox
/// pad on its impulse trigger motors, both at the trigger strength; other
/// models use what they have). Otherwise returns the `(low, high)` speeds for
/// XInput, which has no trigger motors: those are dropped, or folded into
/// the high-frequency motor when the trigger strength is off.
#[cfg(any(windows, test))]
fn dispatch_rumble<S: ReportSink>(
    motors: Motors,
    device: Option<&Output<S>>,
    haptics: Haptics,
) -> Option<(u16, u16)> {
    let levels = [
        motors.low,
        motors.high,
        motors.left_trigger,
        motors.right_trigger,
    ]
    .map(|speed| f32::from(speed) / f32::from(u16::MAX));
    // INVARIANT (#222): rumble follows the device that plays the slot.
    if let Some(output) = device {
        output.set(haptics.output_state(levels));
        return None;
    }
    let [low, high, ..] = haptics
        .levels(levels)
        .map(|level| (level * f32::from(u16::MAX)).round() as u16);
    Some((low, high))
}

/// The title's pad for a remapped controller reading: held button actions
/// become button bits (analog actions are already in the axes).
#[cfg(any(windows, test))]
fn pad_state(out: PadOutput) -> PadState {
    PadState {
        buttons: Action::ALL
            .into_iter()
            .filter(|&a| out.holds(a))
            .filter_map(button_bit)
            .fold(0, |all, bit| all | bit),
        left_trigger: out.left_trigger,
        right_trigger: out.right_trigger,
        left_x: out.left_x,
        left_y: out.left_y,
        right_x: out.right_x,
        right_y: out.right_y,
    }
}

#[cfg(windows)]
/// The stand-in pad the keyboard drives, with the configured bindings.
fn fallback(keys: &[KeyState]) -> PadState {
    fallback_with(bindings(), keys)
}

#[cfg(any(windows, test))]
/// The stand-in pad for `keys` under `bindings` (keyboard-only helper).
///
/// INVARIANT (#274): keys match on `KeyState::scan_code` (the physical key),
/// never on `virtual_key` (the label). Host sources fill `scan_code` from the
/// position of the key, which is the same on QWERTY, AZERTY and QWERTZ.
/// `key_bindings::host_position` reads it: the virtual key only restores the
/// `0xE0` prefix Wine drops (the arrows) and covers a missing scan code.
fn fallback_with(bindings: &Bindings, keys: &[KeyState]) -> PadState {
    let mut stick = MouseStickState::default();
    let mut sprint = SprintToggle::default();
    fallback_with_mouse(
        bindings,
        keys,
        &super::mouse::MouseSnapshot::default(),
        &mut stick,
        &mut sprint,
        &MouseStickConfig::default(),
        8.0,
    )
}

/// The stand-in pad for `keys` + `mouse` under `bindings` (`#515`).
fn fallback_with_mouse(
    bindings: &Bindings,
    keys: &[KeyState],
    mouse: &super::mouse::MouseSnapshot,
    stick_state: &mut MouseStickState,
    sprint_toggle: &mut SprintToggle,
    cfg: &MouseStickConfig,
    dt_ms: f32,
) -> PadState {
    let mut positions: Vec<Scancode> = keys
        .iter()
        .filter_map(|k| host_position(k.virtual_key, k.scan_code))
        .collect();
    if mouse.buttons & BTN_MOUSE1 != 0 {
        positions.push(sc::MOUSE1);
    }
    if mouse.buttons & BTN_MOUSE2 != 0 {
        positions.push(sc::MOUSE2);
    }
    if mouse.buttons & BTN_MOUSE3 != 0 {
        positions.push(sc::MOUSE3);
    }
    if mouse.buttons & BTN_MOUSE4 != 0 {
        positions.push(sc::MOUSE4);
    }
    if mouse.buttons & BTN_MOUSE5 != 0 {
        positions.push(sc::MOUSE5);
    }
    if mouse.wheel_y > 0 {
        positions.push(sc::WHEEL_UP);
    } else if mouse.wheel_y < 0 {
        positions.push(sc::WHEEL_DOWN);
    }
    let held = |scancode: Scancode| positions.contains(&scancode);
    let on = |action: Action| f32::from(u8::from(bindings.is_down(action, held)));
    let left_x = on(Action::LeftStickRight) - on(Action::LeftStickLeft);
    let left_y = on(Action::LeftStickUp) - on(Action::LeftStickDown);
    let left_trigger = on(Action::LeftTrigger);
    let right_trigger = on(Action::RightTrigger);

    let mut buttons = Action::ALL
        .into_iter()
        .filter(|&a| a != Action::LeftStickClick && bindings.is_down(a, held))
        .filter_map(button_bit)
        .fold(0, |all, bit| all | bit);
    let sprint_pressed = bindings.is_down(Action::LeftStickClick, held);
    let moving = left_x != 0.0 || left_y != 0.0;
    if sprint_toggle.update(sprint_pressed, moving, cfg.sprint_toggle) {
        buttons |= LEFT_STICK;
    }

    let kb_rx = on(Action::RightStickRight) - on(Action::RightStickLeft);
    let kb_ry = on(Action::RightStickUp) - on(Action::RightStickDown);
    let (mouse_rx, mouse_ry) = if mouse.captured {
        let mut live_cfg = *cfg;
        if mouse.sensitivity > 0.0 {
            live_cfg.sensitivity = mouse.sensitivity;
        }
        stick_state.update(mouse.dx, mouse.dy, dt_ms, left_trigger > 0.25, &live_cfg)
    } else {
        stick_state.reset();
        (0.0, 0.0)
    };
    let right_x = if mouse_rx != 0.0 { mouse_rx } else { kb_rx };
    let right_y = if mouse_ry != 0.0 { mouse_ry } else { kb_ry };

    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        right_x,
        right_y,
    }
}

/// Returns `true` when `pad` carries any non-neutral button, trigger, or stick input.
fn pad_is_active(pad: &PadState) -> bool {
    pad.buttons != 0
        || pad.left_trigger > 0.0
        || pad.right_trigger > 0.0
        || pad.left_x != 0.0
        || pad.left_y != 0.0
        || pad.right_x != 0.0
        || pad.right_y != 0.0
}

/// Merges active KB+M stand-in input into a physical slot-0 pad so desktop
/// players can hot-switch seamlessly without unplugging their controller (`#515`).
fn merge_kbm_into_pad(mut pad: PadState, kbm: PadState) -> PadState {
    pad.buttons |= kbm.buttons;
    pad.left_trigger = pad.left_trigger.max(kbm.left_trigger);
    pad.right_trigger = pad.right_trigger.max(kbm.right_trigger);
    if pad.left_x == 0.0 {
        pad.left_x = kbm.left_x;
    }
    if pad.left_y == 0.0 {
        pad.left_y = kbm.left_y;
    }
    if pad.right_x == 0.0 {
        pad.right_x = kbm.right_x;
    }
    if pad.right_y == 0.0 {
        pad.right_y = kbm.right_y;
    }
    pad
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    match index {
        KEYBOARD => KEYBOARD_KIND,
        MOUSE => MOUSE_KIND,
        _ => GAMEPAD_KIND,
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..5].copy_from_slice(b"boxon");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency, left and right trigger, as the
            // console's pad has.
            rumble_motors: if index < PADS { 0xF } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
    Mouse(MouseState),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
            Value::Mouse(_) => MOUSE_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// Cumulative native `GameInputMouseState` counters (`#515`).
    mouse_pos_x: i64,
    mouse_pos_y: i64,
    mouse_wheel_x: i64,
    mouse_wheel_y: i64,
    /// Virtual right-stick mouse filter & sprint toggle state (`#515`).
    mouse_stick: MouseStickState,
    sprint_toggle: SprintToggle,
    mouse_cfg: MouseStickConfig,
    last_poll_us: u64,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>) -> &'static Hub {
        let mouse_cfg = MouseStickConfig::from_env();
        boxon_core::live_config::init_mouse_stick(mouse_cfg);
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                mouse_pos_x: 0,
                mouse_pos_y: 0,
                mouse_wheel_x: 0,
                mouse_wheel_y: 0,
                mouse_stick: MouseStickState::default(),
                sprint_toggle: SprintToggle::default(),
                mouse_cfg,
                last_poll_us: now(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source);
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (mut pads, mut keys, mut mouse, guide_held) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            let keys = source.keys();
            let mouse = source.mouse();
            let guide = source.guide_held();
            (pads, keys, mouse, guide)
        };
        static TRACKER: Mutex<OverlayInputTracker> = Mutex::new(OverlayInputTracker::new());
        static SENT_STORAGE: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !SENT_STORAGE.load(Ordering::Relaxed) {
            let storage = crate::runtime::title().storage;
            if !storage.as_os_str().is_empty()
                && boxon_gpu_vk::overlay_storage(&storage.to_string_lossy())
            {
                SENT_STORAGE.store(true, Ordering::Relaxed);
            }
        }
        static HOTKEYS_HELD: std::sync::atomic::AtomicU16 =
            std::sync::atomic::AtomicU16::new(0);
        let held = keys
            .iter()
            .filter(|k| (0x70..=0x7B).contains(&k.virtual_key))
            .fold(0u16, |m, k| m | (1 << (k.virtual_key - 0x70)));
        let new = held & !HOTKEYS_HELD.swap(held, Ordering::Relaxed);
        for i in 0..12u8 {
            if new & (1 << i) != 0 {
                let vk = 0x70 + i;
                // INVARIANT (#514): Skip duplicate VK_F10 (0x79) dispatch when window_proc
                // already handled the press within the dedup window so F10 never double-toggles.
                if !crate::should_dispatch_poll_hotkey(
                    vk,
                    boxon_core::live_config::f10_handled_by_wndproc_recently(),
                ) {
                    continue;
                }
                boxon_gpu_vk::hotkey(vk);
            }
        }
        let was_open = boxon_core::live_config::is_overlay_open();
        let actions = lock(&TRACKER).step_with_guide(&pads, &keys, guide_held, was_open);
        for act in actions {
            boxon_gpu_vk::overlay_nav(act);
        }
        let is_open = boxon_core::live_config::is_overlay_open();
        let masked = was_open || is_open;
        if masked {
            // INVARIANT (#515): Release desktop cursor capture immediately whenever
            // the overlay is open and zero mouse input so it never leaks to the title.
            super::mouse::release_cursor();
            mouse = super::mouse::MouseSnapshot::default();
        }
        // INVARIANT (#394): Mask all title inputs while the overlay is open, latch any buttons/keys
        // still held on close until released, and suppress View+Menu while held together before the
        // 250 ms combo threshold so neither leaks as a spurious in-game press.
        lock(&TRACKER).mask_for_title(&mut pads, &mut keys, masked);
        if super::mouse::poll_live_overlay_config() {
            self.state().mouse_cfg = boxon_core::live_config::mouse_stick_config();
        }
        let events = self.state().poll(&self.devices, pads, keys, mouse);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

const NAV_TOGGLE: u64 = 1;
const NAV_UP: u64 = 2;
const NAV_DOWN: u64 = 3;
const NAV_LEFT: u64 = 4;
const NAV_RIGHT: u64 = 5;
const NAV_CONFIRM: u64 = 6;
const NAV_BACK: u64 = 7;
const NAV_PREV_TAB: u64 = 8;
const NAV_NEXT_TAB: u64 = 9;
const NAV_CONFIRM_RELEASE: u64 = 10;
/// Bit 16 tags overlay navigation actions originated from keyboard rather than gamepad (#515).
const NAV_ORIGIN_KEYBOARD: u64 = 1 << 16;

const VIEW_MENU_HOLD: Duration = Duration::from_millis(250);

struct OverlayInputTracker {
    view_menu_since: Option<Instant>,
    view_menu_fired: bool,
    prev_guide: bool,
    prev_nav_mask: u16,
    prev_kb_nav_mask: u16,
    repeat_ticks: [u16; 4],
    /// Per-pad buttons held while the overlay was open (or during a View+Menu chord) that must
    /// remain masked from the title until released (#394).
    latched_pad_buttons: [u32; PADS],
    /// 256-bit bitmap of `virtual_key` codes held while the overlay was open that must remain
    /// masked from the title until released (#394).
    latched_keys: [u64; 4],
}

impl OverlayInputTracker {
    const fn new() -> Self {
        Self {
            view_menu_since: None,
            view_menu_fired: false,
            prev_guide: false,
            prev_nav_mask: 0,
            prev_kb_nav_mask: 0,
            repeat_ticks: [0; 4],
            latched_pad_buttons: [0; PADS],
            latched_keys: [0; 4],
        }
    }

    #[cfg(test)]
    fn step(&mut self, pads: &[Option<PadState>; PADS], keys: &[KeyState], open: bool) -> Vec<u64> {
        self.step_with_guide(pads, keys, false, open)
    }

    fn step_with_guide(
        &mut self,
        pads: &[Option<PadState>; PADS],
        keys: &[KeyState],
        guide_held: bool,
        open: bool,
    ) -> Vec<u64> {
        self.step_at_with_guide(pads, keys, guide_held, open, Instant::now())
    }

    #[cfg(test)]
    fn step_at(
        &mut self,
        pads: &[Option<PadState>; PADS],
        keys: &[KeyState],
        open: bool,
        now: Instant,
    ) -> Vec<u64> {
        self.step_at_with_guide(pads, keys, false, open, now)
    }

    fn step_at_with_guide(
        &mut self,
        pads: &[Option<PadState>; PADS],
        keys: &[KeyState],
        guide_held: bool,
        open: bool,
        now: Instant,
    ) -> Vec<u64> {
        let mut actions = Vec::new();
        let view_menu_now = pads
            .iter()
            .flatten()
            .any(|p| p.buttons & (VIEW | MENU) == (VIEW | MENU));
        let mut toggle = false;
        if view_menu_now {
            match self.view_menu_since {
                None => {
                    self.view_menu_since = Some(now);
                    self.view_menu_fired = false;
                }
                Some(since)
                    if !self.view_menu_fired
                        && now.saturating_duration_since(since) >= VIEW_MENU_HOLD =>
                {
                    self.view_menu_fired = true;
                    toggle = true;
                    actions.push(NAV_TOGGLE);
                }
                Some(_) => {}
            }
        } else {
            self.view_menu_since = None;
            self.view_menu_fired = false;
        }
        // Edge-triggered Guide button toggle (#339) alongside the existing View+Menu 250 ms hold.
        let guide_edge = guide_held && !self.prev_guide;
        self.prev_guide = guide_held;
        if guide_edge && !toggle {
            toggle = true;
            actions.push(NAV_TOGGLE);
        }
        let mut mask = 0u16;
        let mut kb_mask = 0u16;
        let has_key = |vk: u8| keys.iter().any(|k| k.virtual_key == vk);
        let has_btn = |bit: u32| pads.iter().flatten().any(|p| p.buttons & bit != 0);

        let mut set_bit = |bit: u16, kb: bool, pad: bool| {
            if kb || pad {
                mask |= bit;
            }
            if kb && !pad {
                kb_mask |= bit;
            }
        };
        set_bit(1 << 0, has_key(0x26), has_btn(UP));
        set_bit(1 << 1, has_key(0x28), has_btn(DOWN));
        set_bit(1 << 2, has_key(0x25), has_btn(LEFT));
        set_bit(1 << 3, has_key(0x27), has_btn(RIGHT));
        set_bit(1 << 4, has_key(0x0D), has_btn(A));
        set_bit(1 << 5, has_key(0x1B), has_btn(B));
        set_bit(1 << 6, false, has_btn(LEFT_SHOULDER));
        set_bit(1 << 7, has_key(0x09), has_btn(RIGHT_SHOULDER));

        if !open || toggle {
            self.prev_nav_mask = if open || toggle { mask } else { 0 };
            self.prev_kb_nav_mask = if open || toggle { kb_mask } else { 0 };
            self.repeat_ticks = [0; 4];
            return actions;
        }

        let newly = mask & !self.prev_nav_mask;
        let released = self.prev_nav_mask & !mask;
        let prev_kb_mask = self.prev_kb_nav_mask;
        self.prev_nav_mask = mask;
        self.prev_kb_nav_mask = kb_mask;
        const NAV_BITS: [(u16, u64); 8] = [
            (1 << 0, NAV_UP),
            (1 << 1, NAV_DOWN),
            (1 << 2, NAV_LEFT),
            (1 << 3, NAV_RIGHT),
            (1 << 4, NAV_CONFIRM),
            (1 << 5, NAV_BACK),
            (1 << 6, NAV_PREV_TAB),
            (1 << 7, NAV_NEXT_TAB),
        ];
        for (idx, (bit, act)) in NAV_BITS.iter().enumerate() {
            let held = mask & bit != 0;
            let tagged = if kb_mask & bit != 0 {
                *act | NAV_ORIGIN_KEYBOARD
            } else {
                *act
            };
            if newly & bit != 0 {
                actions.push(tagged);
                if idx < 4 {
                    self.repeat_ticks[idx] = 1;
                }
            } else if idx < 4 && held {
                self.repeat_ticks[idx] = self.repeat_ticks[idx].saturating_add(1);
                let t = self.repeat_ticks[idx];
                if t >= 40 && (t - 40).is_multiple_of(8) {
                    actions.push(tagged);
                }
            } else if idx < 4 {
                self.repeat_ticks[idx] = 0;
            }
        }
        if (released & (1 << 4)) != 0 {
            let rel = if prev_kb_mask & (1 << 4) != 0 {
                NAV_CONFIRM_RELEASE | NAV_ORIGIN_KEYBOARD
            } else {
                NAV_CONFIRM_RELEASE
            };
            actions.push(rel);
        }
        actions
    }

    /// Masks inputs that belong to the overlay or an in-progress View+Menu chord so they never
    /// leak to the title (#394):
    /// - While `overlay_open` is true, snapshots all held pad buttons and virtual keys into the
    ///   per-input release latch and zeroes the title-visible state.
    /// - While `overlay_open` is false, masks any pad's `VIEW | MENU` chord while both are held
    ///   together (latching both until released) and continues masking every latched button/key
    ///   from the prior close until that specific input is released.
    fn mask_for_title(
        &mut self,
        pads: &mut [Option<PadState>; PADS],
        keys: &mut Vec<KeyState>,
        overlay_open: bool,
    ) {
        if overlay_open {
            for (slot, pad) in pads.iter().enumerate() {
                self.latched_pad_buttons[slot] = pad.map_or(0, |p| p.buttons);
            }
            self.latched_keys = keys_bitmap(keys);
            mask_inputs_for_overlay(pads, keys);
            return;
        }

        for (slot, pad) in pads.iter_mut().enumerate() {
            if let Some(p) = pad.as_mut() {
                // INVARIANT (#394): Suppress View+Menu while both are held together (before the
                // 250 ms combo threshold) and latch both bits so staggered release never leaks.
                if p.buttons & (VIEW | MENU) == (VIEW | MENU) {
                    self.latched_pad_buttons[slot] |= VIEW | MENU;
                }
                self.latched_pad_buttons[slot] &= p.buttons;
                p.buttons &= !self.latched_pad_buttons[slot];
            } else {
                self.latched_pad_buttons[slot] = 0;
            }
        }

        let current_keys = keys_bitmap(keys);
        for (latched, current) in self.latched_keys.iter_mut().zip(current_keys.iter()) {
            *latched &= *current;
        }
        if self.latched_keys != [0; 4] {
            let latched = self.latched_keys;
            keys.retain(|k| !key_bit_is_set(&latched, k.virtual_key));
        }
    }
}

#[inline]
fn keys_bitmap(keys: &[KeyState]) -> [u64; 4] {
    let mut map = [0u64; 4];
    for k in keys {
        let vk = usize::from(k.virtual_key);
        map[vk >> 6] |= 1u64 << (vk & 63);
    }
    map
}

#[inline]
fn key_bit_is_set(map: &[u64; 4], vk: u8) -> bool {
    let vk = usize::from(vk);
    (map[vk >> 6] & (1u64 << (vk & 63))) != 0
}

/// Masks controller and keyboard state from the title while the overlay is open, keeping
/// connected pad slots present with neutral values so no spurious disconnect callbacks fire.
fn mask_inputs_for_overlay(pads: &mut [Option<PadState>; PADS], keys: &mut Vec<KeyState>) {
    for pad in pads.iter_mut().flatten() {
        *pad = PadState::default();
    }
    keys.clear();
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: super::mouse::MouseSnapshot,
    ) -> Vec<Event> {
        let now = now();
        let dt_ms = (now.saturating_sub(self.last_poll_us) as f32 / 1000.0).clamp(4.0, 33.3);
        self.last_poll_us = now;
        let mut events = std::mem::take(&mut self.pending);
        let any_pad = pads.iter().any(Option::is_some);
        let kbm_pad = fallback_with_mouse(
            bindings(),
            &keys,
            &mouse,
            &mut self.mouse_stick,
            &mut self.sprint_toggle,
            &self.mouse_cfg,
            dt_ms,
        );
        let kbm_active = pad_is_active(&kbm_pad);
        for (slot, pad) in pads.into_iter().enumerate() {
            let merged = pad.map(|p| {
                if slot == 0 && kbm_active {
                    merge_kbm_into_pad(p, kbm_pad)
                } else {
                    p
                }
            });
            self.update(devices, slot, merged.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then_some(Value::Pad(kbm_pad));
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        self.mouse_pos_x = self.mouse_pos_x.saturating_add(i64::from(mouse.dx));
        self.mouse_pos_y = self.mouse_pos_y.saturating_add(i64::from(mouse.dy));
        self.mouse_wheel_x = self.mouse_wheel_x.saturating_add(i64::from(mouse.wheel_x));
        self.mouse_wheel_y = self.mouse_wheel_y.saturating_add(i64::from(mouse.wheel_y));
        let mouse_reading = MouseState {
            buttons: mouse.buttons,
            position_x: self.mouse_pos_x,
            position_y: self.mouse_pos_y,
            wheel_x: self.mouse_wheel_x,
            wheel_y: self.mouse_wheel_y,
        };
        self.update(devices, MOUSE, Some(Value::Mouse(mouse_reading)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: Motors) {}
    }
    Box::new(Nothing)
}

fn configured_source() -> Box<dyn Source> {
    if let Some(raw) = boxon_core::env::var_os("BOXON_INPUT_REPLAY")
        && !raw.is_empty()
    {
        let path = replay::resolve_host_path(&raw);
        match replay::ReplayingSource::open_from_env(&path) {
            Ok(src) => return Box::new(src),
            Err(error) => {
                tracing::error!(
                    path = %path.display(),
                    %error,
                    "failed to open BOXON_INPUT_REPLAY; falling back to host input"
                );
            }
        }
    }
    let inner = host();
    if let Some(raw) = boxon_core::env::var_os("BOXON_INPUT_RECORD")
        && !raw.is_empty()
    {
        let path = replay::resolve_host_path(&raw);
        match replay::RecordingSource::open(inner, &path) {
            Ok(src) => return Box::new(src),
            Err((error, fallback)) => {
                tracing::error!(
                    path = %path.display(),
                    %error,
                    "failed to open BOXON_INPUT_RECORD; continuing without recording"
                );
                return fallback;
            }
        }
    }
    inner
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(configured_source()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    static SEEN_READ_KINDS: AtomicU32 = AtomicU32::new(0);
    record_seen_kind(&SEEN_READ_KINDS, "GetCurrentReading", kind);
    let hub = hub(this);
    let state = hub.state();
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    hand(out, found)
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; typical titles walk
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; typical polling titles register none.
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    static SEEN_REG_KINDS: AtomicU32 = AtomicU32::new(0);
    record_seen_kind(&SEEN_REG_KINDS, "RegisterDeviceCallback", kind);
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub.returned.wait(state).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// Slot 0x50: low, high, left trigger, right trigger. All four reach the
// host (see `dispatch_rumble`).
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.index >= PADS {
        return;
    }
    let [low, high, left_trigger, right_trigger] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let motors = Motors {
        low: speed(low),
        high: speed(high),
        left_trigger: speed(left_trigger),
        right_trigger: speed(right_trigger),
    };
    lock(&device.hub().source).rumble(device.index, motors);
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) | Value::Mouse(_) => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn mouse_state(this: *const Reading, out: *mut MouseState) -> bool {
    match &reading(this).value {
        Value::Mouse(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    mouse_state as *const (),       // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MAPVK_VSC_TO_VK, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };

    use boxon_core::controller::{Control, Family, LogicalPad, PadCal};

    use super::super::{hidpad, pad_map, sdl_pads, wgi_triggers};
    use super::*;

    /// The host's keyboard layout from what its layout maps each probe
    /// position to (`MapVirtualKeyW(scancode, MAPVK_VSC_TO_VK)`; Wine builds
    /// the table from the X keymap, so AZERTY / QWERTZ show up there too).
    pub(super) fn layout() -> Option<Layout> {
        layout_from_virtual_keys(|scancode| {
            // SAFETY: plain query; an unmapped position gives 0.
            unsafe { MapVirtualKeyW(u32::from(scancode), MAPVK_VSC_TO_VK) }
        })
    }

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, Control); 14] = [
        (XINPUT_GAMEPAD_START, Control::Start),
        (XINPUT_GAMEPAD_BACK, Control::Back),
        (XINPUT_GAMEPAD_A, Control::A),
        (XINPUT_GAMEPAD_B, Control::B),
        (XINPUT_GAMEPAD_X, Control::X),
        (XINPUT_GAMEPAD_Y, Control::Y),
        (XINPUT_GAMEPAD_DPAD_UP, Control::DpUp),
        (XINPUT_GAMEPAD_DPAD_DOWN, Control::DpDown),
        (XINPUT_GAMEPAD_DPAD_LEFT, Control::DpLeft),
        (XINPUT_GAMEPAD_DPAD_RIGHT, Control::DpRight),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, Control::LeftShoulder),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, Control::RightShoulder),
        (XINPUT_GAMEPAD_LEFT_THUMB, Control::LeftStick),
        (XINPUT_GAMEPAD_RIGHT_THUMB, Control::RightStick),
    ];

    /// An XInput pad as an Xbox-layout logical pad. Raw values: the dead
    /// zone is the user's (`pad_map`), 0 by default, and titles apply their
    /// own.
    pub(in crate::modules) fn convert(pad: &XINPUT_GAMEPAD) -> LogicalPad {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        let mut logical = LogicalPad {
            buttons: 0,
            axes: [
                stick(pad.sThumbLX),
                stick(pad.sThumbLY),
                stick(pad.sThumbRX),
                stick(pad.sThumbRY),
                f32::from(pad.bLeftTrigger) / 255.0,
                f32::from(pad.bRightTrigger) / 255.0,
            ],
        };
        for &(host, control) in &BUTTONS {
            if pad.wButtons & host != 0 {
                logical.press(control);
            }
        }
        logical
    }

    /// Undocumented Guide bit exposed by `XInputGetStateEx` (`xinput1_4.dll` ordinal 100).
    const XINPUT_GAMEPAD_GUIDE: u16 = 0x0400;
    type GetStateEx = unsafe extern "system" fn(u32, *mut XINPUT_STATE) -> u32;

    fn xinput_get_state_ex() -> Option<GetStateEx> {
        static FOUND: std::sync::OnceLock<Option<GetStateEx>> = std::sync::OnceLock::new();
        *FOUND.get_or_init(|| {
            let name: Vec<u16> = "xinput1_4.dll".encode_utf16().chain([0]).collect();
            // SAFETY: NUL-terminated library name; XInput stays loaded for the process.
            let module = unsafe { LoadLibraryW(name.as_ptr()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: lookup by ordinal 100 (`XInputGetStateEx`).
            let found = unsafe { GetProcAddress(module, 100 as *const u8) }?;
            // SAFETY: ordinal 100 of `xinput1_4.dll` has signature `fn(u32, *mut XINPUT_STATE) -> u32`.
            Some(unsafe {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, GetStateEx>(found)
            })
        })
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        /// XInput answered for the slot on its last query.
        xinput: [bool; PADS],
        /// The family of the XInput pad in each slot and its calibration,
        /// asked once per connection (`hidpad::slot_family`).
        family: [Option<(Family, &'static PadCal)>; PADS],
        /// The HID pad (`hidpad` index) playing each slot.
        hid: [Option<usize>; PADS],
        /// The slot's rumble went to `Windows.Gaming.Input` last time.
        wgi: [bool; PADS],
        /// Out-of-band Guide button state per slot for overlay toggle (#339).
        guide: [bool; PADS],
    }

    impl Host {
        /// The HID pad that plays `slot` now, updating who plays it: a pad
        /// that stops playing a slot stops vibrating.
        fn assign(&mut self, slot: usize, now: Option<usize>) {
            let before = std::mem::replace(&mut self.hid[slot], now);
            if before != now
                && let Some(old) = before
            {
                // INVARIANT (#222): the pad that stops playing the slot
                // stops vibrating.
                hidpad::output(old).reset();
            }
        }

        /// The SDL3 library's pad playing `slot` (connection order); the
        /// library is polled once per input poll, at slot 0.
        fn sdl_slot(slot: usize) -> Option<(Family, PadState, bool)> {
            let pads = sdl_pads::pads()?;
            if slot == 0 {
                pads.refresh();
            }
            let (family, pad, cal) = pads.slot(slot)?;
            let guide = pad.is_pressed(Control::Guide);
            Some((family, pad_state(pad_map::mapper(family).apply(pad, cal)), guide))
        }

        fn slot_pad(&mut self, slot: usize) -> Option<(Family, PadState)> {
            // INVARIANT (#296): one owner per physical pad. Under `unixlib`
            // SDL3 reads every pad and XInput / the HID reader (and so Wine's
            // `IG_` twins) are never asked, so no pad plays two slots.
            if sdl_pads::readers(sdl_pads::backend()).sdl {
                let Some((family, pad, guide)) = Self::sdl_slot(slot) else {
                    self.guide[slot] = false;
                    return None;
                };
                self.guide[slot] = guide;
                return Some((family, pad));
            }
            let empty = self.empty_until[slot].is_some_and(|until| Instant::now() < until);
            if !empty {
                let mut state = XINPUT_STATE::default();
                // SAFETY: room for the state; prefers ordinal 100 (`XInputGetStateEx`) so Guide
                // presses reach `self.guide[slot]` without ever leaking into `PadState`.
                let res = unsafe {
                    if let Some(get_ex) = xinput_get_state_ex() {
                        get_ex(slot as u32, &mut state)
                    } else {
                        XInputGetState(slot as u32, &mut state)
                    }
                };
                if res == 0 {
                    self.empty_until[slot] = None;
                    self.xinput[slot] = true;
                    self.guide[slot] = state.Gamepad.wButtons & XINPUT_GAMEPAD_GUIDE != 0;
                    self.assign(slot, None);
                    // An Xbox pad may have impulse triggers (native Windows
                    // only; under Wine this only logs why not).
                    wgi_triggers::start();
                    // INVARIANT (#284): the slot's own ids name its family
                    // (a USB Xbox pad on native Windows has no HID interface);
                    // they also find its calibration (#297).
                    let (family, cal) = *self.family[slot].get_or_insert_with(|| {
                        let record = hidpad::xinput_record(slot as u8);
                        let cal = pad_map::calibration(record.and_then(|r| r.ids), None);
                        (hidpad::slot_family(record), cal)
                    });
                    let out = pad_map::mapper(family).apply(convert(&state.Gamepad), cal);
                    return Some((family, pad_state(out)));
                }
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
            }
            self.xinput[slot] = false;
            self.family[slot] = None;
            // HID pads (a DualSense, a DualShock, a mapped pad) play the
            // slots no XInput pad answers in.
            let now = pad_map::hid_pad_for_slot(slot, &self.xinput, &hidpad::connected());
            self.assign(slot, now);
            let Some(index) = now else {
                self.guide[slot] = false;
                return None;
            };
            let Some(reading) = hidpad::latest(index) else {
                self.guide[slot] = false;
                return None;
            };
            self.guide[slot] = reading.pad.is_pressed(Control::Guide);
            hidpad::output(index).set_player(pad_map::player_for_slot(
                pad_map::settings().player_leds,
                slot,
            ));
            let out = pad_map::mapper(reading.family).apply(reading.pad, reading.cal);
            Some((reading.family, pad_state(out)))
        }
    }

    impl Source for Host {
        fn guide_held(&self) -> bool {
            self.guide.iter().any(|&g| g)
        }
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            let merge_scripted = |slot: usize, mut pad: PadState| -> PadState {
                if slot == 0 {
                    // Scripted keys are positions too (QWERTY ones, so a
                    // script behaves alike on every layout).
                    let held: Vec<KeyState> = scripted().into_iter().map(script_key).collect();
                    pad.buttons |= fallback(&held).buttons;
                }
                pad
            };
            let played = self.slot_pad(slot);
            if slot == 0 {
                let slot0_family = played.map(|(family, _)| family);
                let kbm_mode = slot0_family.is_none();
                pad_map::publish_prompt_with_kbm(slot0_family, kbm_mode, bindings());
            }
            played.map(|(_, pad)| merge_scripted(slot, pad))
        }

        fn keys(&mut self) -> Vec<KeyState> {
            let mut down = scripted();
            if focused() {
                // SAFETY: plain query.
                let alt_down = unsafe { GetAsyncKeyState(0x12) } < 0; // VK_MENU
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08). Suppress host fullscreen
                // hotkeys (F11 and Alt+Enter) so they do not leak to titles.
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| {
                        !(0x10..=0x12).contains(vk)
                            && *vk != 0x7A
                            && !(alt_down && *vk == 0x0D)
                            && !down.contains(vk)
                    })
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            // `scan_code` is the physical key behind each virtual key on the
            // active layout (INVARIANT (#274): the stand-in pad matches it,
            // through `key_bindings::host_position`, which puts back the
            // `0xE0` Wine's `MapVirtualKeyW` drops for the arrows).
            let script = scripted();
            down.into_iter()
                .map(|vk| KeyState {
                    scan_code: script
                        .contains(&vk)
                        .then(|| script_key(vk).scan_code)
                        .filter(|&sc| sc != 0)
                        // SAFETY: plain query.
                        .unwrap_or_else(|| unsafe {
                            MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX)
                        }),
                    virtual_key: vk,
                    // shortcut: no characters (code point 0); titles
                    // typically read scan codes and virtual keys only.
                    ..Default::default()
                })
                .collect()
        }

        fn mouse(&mut self) -> super::super::mouse::MouseSnapshot {
            if !focused() {
                super::super::mouse::release_cursor();
                return super::super::mouse::MouseSnapshot::default();
            }
            super::super::mouse::snapshot()
        }

        fn rumble(&mut self, slot: usize, motors: Motors) {
            if sdl_pads::readers(sdl_pads::backend()).sdl {
                // INVARIANT (#222, #296): rumble follows the device that
                // plays the slot, here the SDL3 pad; never XInput as well.
                // INVARIANT (#296): an Xbox pad without trigger motors on
                // this connection gets the trigger cues in its grips.
                let pads = sdl_pads::pads();
                let out = pads.and_then(|p| p.output(slot));
                let haptics =
                    pads.map_or_else(Haptics::from_env, |p| p.haptics(slot, Haptics::from_env()));
                dispatch_rumble(motors, out, haptics);
                return;
            }
            let set_xinput = |low, high| {
                let speeds = XINPUT_VIBRATION {
                    wLeftMotorSpeed: low,
                    wRightMotorSpeed: high,
                };
                // SAFETY: a valid vibration; an empty slot just fails.
                unsafe { XInputSetState(slot as u32, &speeds) };
            };
            let hid = self.hid.get(slot).copied().flatten().map(hidpad::output);
            if hid.is_none() && wgi_triggers::routed(slot) {
                // INVARIANT (#222, #284): one device path per slot. The Xbox
                // pad's four motors go through Windows.Gaming.Input; XInput's
                // grip motors are stopped once so the two never mix.
                if !std::mem::replace(&mut self.wgi[slot], true) {
                    set_xinput(0, 0);
                }
                dispatch_rumble(
                    motors,
                    Some(wgi_triggers::output(slot)),
                    Haptics::from_env(),
                );
                return;
            }
            self.wgi[slot] = false;
            if let Some((low, high)) = dispatch_rumble(motors, hid, Haptics::from_env()) {
                set_xinput(low, high);
            }
        }
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = pad_state(
            boxon_core::controller::ControllerSettings::default()
                .mapper(Family::XInput)
                .apply(convert(&pad), &PadCal::default()),
        );
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

/// An XInput reading as an Xbox-layout logical pad (`wgi_triggers` compares
/// it with the WGI reading of the same pad).
#[cfg(windows)]
pub(super) use host::convert as xinput_pad;

/// Debugging aid: `BOXON_KEYS=<seconds>:<key>,...` holds each key for
/// 0.2 s that long after input starts, with or without focus. A key is a
/// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
/// `Left`, `Right`, `F9` (the stand-in pad's table maps them to buttons).
fn scripted() -> Vec<u8> {
    static SCRIPT: LazyLock<(Instant, Vec<(Duration, u8)>)> = LazyLock::new(|| {
        let list = boxon_core::env::var_result("BOXON_KEYS").unwrap_or_default();
        let keys = list.split(',').filter_map(|entry| {
            let (at, key) = entry.split_once(':')?;
            let vk = key_named(key.trim())?;
            Some((
                Duration::try_from_secs_f64(at.trim().parse().ok()?).ok()?,
                vk,
            ))
        });
        (Instant::now(), keys.collect())
    });
    let (start, keys) = &*SCRIPT;
    let now = start.elapsed();
    keys.iter()
        .filter(|&&(at, _)| (at..at + Duration::from_millis(200)).contains(&now))
        .map(|&(_, vk)| vk)
        .chain(asked())
        .collect()
}

/// A debug-script key held down, placed by its QWERTY position (`0` for a key
/// without one) so a script presses the same physical key on every layout.
/// On QWERTZ the mnemonic defaults Y and left trigger sit on the swapped
/// positions (`#274`), so a script that needs them there names the other
/// letter (`Y` presses the left trigger, `Z` the Y button) or runs with
/// `layout=qwerty` in `BOXON_KEY_BINDINGS`.
#[cfg(any(windows, test))]
fn script_key(vk: u8) -> KeyState {
    KeyState {
        scan_code: boxon_core::key_bindings::default_scancode_for_vk(vk).map_or(0, u32::from),
        virtual_key: vk,
        ..Default::default()
    }
}

fn key_named(name: &str) -> Option<u8> {
    Some(match name {
        "Enter" => 0x0D,
        "Esc" => 0x1B,
        "Tab" => 0x09,
        "Back" => 0x08,
        "Up" => 0x26,
        "Down" => 0x28,
        "Left" => 0x25,
        "Right" => 0x27,
        "F9" => replay::F9_VK,
        k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
            k.as_bytes()[0].to_ascii_uppercase()
        }
        _ => return None,
    })
}

/// Debugging aid: keys as in `BOXON_KEYS`, one per line of the file
/// `BOXON_KEYS_FILE`, each held for 0.2 s once its line is there.
fn asked() -> Option<u8> {
    struct Asked {
        looked: Instant,
        done: usize,
        held: Option<(Instant, u8)>,
    }
    static ASKED: LazyLock<Mutex<Asked>> = LazyLock::new(|| {
        Mutex::new(Asked {
            looked: Instant::now(),
            done: 0,
            held: None,
        })
    });
    static FILE: LazyLock<Option<std::path::PathBuf>> = LazyLock::new(|| {
        boxon_core::env::var_os("BOXON_KEYS_FILE")
            .filter(|s| !s.is_empty())
            .map(|raw| replay::resolve_host_path(&raw))
    });
    let file = FILE.as_ref()?;
    let mut a = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if let Some((since, vk)) = a.held {
        let age = now - since;
        if age < Duration::from_millis(200) {
            return Some(vk);
        }
        if age < Duration::from_millis(600) {
            return None;
        }
        a.held = None;
    }
    if now - a.looked < Duration::from_millis(100) {
        return None;
    }
    a.looked = now;
    let lines = std::fs::read_to_string(file).ok()?;
    let name = lines.lines().nth(a.done)?.trim().to_owned();
    a.done += 1;
    tracing::info!(key = name, "a key was asked for");
    a.held = key_named(&name).map(|vk| (now, vk));
    a.held.map(|h| h.1)
}

mod replay {
    use std::ffi::OsStr;
    use std::fs::File;
    use std::io::{BufRead, BufReader, BufWriter, Write};
    use std::path::{Path, PathBuf};
    #[cfg(test)]
    use std::sync::Arc;
    #[cfg(test)]
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};

    use super::{KeyState, Motors, PADS, PadState, Source};

    pub(super) const F9_VK: u8 = 0x78;
    const FLUSH_INTERVAL: Duration = Duration::from_secs(1);
    const GATE_CHECK_INTERVAL: Duration = Duration::from_millis(25);

    /// Maps Linux absolute paths (`/home/...`, `/tmp/...`) to Wine's `Z:\...`
    /// drive when running inside Proton/Wine (`cfg(windows)`), leaving Windows
    /// drive paths (`C:\...`, `Z:\...`) and native host test paths unchanged.
    pub(super) fn resolve_host_path(raw: &OsStr) -> PathBuf {
        super::super::pad_map::host_path(raw)
    }

    #[derive(Clone)]
    pub(super) enum Clock {
        Real(Instant),
        FramePaced { step_ms: u64, fallback_start: Instant },
        #[cfg(test)]
        Fake(Arc<AtomicU64>),
    }

    impl Clock {
        pub(super) fn real() -> Self {
            Self::Real(Instant::now())
        }

        pub(super) fn frame_paced(step_ms: u64) -> Self {
            Self::FramePaced {
                step_ms: step_ms.max(1),
                fallback_start: Instant::now(),
            }
        }

        fn elapsed_ms(&self) -> u64 {
            match self {
                Self::Real(start) => start.elapsed().as_millis() as u64,
                Self::FramePaced {
                    step_ms,
                    fallback_start,
                } => {
                    let frames = boxon_core::frame_clock::presented_frames();
                    if frames > 0 {
                        frames.saturating_mul(*step_ms)
                    } else {
                        fallback_start.elapsed().as_millis() as u64
                    }
                }
                #[cfg(test)]
                Self::Fake(ms) => ms.load(std::sync::atomic::Ordering::SeqCst),
            }
        }
    }

    pub(super) struct RecordingSource<S, W: Write = BufWriter<File>> {
        inner: S,
        clock: Clock,
        last_pads: [Option<Option<PadState>>; PADS],
        last_keys: Vec<KeyState>,
        f9_down: bool,
        bookmarks: u32,
        last_flush_ms: u64,
        dirty: bool,
        line_buf: String,
        writer: W,
    }

    impl RecordingSource<Box<dyn Source>, BufWriter<File>> {
        pub(super) fn open(
            inner: Box<dyn Source>,
            path: &Path,
        ) -> Result<Self, (std::io::Error, Box<dyn Source>)> {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
                && let Err(e) = std::fs::create_dir_all(parent)
            {
                return Err((e, inner));
            }
            let file = match File::create(path) {
                Ok(f) => f,
                Err(e) => return Err((e, inner)),
            };
            tracing::info!(path = %path.display(), "input recording started");
            Ok(Self::with_writer(inner, BufWriter::new(file), Clock::real()))
        }
    }

    impl<S, W: Write> RecordingSource<S, W> {
        pub(super) fn with_writer(inner: S, writer: W, clock: Clock) -> Self {
            Self {
                inner,
                clock,
                last_pads: [Some(None); PADS],
                last_keys: Vec::new(),
                f9_down: false,
                bookmarks: 0,
                last_flush_ms: 0,
                dirty: false,
                line_buf: String::with_capacity(192),
                writer,
            }
        }

        #[cfg(test)]
        pub(super) fn into_writer(mut self) -> W {
            let _ = self.writer.flush();
            self.writer
        }

        fn write_line(&mut self, t_ms: u64, force_flush: bool) {
            self.line_buf.push('\n');
            if self.writer.write_all(self.line_buf.as_bytes()).is_ok() {
                self.dirty = true;
            }
            self.line_buf.clear();
            self.maybe_flush(t_ms, force_flush);
        }

        fn maybe_flush(&mut self, t_ms: u64, force: bool) {
            if self.dirty
                && (force || t_ms.saturating_sub(self.last_flush_ms) >= FLUSH_INTERVAL.as_millis() as u64)
            {
                let _ = self.writer.flush();
                self.last_flush_ms = t_ms;
                self.dirty = false;
            }
        }
    }

    impl<S: Source, W: Write + Send> Source for RecordingSource<S, W> {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            let state = self.inner.pad(slot);
            let t_ms = self.clock.elapsed_ms();
            if slot < PADS && self.last_pads[slot] != Some(state) {
                self.last_pads[slot] = Some(state);
                self.line_buf.clear();
                format_pad_line(&mut self.line_buf, t_ms, slot, state);
                self.write_line(t_ms, false);
            } else {
                self.maybe_flush(t_ms, false);
            }
            state
        }

        fn keys(&mut self) -> Vec<KeyState> {
            let mut keys = self.inner.keys();
            let t_ms = self.clock.elapsed_ms();
            let f9_now = keys.iter().any(|k| k.virtual_key == F9_VK);
            keys.retain(|k| k.virtual_key != F9_VK);
            if f9_now && !self.f9_down {
                self.bookmarks += 1;
                let name = format!("b{:02}", self.bookmarks);
                self.line_buf.clear();
                format_bookmark_line(&mut self.line_buf, t_ms, &name, "F9 pressed");
                self.write_line(t_ms, true);
                tracing::info!(t_ms, bookmark = %name, "input bookmark");
            }
            self.f9_down = f9_now;
            if keys != self.last_keys {
                self.last_keys.clone_from(&keys);
                self.line_buf.clear();
                format_keys_line(&mut self.line_buf, t_ms, &keys);
                self.write_line(t_ms, false);
            } else {
                self.maybe_flush(t_ms, false);
            }
            keys
        }

        fn mouse(&mut self) -> super::super::mouse::MouseSnapshot {
            self.inner.mouse()
        }

        fn rumble(&mut self, slot: usize, motors: Motors) {
            self.inner.rumble(slot, motors);
        }

        fn guide_held(&self) -> bool {
            self.inner.guide_held()
        }
    }

    #[derive(Clone, Debug, Default)]
    pub(super) struct ReplayOptions {
        pub(super) start_ms: Option<u64>,
        pub(super) end_ms: Option<u64>,
        pub(super) bookmark: Option<String>,
        pub(super) gate_path: Option<PathBuf>,
        pub(super) auto_gate_draws: Option<u64>,
        pub(super) menu_skip: bool,
        pub(super) loop_playback: bool,
        pub(super) scripted_while_gated: bool,
    }

    #[derive(Clone, Debug, PartialEq)]
    enum ReplayKind {
        Pad(usize, Option<PadState>),
        Keys(Vec<KeyState>),
        Bookmark(String),
    }

    #[derive(Clone, Debug, PartialEq)]
    struct ReplayRecord {
        t_ms: u64,
        kind: ReplayKind,
    }

    pub(super) struct ReplayingSource {
        clock: Clock,
        started_at_ms: Option<u64>,
        last_gate_check: Option<Instant>,
        auto_gate_opened: bool,
        connected_slots: [bool; PADS],
        initial_pads: [Option<PadState>; PADS],
        initial_keys: Vec<KeyState>,
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        events: Vec<ReplayRecord>,
        cursor: usize,
        duration_ms: u64,
        finished_logged: bool,
        opts: ReplayOptions,
    }

    impl ReplayingSource {
        pub(super) fn open_from_env(path: &Path) -> std::io::Result<Self> {
            let env_u64 = |k: &str| {
                boxon_core::env::var(k).and_then(|v| v.trim().parse::<u64>().ok())
            };
            let env_flag = |k: &str| {
                boxon_core::env::var_os(k)
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            };
            let gate_path = boxon_core::env::var_os("BOXON_INPUT_REPLAY_GATE")
                .filter(|s| !s.is_empty())
                .map(|raw| resolve_host_path(&raw))
                .or_else(|| {
                    env_flag("BOXON_INPUT_AFTER_WORLD")
                        .then(|| resolve_host_path(OsStr::new("/tmp/boxon_replay.gate")))
                });
            let auto_gate_draws = env_u64("BOXON_INPUT_AUTO_GATE_DRAWS").filter(|&n| n > 0);
            let frame_paced_ms = match boxon_core::env::var("BOXON_INPUT_FRAME_PACED")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("") | Some("0") | Some("false") | None => None,
                Some("1") | Some("true") => Some(33),
                Some(other) => other.parse::<u64>().ok().filter(|&n| n >= 1),
            };
            let clock = match frame_paced_ms {
                Some(step_ms) => Clock::frame_paced(step_ms),
                None => Clock::real(),
            };
            let opts = ReplayOptions {
                start_ms: env_u64("BOXON_INPUT_START_MS"),
                end_ms: env_u64("BOXON_INPUT_END_MS"),
                bookmark: boxon_core::env::var_result("BOXON_INPUT_BOOKMARK")
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty()),
                gate_path,
                auto_gate_draws,
                menu_skip: env_flag("BOXON_INPUT_MENU_SKIP"),
                loop_playback: env_flag("BOXON_INPUT_LOOP"),
                scripted_while_gated: true,
            };
            let file = File::open(path)?;
            let src = Self::from_reader(BufReader::new(file), clock, opts)?;
            tracing::info!(
                path = %path.display(),
                events = src.events.len(),
                duration_ms = src.duration_ms,
                gated = src.opts.gate_path.is_some() || src.opts.auto_gate_draws.is_some(),
                frame_paced_ms = ?frame_paced_ms,
                auto_gate_draws = ?src.opts.auto_gate_draws,
                "input replay loaded"
            );
            Ok(src)
        }

        pub(super) fn from_reader<R: BufRead>(
            reader: R,
            clock: Clock,
            opts: ReplayOptions,
        ) -> std::io::Result<Self> {
            let mut raw_records = Vec::new();
            for line in reader.lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some(rec) = parse_jsonl_line(trimmed) {
                    raw_records.push(rec);
                }
            }
            let bookmark_ms = opts.bookmark.as_deref().and_then(|target| {
                let found = raw_records.iter().find_map(|r| match &r.kind {
                    ReplayKind::Bookmark(name) if name == target => Some(r.t_ms),
                    _ => None,
                });
                if found.is_none() {
                    tracing::warn!(bookmark = target, "input replay bookmark not found; starting at 0");
                }
                found
            });
            let start_ms = opts.start_ms.or(bookmark_ms).unwrap_or(0);
            let end_ms = opts.end_ms;

            let mut initial_pads: [Option<PadState>; PADS] = [None; PADS];
            let mut initial_keys: Vec<KeyState> = Vec::new();
            let mut events = Vec::new();
            for rec in raw_records {
                if let Some(end) = end_ms
                    && rec.t_ms > end
                {
                    break;
                }
                if rec.t_ms <= start_ms {
                    match rec.kind {
                        ReplayKind::Pad(slot, state) if slot < PADS => initial_pads[slot] = state,
                        ReplayKind::Keys(k) => initial_keys = k,
                        ReplayKind::Pad(_, _) | ReplayKind::Bookmark(_) => {}
                    }
                } else {
                    match rec.kind {
                        ReplayKind::Pad(_, _) | ReplayKind::Keys(_) => events.push(ReplayRecord {
                            t_ms: rec.t_ms - start_ms,
                            kind: rec.kind,
                        }),
                        ReplayKind::Bookmark(_) => {}
                    }
                }
            }
            let mut connected_slots = [false; PADS];
            for (s, init) in initial_pads.iter().enumerate() {
                if init.is_some() {
                    connected_slots[s] = true;
                }
            }
            for e in &events {
                if let ReplayKind::Pad(s, Some(_)) = e.kind
                    && s < PADS
                {
                    connected_slots[s] = true;
                }
            }
            for s in 0..PADS {
                if initial_pads[s].is_none() && connected_slots[s] {
                    initial_pads[s] = Some(PadState::default());
                }
            }
            let gated_pads: [Option<PadState>; PADS] =
                std::array::from_fn(|s| connected_slots[s].then(PadState::default));
            let duration_ms = end_ms
                .map(|e| e.saturating_sub(start_ms))
                .unwrap_or_else(|| events.last().map_or(0, |e| e.t_ms));
            let gated = opts.gate_path.is_some() || opts.auto_gate_draws.is_some();
            let started_at_ms = (!gated).then(|| clock.elapsed_ms());
            Ok(Self {
                clock,
                started_at_ms,
                last_gate_check: None,
                auto_gate_opened: false,
                connected_slots,
                initial_pads,
                initial_keys: initial_keys.clone(),
                pads: if gated { gated_pads } else { initial_pads },
                keys: if gated { Vec::new() } else { initial_keys },
                events,
                cursor: 0,
                duration_ms,
                finished_logged: false,
                opts,
            })
        }

        fn gate_open(&mut self) -> bool {
            if self.auto_gate_opened {
                return true;
            }
            if let Some(threshold) = self.opts.auto_gate_draws
                && boxon_core::frame_clock::max_frame_draws() >= threshold
            {
                self.auto_gate_opened = true;
                return true;
            }
            let Some(gate) = &self.opts.gate_path else {
                return self.opts.auto_gate_draws.is_none();
            };
            if matches!(self.clock, Clock::Real(_)) {
                let now = Instant::now();
                if self
                    .last_gate_check
                    .is_some_and(|last| now.duration_since(last) < GATE_CHECK_INTERVAL)
                {
                    return false;
                }
                self.last_gate_check = Some(now);
            }
            gate.exists()
        }

        fn advance(&mut self) -> bool {
            let now_ms = self.clock.elapsed_ms();
            let start_ms = match self.started_at_ms {
                Some(s) => s,
                None => {
                    if !self.gate_open() {
                        return false;
                    }
                    self.started_at_ms = Some(now_ms);
                    self.pads = self.initial_pads;
                    self.keys.clone_from(&self.initial_keys);
                    self.cursor = 0;
                    tracing::info!("input replay gate opened; starting playback at t=0");
                    now_ms
                }
            };
            let mut rel_ms = now_ms.saturating_sub(start_ms);
            if self.opts.loop_playback && self.duration_ms > 0 && rel_ms > self.duration_ms {
                while self.cursor < self.events.len() {
                    self.apply_index(self.cursor);
                    self.cursor += 1;
                }
                let wraps = rel_ms / self.duration_ms;
                let new_start = start_ms + wraps * self.duration_ms;
                self.started_at_ms = Some(new_start);
                rel_ms = now_ms.saturating_sub(new_start);
                self.pads = self.initial_pads;
                self.keys.clone_from(&self.initial_keys);
                self.cursor = 0;
            }
            while self.cursor < self.events.len() && self.events[self.cursor].t_ms <= rel_ms {
                self.apply_index(self.cursor);
                self.cursor += 1;
            }
            if !self.opts.loop_playback && self.cursor >= self.events.len() && rel_ms > self.duration_ms {
                for slot in &mut self.pads {
                    if slot.is_some() {
                        *slot = Some(PadState::default());
                    }
                }
                self.keys.clear();
                if !self.finished_logged {
                    self.finished_logged = true;
                    tracing::info!(duration_ms = self.duration_ms, "input replay finished");
                }
            }
            true
        }

        fn apply_index(&mut self, idx: usize) {
            match &self.events[idx].kind {
                ReplayKind::Pad(slot, state) if *slot < PADS => self.pads[*slot] = *state,
                ReplayKind::Keys(keys) => self.keys.clone_from(keys),
                ReplayKind::Pad(_, _) | ReplayKind::Bookmark(_) => {}
            }
        }

        fn gated_keys(&self) -> Vec<KeyState> {
            let mut down = if self.opts.scripted_while_gated {
                super::scripted()
            } else {
                Vec::new()
            };
            if self.opts.menu_skip {
                let phase = self.clock.elapsed_ms() % 2000;
                if phase < 200 && !down.contains(&0x0D) {
                    down.push(0x0D);
                }
            }
            down.into_iter()
                .filter(|&vk| vk != F9_VK)
                .map(|vk| KeyState {
                    virtual_key: vk,
                    ..Default::default()
                })
                .collect()
        }
    }

    impl Source for ReplayingSource {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            if !self.advance() {
                return self
                    .connected_slots
                    .get(slot)
                    .copied()
                    .unwrap_or(false)
                    .then(PadState::default);
            }
            self.pads.get(slot).copied().flatten()
        }

        fn keys(&mut self) -> Vec<KeyState> {
            if !self.advance() {
                return self.gated_keys();
            }
            self.keys.clone()
        }

        fn rumble(&mut self, _: usize, _: Motors) {}
    }

    fn push_f32(out: &mut String, v: f32) {
        use std::fmt::Write as _;
        let v = if !v.is_finite() || v == 0.0 { 0.0 } else { v };
        let start = out.len();
        let _ = write!(out, "{v}");
        if !out[start..].contains('.') && !out[start..].contains('e') && !out[start..].contains('E') {
            out.push_str(".0");
        }
    }

    fn push_json_str(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn format_pad_line(out: &mut String, t_ms: u64, slot: usize, pad: Option<PadState>) {
        use std::fmt::Write as _;
        let _ = write!(out, "{{\"t_ms\":{t_ms},\"slot\":{slot},\"pad\":");
        match pad {
            Some(p) => {
                let _ = write!(out, "{{\"b\":{},\"lt\":", p.buttons);
                push_f32(out, p.left_trigger);
                out.push_str(",\"rt\":");
                push_f32(out, p.right_trigger);
                out.push_str(",\"lx\":");
                push_f32(out, p.left_x);
                out.push_str(",\"ly\":");
                push_f32(out, p.left_y);
                out.push_str(",\"rx\":");
                push_f32(out, p.right_x);
                out.push_str(",\"ry\":");
                push_f32(out, p.right_y);
                out.push_str("}}");
            }
            None => out.push_str("null}"),
        }
    }

    fn format_keys_line(out: &mut String, t_ms: u64, keys: &[KeyState]) {
        use std::fmt::Write as _;
        let _ = write!(out, "{{\"t_ms\":{t_ms},\"keys\":[");
        for (i, k) in keys.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"sc\":{},\"cp\":{},\"vk\":{},\"dk\":{}}}",
                k.scan_code, k.code_point, k.virtual_key, k.dead_key
            );
        }
        out.push_str("]}");
    }

    fn format_bookmark_line(out: &mut String, t_ms: u64, bookmark: &str, note: &str) {
        use std::fmt::Write as _;
        let _ = write!(out, "{{\"t_ms\":{t_ms},\"bookmark\":");
        push_json_str(out, bookmark);
        out.push_str(",\"note\":");
        push_json_str(out, note);
        out.push('}');
    }

    struct Json<'a>(&'a [u8], usize);

    impl<'a> Json<'a> {
        fn ws(&mut self) {
            while self.1 < self.0.len() && self.0[self.1].is_ascii_whitespace() {
                self.1 += 1;
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.ws();
            self.0.get(self.1).copied()
        }

        fn eat(&mut self, b: u8) -> bool {
            if self.peek() == Some(b) {
                self.1 += 1;
                true
            } else {
                false
            }
        }

        fn eat_lit(&mut self, lit: &[u8]) -> bool {
            self.ws();
            if self.0[self.1..].starts_with(lit) {
                self.1 += lit.len();
                true
            } else {
                false
            }
        }

        fn str_val(&mut self) -> Option<String> {
            if !self.eat(b'"') {
                return None;
            }
            let mut out = String::new();
            while self.1 < self.0.len() {
                let b = self.0[self.1];
                self.1 += 1;
                match b {
                    b'"' => return Some(out),
                    b'\\' => {
                        let esc = *self.0.get(self.1)?;
                        self.1 += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            _ => out.push(char::from(esc)),
                        }
                    }
                    _ => {
                        let ch_start = self.1 - 1;
                        let s = std::str::from_utf8(&self.0[ch_start..]).ok()?;
                        let ch = s.chars().next()?;
                        self.1 = ch_start + ch.len_utf8();
                        out.push(ch);
                    }
                }
            }
            None
        }

        fn num_token(&mut self) -> Option<&'a str> {
            self.ws();
            let start = self.1;
            while self.1 < self.0.len() {
                let b = self.0[self.1];
                if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.1 += 1;
                } else {
                    break;
                }
            }
            (self.1 > start).then(|| std::str::from_utf8(&self.0[start..self.1]).ok())?
        }

        fn u64_val(&mut self) -> Option<u64> {
            self.num_token()?.parse().ok()
        }

        fn f32_val(&mut self) -> Option<f32> {
            self.num_token()?.parse().ok()
        }

        fn bool_val(&mut self) -> Option<bool> {
            if self.eat_lit(b"true") {
                Some(true)
            } else if self.eat_lit(b"false") {
                Some(false)
            } else {
                None
            }
        }

        fn skip_val(&mut self) -> Option<()> {
            match self.peek()? {
                b'"' => self.str_val().map(drop),
                b'{' => {
                    self.1 += 1;
                    if self.eat(b'}') {
                        return Some(());
                    }
                    loop {
                        self.str_val()?;
                        if !self.eat(b':') {
                            return None;
                        }
                        self.skip_val()?;
                        if self.eat(b',') {
                            continue;
                        }
                        return self.eat(b'}').then_some(());
                    }
                }
                b'[' => {
                    self.1 += 1;
                    if self.eat(b']') {
                        return Some(());
                    }
                    loop {
                        self.skip_val()?;
                        if self.eat(b',') {
                            continue;
                        }
                        return self.eat(b']').then_some(());
                    }
                }
                b't' | b'f' => self.bool_val().map(drop),
                b'n' => self.eat_lit(b"null").then_some(()),
                _ => self.num_token().map(drop),
            }
        }

        fn pad_val(&mut self) -> Option<Option<PadState>> {
            if self.eat_lit(b"null") {
                return Some(None);
            }
            if !self.eat(b'{') {
                return None;
            }
            let mut pad = PadState::default();
            if !self.eat(b'}') {
                loop {
                    let k = self.str_val()?;
                    if !self.eat(b':') {
                        return None;
                    }
                    match k.as_str() {
                        "b" => pad.buttons = self.u64_val()? as u32,
                        "lt" => pad.left_trigger = self.f32_val()?,
                        "rt" => pad.right_trigger = self.f32_val()?,
                        "lx" => pad.left_x = self.f32_val()?,
                        "ly" => pad.left_y = self.f32_val()?,
                        "rx" => pad.right_x = self.f32_val()?,
                        "ry" => pad.right_y = self.f32_val()?,
                        _ => self.skip_val()?,
                    }
                    if self.eat(b',') {
                        continue;
                    }
                    if !self.eat(b'}') {
                        return None;
                    }
                    break;
                }
            }
            Some(Some(pad))
        }

        fn keys_val(&mut self) -> Option<Vec<KeyState>> {
            if !self.eat(b'[') {
                return None;
            }
            let mut out = Vec::new();
            if self.eat(b']') {
                return Some(out);
            }
            loop {
                if !self.eat(b'{') {
                    return None;
                }
                let mut key = KeyState::default();
                if !self.eat(b'}') {
                    loop {
                        let k = self.str_val()?;
                        if !self.eat(b':') {
                            return None;
                        }
                        match k.as_str() {
                            "sc" => key.scan_code = self.u64_val()? as u32,
                            "cp" => key.code_point = self.u64_val()? as u32,
                            "vk" => key.virtual_key = self.u64_val()? as u8,
                            "dk" => key.dead_key = self.bool_val()?,
                            _ => self.skip_val()?,
                        }
                        if self.eat(b',') {
                            continue;
                        }
                        if !self.eat(b'}') {
                            return None;
                        }
                        break;
                    }
                }
                out.push(key);
                if self.eat(b',') {
                    continue;
                }
                if !self.eat(b']') {
                    return None;
                }
                break;
            }
            Some(out)
        }
    }

    fn parse_jsonl_line(line: &str) -> Option<ReplayRecord> {
        let mut j = Json(line.as_bytes(), 0);
        if !j.eat(b'{') {
            return None;
        }
        let mut t_ms: Option<u64> = None;
        let mut slot: Option<usize> = None;
        let mut pad: Option<Option<PadState>> = None;
        let mut keys: Option<Vec<KeyState>> = None;
        let mut bookmark: Option<String> = None;
        if !j.eat(b'}') {
            loop {
                let k = j.str_val()?;
                if !j.eat(b':') {
                    return None;
                }
                match k.as_str() {
                    "t_ms" => t_ms = Some(j.u64_val()?),
                    "slot" => slot = Some(j.u64_val()? as usize),
                    "pad" => pad = Some(j.pad_val()?),
                    "keys" => keys = Some(j.keys_val()?),
                    "bookmark" => bookmark = Some(j.str_val()?),
                    _ => j.skip_val()?,
                }
                if j.eat(b',') {
                    continue;
                }
                if !j.eat(b'}') {
                    return None;
                }
                break;
            }
        }
        let t_ms = t_ms?;
        let kind = if let Some(bm) = bookmark {
            ReplayKind::Bookmark(bm)
        } else if let (Some(slot), Some(pad)) = (slot, pad) {
            ReplayKind::Pad(slot, pad)
        } else {
            ReplayKind::Keys(keys?)
        };
        Some(ReplayRecord { t_ms, kind })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::dualsense_output::tests::Fake as FakePad;
    use super::super::dualsense_output::{LightbarMode, Protocol, Transport, TriggerStrength};
    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use boxon_core::key_bindings::{Layout, legacy_vk_scancode, sc};
    use boxon_loader::Provenance;
    use boxon_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        rumble: Vec<(usize, Motors)>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn rumble(&mut self, slot: usize, motors: Motors) {
            self.0.lock().unwrap().rumble.push((slot, motors));
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))));
        hub.poll();
        (hub, host)
    }

    /// A key as a QWERTY host reports it: virtual key and the position behind it.
    fn key(virtual_key: u8) -> KeyState {
        script_key(virtual_key)
    }

    /// The key at `scancode` as the host reports it on `layout`: the virtual
    /// key follows the label, the scan code is the position.
    fn os_key(scancode: Scancode, layout: Layout) -> KeyState {
        let vk = (0..=u8::MAX)
            .find(|&vk| legacy_vk_scancode(vk, layout) == Some(scancode))
            .expect("every key the tests press has a virtual key");
        KeyState {
            scan_code: u32::from(scancode),
            virtual_key: vk,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A | B,
                left_y: 1.0,
                right_x: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    /// The stand-in pad as the pre-`#274` code computed it: by virtual key.
    fn legacy_left_stick_up(keys: &[KeyState]) -> f32 {
        let on = |vk: u8| f32::from(u8::from(keys.iter().any(|k| k.virtual_key == vk)));
        on(b'W') - on(b'S')
    }

    /// Pressing the keys at the default WASD / IJKL / arrow / Enter positions
    /// moves the stand-in pad the same way on every layout (`#274`): the
    /// positional defaults are physical keys, whatever the layout selected.
    #[test]
    fn positional_defaults_are_layout_invariant() {
        let positions = [sc::W, sc::D, sc::L, sc::C, sc::ENTER, sc::Q, sc::UP, sc::X];
        let expected = PadState {
            buttons: A | B | X | UP | LEFT_SHOULDER,
            left_x: 1.0,
            left_y: 1.0,
            right_x: 1.0,
            ..PadState::default()
        };
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let keys: Vec<_> = positions.iter().map(|&p| os_key(p, layout)).collect();
            assert_eq!(
                fallback_with(&Bindings::defaults(layout), &keys),
                expected,
                "{layout:?}"
            );
        }
        // Why the old match was wrong: on AZERTY the key at W's position is
        // labelled Z, so the virtual-key table never saw a `W`.
        let azerty = Bindings::defaults(Layout::Azerty);
        let held = [os_key(sc::W, Layout::Azerty)];
        assert_eq!(held[0].virtual_key, b'Z');
        assert_eq!(legacy_left_stick_up(&held), 0.0);
        assert_eq!(fallback_with(&azerty, &held).left_y, 1.0);
        // ... and a key that merely carries the label W elsewhere does nothing.
        let label_only = [os_key(sc::Z, Layout::Azerty)];
        assert_eq!(label_only[0].virtual_key, b'W');
        assert_eq!(legacy_left_stick_up(&label_only), 1.0);
        assert_eq!(fallback_with(&azerty, &label_only).left_y, 0.0);
        let azerty_legacy = Bindings::defaults_with_preset(
            Layout::Azerty,
            boxon_core::key_bindings::BindingPreset::Legacy,
        );
        assert_eq!(
            fallback_with(&azerty_legacy, &label_only).left_trigger,
            1.0,
            "AZERTY Legacy keeps the left trigger on the bottom-row position (labelled W)"
        );
    }

    /// The mnemonic defaults (Y, left trigger) follow the label: on QWERTZ the
    /// key labelled Y is the Y button and the one labelled Z the left trigger.
    #[test]
    fn mnemonic_defaults_follow_the_label_on_qwertz() {
        let by_label = |layout: Layout, label: u8| -> KeyState {
            let vk = label;
            let scan = (0x10..=0x32)
                .find(|&p| legacy_vk_scancode(vk, layout) == Some(p))
                .expect("a letter key");
            os_key(scan, layout)
        };
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let bindings = Bindings::defaults(layout);
            let y = fallback_with(&bindings, &[by_label(layout, b'Y')]);
            assert_eq!(y.buttons, Y, "{layout:?}: the key labelled Y is Y");
            let x = fallback_with(&bindings, &[by_label(layout, b'X')]);
            assert_eq!(x.buttons, X, "{layout:?}");
        }
        let qwertz_legacy = Bindings::defaults_with_preset(
            Layout::Qwertz,
            boxon_core::key_bindings::BindingPreset::Legacy,
        );
        let z = fallback_with(&qwertz_legacy, &[by_label(Layout::Qwertz, b'Z')]);
        assert_eq!((z.buttons, z.left_trigger), (0, 1.0));
        let qwerty_legacy = Bindings::defaults_with_preset(
            Layout::Qwerty,
            boxon_core::key_bindings::BindingPreset::Legacy,
        );
        let z = fallback_with(&qwerty_legacy, &[by_label(Layout::Qwerty, b'Z')]);
        assert_eq!(z.left_trigger, 1.0);
        let qwertz = Bindings::defaults(Layout::Qwertz);
        // The QWERTZ default table does not leave the old Y position bound to Y.
        assert_eq!(
            fallback_with(&qwertz, &[os_key(sc::Y, Layout::Qwertz)]).buttons,
            0,
            "the key labelled Z on QWERTZ is not the Y button"
        );
    }

    /// `auto` asks the host through the virtual key its layout puts on a
    /// position, and falls back to QWERTY.
    #[test]
    fn the_host_layout_comes_from_the_virtual_keys_at_five_positions() {
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let os = |scancode: Scancode| {
                (0..=u8::MAX)
                    .find(|&vk| legacy_vk_scancode(vk, layout) == Some(scancode))
                    .map_or(0, u32::from)
            };
            assert_eq!(layout_from_virtual_keys(os), Some(layout));
            // `bindings()` for `auto` and for the same layout spelled out agree.
            let auto = Bindings::from_env_spec("", || layout_from_virtual_keys(os));
            let named = Bindings::from_env_spec(&format!("layout={}", layout.as_str()), || None);
            assert_eq!(auto.bindings, named.bindings, "{layout:?}");
        }
        // A host that maps nothing (a stub, Dvorak, Colemak) is QWERTY.
        assert_eq!(layout_from_virtual_keys(|_| 0), None);
        assert_eq!(
            layout_from_virtual_keys(|_| 0xBA),
            None,
            "OEM keys are no letters"
        );
        assert_eq!(
            Bindings::from_env_spec("", || layout_from_virtual_keys(|_| 0))
                .bindings
                .layout(),
            Layout::Qwerty
        );
        // Off Windows there is no host to ask.
        #[cfg(not(windows))]
        assert_eq!(host_layout(), None);
    }

    /// A rebind is a position: it holds on every layout.
    #[test]
    fn rebinds_follow_the_position_on_every_layout() {
        for setting in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let mut bindings = Bindings::defaults(setting);
            bindings.bind(Action::A, 0, 0x19, false).unwrap();
            bindings.unbind(Action::A, 1);
            bindings.bind(Action::LeftStickUp, 0, sc::UP, true).unwrap();
            bindings.unbind(Action::Menu, 0);
            let bindings =
                Bindings::from_env_spec(&bindings.to_env_spec(setting), || None).bindings;
            assert_eq!(bindings.layout(), setting);
            for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
                let pad = |positions: &[Scancode]| {
                    let keys: Vec<_> = positions.iter().map(|&p| os_key(p, layout)).collect();
                    fallback_with(&bindings, &keys)
                };
                assert_eq!(pad(&[0x19]).buttons, A, "{layout:?}");
                assert_eq!(pad(&[sc::ENTER]).buttons, 0, "the old A key is free");
                assert_eq!(pad(&[sc::UP]).left_y, 1.0);
                assert_eq!(pad(&[sc::W]).left_y, 0.0, "W lost the left stick");
                assert_eq!(pad(&[sc::ESC]).buttons, 0, "an unbound action stays dead");
            }
        }
    }

    /// INVARIANT (#274): a Wine host reports the arrows without `0xE0`
    /// (`MapVirtualKeyEx` gives `0x48` for both the up arrow and numpad 8);
    /// the default arrow D-pad still fires, as it did by virtual key, and
    /// numpad 8 does not.
    #[test]
    fn arrows_drive_the_dpad_with_wine_scan_codes() {
        let wine = |virtual_key: u8, scan_code: u32| KeyState {
            scan_code,
            virtual_key,
            ..Default::default()
        };
        let pad = |keys: &[KeyState]| fallback_with(&Bindings::default(), keys);
        assert_eq!(pad(&[wine(0x26, 0x48)]).buttons, UP);
        assert_eq!(pad(&[wine(0x28, 0x50)]).buttons, DOWN);
        assert_eq!(pad(&[wine(0x25, 0x4B)]).buttons, LEFT);
        assert_eq!(pad(&[wine(0x27, 0x4D)]).buttons, RIGHT);
        assert_eq!(pad(&[wine(0x68, 0x48)]).buttons, 0, "numpad 8 is unbound");
        // A rebind onto numpad 8 does not fire from the up arrow.
        let mut numpad = Bindings::default();
        numpad.bind(Action::LeftStickUp, 0, 0x48, false).unwrap();
        assert_eq!(fallback_with(&numpad, &[wine(0x68, 0x48)]).left_y, 1.0);
        assert_eq!(fallback_with(&numpad, &[wine(0x26, 0x48)]).left_y, 0.0);
        // No scan code at all: the key still counts, at its QWERTY position.
        assert_eq!(pad(&[wine(b'W', 0)]).left_y, 1.0);
    }

    #[test]
    fn scripted_keys_sit_on_qwerty_positions() {
        assert_eq!(script_key(b'W').scan_code, u32::from(sc::W));
        assert_eq!(script_key(0x26).scan_code, u32::from(sc::UP));
        assert_eq!(script_key(0x70).scan_code, 0, "no position, no key");
        assert_eq!(
            fallback_with(&Bindings::default(), &[script_key(b'W')]).left_y,
            1.0
        );
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(&hub.object, std::ptr::null(), GAMEPAD_KIND, 1, 0, context, Some(slow), &mut token),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(!unregister(&hub.object, token, 5000), "times out while it runs");
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        let full = Motors {
            low: 32767,
            high: 65535,
            left_trigger: 65535,
            right_trigger: 65535,
        };
        assert_eq!(
            host.lock().unwrap().rumble,
            [(2, full), (2, Motors::default())]
        );
    }

    #[test]
    fn trigger_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[1] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[1] as *const Device;
        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        // Out-of-range and NaN levels clamp or fall to off, like the grips.
        rumble(device, &[0.0, 0.0, 0.25, 2.0]);
        rumble(device, &[0.0, 0.0, -1.0, f32::NAN]);
        let expected = [
            (
                1,
                Motors {
                    left_trigger: 16383,
                    right_trigger: 65535,
                    ..Motors::default()
                },
            ),
            (1, Motors::default()),
        ];
        assert_eq!(host.lock().unwrap().rumble, expected);
    }

    /// A host that routes rumble as the real one does, to a fake DualSense.
    struct DualSenseHost {
        out: Arc<Output<FakePad>>,
        on_dualsense: bool,
        xinput: Arc<Mutex<Vec<(usize, u16, u16)>>>,
    }

    impl Source for DualSenseHost {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            Some(PadState::default())
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, slot: usize, motors: Motors) {
            let haptics = Haptics::default();
            let hid = (slot == 0 && self.on_dualsense).then_some(&*self.out);
            if let Some((low, high)) = dispatch_rumble(motors, hid, haptics) {
                self.xinput.lock().unwrap().push((slot, low, high));
            }
        }
    }

    /// Slot 0x50 to HID bytes: trigger levels become adaptive-trigger force
    /// on the pad in slot 0, and other slots keep their XInput motors.
    #[test]
    fn set_rumble_reaches_the_dualsense_report() {
        let out = Arc::new(Output::new());
        let pad = FakePad::default();
        out.attach(
            pad.clone(),
            Protocol::DualSense(Transport::Usb),
            48,
            LightbarMode::Dynamic,
        );
        let xinput = Arc::new(Mutex::new(Vec::new()));
        let hub = Hub::new(Box::new(DualSenseHost {
            out: Arc::clone(&out),
            on_dualsense: true,
            xinput: Arc::clone(&xinput),
        }));
        hub.poll();
        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        for index in [0, 1] {
            let device = &hub.devices[index] as *const Device;
            let rumble = slot::<Rumble, _>(device, 0x50);
            rumble(device, &[1.0, 0.5, 1.0, 0.5]);
        }
        out.flush();
        let report = pad.last();
        assert_eq!(report[3..5], [127, 255], "high, then low");
        assert_eq!((report[22], report[24]), (0x01, 170), "left trigger");
        assert_eq!((report[11], report[13]), (0x01, 84), "right trigger");
        assert_eq!(*xinput.lock().unwrap(), [(1, 65535, 32767)]);
    }

    /// `#284`: a HID pad's reading goes through the user's remap (back
    /// paddle and touchpad to buttons, a face button to a trigger) before the
    /// title sees it.
    #[test]
    fn remapped_controller_readings_reach_the_title_pad() {
        use boxon_core::controller::{Control, ControllerSettings, Family, LogicalPad};
        let mut settings = ControllerSettings::default();
        settings.bind("all", "paddle1", "a").unwrap();
        settings.bind("dualshock4", "touchpad", "view").unwrap();
        settings.bind("dualshock4", "y", "left_trigger").unwrap();
        settings.bind("dualshock4", "guide", "none").unwrap();
        let mut pad = LogicalPad::default();
        for c in [
            Control::Paddle1,
            Control::Touchpad,
            Control::Y,
            Control::Guide,
        ] {
            pad.press(c);
        }
        pad.axes[0] = 0.5;
        let id = boxon_core::controller::PadCal::default();
        let state = pad_state(settings.mapper(Family::DualShock4).apply(pad, &id));
        assert_eq!(state.buttons, A | VIEW);
        assert_eq!((state.left_trigger, state.left_x), (1.0, 0.5));
        // The defaults keep #222's PS-as-Menu and add nothing else.
        let state = pad_state(
            ControllerSettings::default()
                .mapper(Family::DualShock4)
                .apply(pad, &id),
        );
        assert_eq!(state.buttons, MENU | Y);
    }

    /// `#284` review: `#222`'s DualSense reader (`dualsense::state`, kept
    /// verbatim below) and the generic path that replaced it (raw state ->
    /// built-in mapping line -> default remap -> `pad_state`) give the title
    /// the same pad for every button usage, every hat value and the stick
    /// and trigger extremes, corners included.
    #[test]
    fn dualsense_readings_match_222_for_every_button_hat_and_extreme() {
        use boxon_core::controller::family::built_in;
        use boxon_core::controller::sdl::{Bus, Guid, Ids};
        use boxon_core::controller::{ControllerSettings, Family};

        use super::super::hid_reports::dualsense_raw;

        fn state_222(sticks: [u32; 4], triggers: [u32; 2], hat: u32, usages: &[u16]) -> PadState {
            let centered = |v: u32| ((f32::from(v as u8) - 127.5) / 127.5).clamp(-1.0, 1.0);
            let mut buttons = 0u32;
            for usage in usages {
                buttons |= match usage {
                    1 => X,
                    2 => A,
                    3 => B,
                    4 => Y,
                    5 => LEFT_SHOULDER,
                    6 => RIGHT_SHOULDER,
                    9 => VIEW,
                    10 => MENU,
                    11 => LEFT_STICK,
                    12 => RIGHT_STICK,
                    13 => MENU,
                    _ => 0,
                };
            }
            buttons |= match hat {
                0 => UP,
                1 => UP | RIGHT,
                2 => RIGHT,
                3 => DOWN | RIGHT,
                4 => DOWN,
                5 => DOWN | LEFT,
                6 => LEFT,
                7 => UP | LEFT,
                _ => 0,
            };
            PadState {
                buttons,
                left_trigger: f32::from(triggers[0] as u8) / 255.0,
                right_trigger: f32::from(triggers[1] as u8) / 255.0,
                left_x: centered(sticks[0]),
                left_y: -centered(sticks[1]),
                right_x: centered(sticks[2]),
                right_y: -centered(sticks[3]),
            }
        }

        let mapper = ControllerSettings::default().mapper(Family::DualSense);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-5;
        let sticks = [
            [128, 128, 128, 128],
            [0, 0, 255, 255],
            [255, 255, 0, 0],
            [255, 0, 0, 255],
            [64, 200, 10, 250],
        ];
        for product in [0x0ce6, 0x0df2] {
            let line = built_in()
                .lookup(Guid::from_ids(Ids {
                    bus: Bus::Usb,
                    vendor: 0x054c,
                    product,
                    version: 0,
                }))
                .unwrap()
                .clone();
            for usage in 0..=16u16 {
                let usages: Vec<u16> = (usage > 0).then_some(usage).into_iter().collect();
                for hat in 0..=8 {
                    for sticks in sticks {
                        for triggers in [[0, 0], [255, 128], [1, 254]] {
                            let want = state_222(sticks, triggers, hat, &usages);
                            let raw = dualsense_raw(sticks, triggers, hat, &usages);
                            let got = pad_state(mapper.apply(
                                line.apply(&raw),
                                &boxon_core::controller::PadCal::default(),
                            ));
                            let what = format!(
                                "{product:#x} {usages:?} hat {hat} {sticks:?} {triggers:?}"
                            );
                            assert_eq!(got.buttons, want.buttons, "{what}");
                            for (g, w) in [
                                (got.left_x, want.left_x),
                                (got.left_y, want.left_y),
                                (got.right_x, want.right_x),
                                (got.right_y, want.right_y),
                                (got.left_trigger, want.left_trigger),
                                (got.right_trigger, want.right_trigger),
                            ] {
                                assert!(close(g, w), "{what}: {got:?} != {want:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// `#284`: rumble for a slot a DualShock 4 plays becomes its `0x05`
    /// report; XInput is not asked.
    #[test]
    fn rumble_reaches_a_dualshock4_in_any_slot() {
        let out = Output::new();
        let pad = FakePad::default();
        out.attach(
            pad.clone(),
            Protocol::DualShock4(Transport::Usb),
            32,
            LightbarMode::Fixed([1, 2, 3]),
        );
        out.set_player(2);
        let motors = Motors {
            low: 65535,
            high: 32768,
            left_trigger: 65535,
            right_trigger: 0,
        };
        assert_eq!(
            dispatch_rumble(motors, Some(&out), Haptics::default()),
            None
        );
        out.flush();
        let report = pad.last();
        assert_eq!(report[..9], [0x05, 0x07, 0, 0, 128, 255, 1, 2, 3]);
    }

    #[test]
    fn without_a_dualsense_triggers_drop_or_fold_into_xinput() {
        let out = Output::<FakePad>::new();
        let motors = Motors {
            low: 65535,
            high: 0,
            left_trigger: 65535,
            right_trigger: 0,
        };
        let send = |on_dualsense: bool, strength| {
            let haptics = Haptics {
                strength,
                ..Haptics::default()
            };
            dispatch_rumble(motors, on_dualsense.then_some(&out), haptics)
        };
        assert_eq!(send(false, TriggerStrength::Medium), Some((65535, 0)));
        assert_eq!(send(false, TriggerStrength::Off), Some((65535, 32768)));
        // A DualSense that takes no writes has no output attached.
        assert_eq!(send(true, TriggerStrength::Medium), None);
    }

    #[test]
    fn record_and_replay_round_trip_suppresses_deltas_and_strips_f9() {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let rec_clock = Arc::new(AtomicU64::new(0));
        let mut recorder = replay::RecordingSource::with_writer(
            Fake(Arc::clone(&host)),
            Vec::<u8>::new(),
            replay::Clock::Fake(Arc::clone(&rec_clock)),
        );

        let drive_pad = PadState {
            buttons: A | LEFT_STICK,
            left_trigger: 0.0,
            right_trigger: 0.85,
            left_x: 0.12,
            left_y: 0.98,
            right_x: -0.25,
            right_y: 0.0,
        };
        host.lock().unwrap().pads[0] = Some(drive_pad);
        rec_clock.store(100, Ordering::SeqCst);
        assert_eq!(recorder.pad(0), Some(drive_pad));
        assert_eq!(recorder.pad(1), None);
        assert!(recorder.keys().is_empty());

        // Identical poll at 120 ms emits no duplicate lines.
        rec_clock.store(120, Ordering::SeqCst);
        assert_eq!(recorder.pad(0), Some(drive_pad));
        assert!(recorder.keys().is_empty());

        // Press W + F9 at 250 ms: F9 triggers bookmark b01 and is stripped from title keys.
        let w_key = key(b'W');
        let f9_key = key(replay::F9_VK);
        host.lock().unwrap().keys = vec![w_key, f9_key];
        rec_clock.store(250, Ordering::SeqCst);
        assert_eq!(recorder.keys(), vec![w_key]);

        // Holding F9 at 270 ms does not emit a second bookmark.
        rec_clock.store(270, Ordering::SeqCst);
        assert_eq!(recorder.keys(), vec![w_key]);

        // Release keys and update pad at 400 ms.
        let brake_pad = PadState {
            buttons: B,
            left_trigger: 1.0,
            ..Default::default()
        };
        {
            let mut h = host.lock().unwrap();
            h.keys.clear();
            h.pads[0] = Some(brake_pad);
        }
        rec_clock.store(400, Ordering::SeqCst);
        assert_eq!(recorder.pad(0), Some(brake_pad));
        assert!(recorder.keys().is_empty());

        let jsonl = String::from_utf8(recorder.into_writer()).unwrap();
        let lines: Vec<&str> = jsonl.lines().collect();
        // Exactly 5 events: pad@100, bookmark@250, keys(W)@250, pad@400, keys([])@400.
        assert_eq!(lines.len(), 5, "unexpected recording lines:\n{jsonl}");
        assert!(lines[1].contains("\"bookmark\":\"b01\""));
        assert!(!jsonl.contains(&format!("\"vk\":{}", replay::F9_VK)));

        // Full replay from t=0 reproduces the exact timeline and idles cleanly past end.
        let rep_clock = Arc::new(AtomicU64::new(0));
        let mut replayer = replay::ReplayingSource::from_reader(
            std::io::Cursor::new(jsonl.as_bytes()),
            replay::Clock::Fake(Arc::clone(&rep_clock)),
            replay::ReplayOptions::default(),
        )
        .unwrap();

        rep_clock.store(50, Ordering::SeqCst);
        assert_eq!(replayer.pad(0), Some(PadState::default()));
        assert_eq!(replayer.pad(1), None);
        assert!(replayer.keys().is_empty());

        rep_clock.store(100, Ordering::SeqCst);
        assert_eq!(replayer.pad(0), Some(drive_pad));

        rep_clock.store(260, Ordering::SeqCst);
        assert_eq!(replayer.pad(0), Some(drive_pad));
        assert_eq!(replayer.keys(), vec![w_key]);

        rep_clock.store(400, Ordering::SeqCst);
        assert_eq!(replayer.pad(0), Some(brake_pad));
        assert!(replayer.keys().is_empty());

        // Past end (500 ms > 400 ms): slot 0 stays connected with neutral PadState::default().
        rep_clock.store(500, Ordering::SeqCst);
        assert_eq!(replayer.pad(0), Some(PadState::default()));
        assert_eq!(replayer.pad(1), None);
        assert!(replayer.keys().is_empty());

        // Slice from bookmark "b01" (250 ms) to 400 ms carries forward `drive_pad` + `w_key` at t=0.
        let slice_clock = Arc::new(AtomicU64::new(0));
        let mut sliced = replay::ReplayingSource::from_reader(
            std::io::Cursor::new(jsonl.as_bytes()),
            replay::Clock::Fake(Arc::clone(&slice_clock)),
            replay::ReplayOptions {
                bookmark: Some("b01".to_owned()),
                end_ms: Some(400),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sliced.pad(0), Some(drive_pad));
        assert_eq!(sliced.keys(), vec![w_key]);
        slice_clock.store(150, Ordering::SeqCst);
        assert_eq!(sliced.pad(0), Some(brake_pad));
        assert!(sliced.keys().is_empty());
    }

    #[test]
    fn replay_gate_holds_clock_at_zero_and_pulses_menu_skip() {
        let dir = std::env::temp_dir().join(format!(
            "boxon_gameinput_gate_test_{}_{}",
            std::process::id(),
            now()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let gate = dir.join("world.gate");
        let _ = std::fs::remove_file(&gate);

        let jsonl = "{\"t_ms\":0,\"slot\":0,\"pad\":{\"b\":4,\"lt\":0.0,\"rt\":1.0,\"lx\":0.0,\"ly\":1.0,\"rx\":0.0,\"ry\":0.0}}\n\
                     {\"t_ms\":500,\"slot\":0,\"pad\":{\"b\":8,\"lt\":1.0,\"rt\":0.0,\"lx\":0.0,\"ly\":0.0,\"rx\":0.0,\"ry\":0.0}}\n";
        let clock = Arc::new(AtomicU64::new(100));
        let mut replayer = replay::ReplayingSource::from_reader(
            std::io::Cursor::new(jsonl.as_bytes()),
            replay::Clock::Fake(Arc::clone(&clock)),
            replay::ReplayOptions {
                gate_path: Some(gate.clone()),
                menu_skip: true,
                ..Default::default()
            },
        )
        .unwrap();

        // Gate not yet present at 100 ms: slot 0 stays connected with neutral pad so the title
        // never sees a controller hotplug/disconnect when the gate opens; menu_skip pulses Enter.
        assert_eq!(replayer.pad(0), Some(PadState::default()));
        assert_eq!(replayer.pad(1), None);
        assert_eq!(replayer.keys().len(), 1);
        assert_eq!(replayer.keys()[0].virtual_key, 0x0D);

        // At 1500 ms (still gated): outside the 200 ms pulse window, keys are empty.
        clock.store(1500, Ordering::SeqCst);
        assert_eq!(replayer.pad(0), Some(PadState::default()));
        assert!(replayer.keys().is_empty());

        // Touch gate at 5000 ms: t=0 latches at 5000 ms, so 5000 ms plays t_ms=0 and 5500 ms plays t_ms=500!
        std::fs::write(&gate, b"1").unwrap();
        clock.store(5000, Ordering::SeqCst);
        assert_eq!(replayer.pad(0).unwrap().buttons, A);
        clock.store(5500, Ordering::SeqCst);
        assert_eq!(replayer.pad(0).unwrap().buttons, B);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn frame_paced_and_auto_gate_advance_deterministically() {
        boxon_core::frame_clock::reset_for_test();

        let jsonl = "{\"t_ms\":0,\"slot\":0,\"pad\":{\"b\":4,\"lt\":0.0,\"rt\":1.0,\"lx\":0.0,\"ly\":1.0,\"rx\":0.0,\"ry\":0.0}}\n\
                     {\"t_ms\":66,\"slot\":0,\"pad\":{\"b\":8,\"lt\":1.0,\"rt\":0.0,\"lx\":0.0,\"ly\":0.0,\"rx\":0.0,\"ry\":0.0}}\n";
        let mut replayer = replay::ReplayingSource::from_reader(
            std::io::Cursor::new(jsonl.as_bytes()),
            replay::Clock::frame_paced(33),
            replay::ReplayOptions {
                auto_gate_draws: Some(250),
                menu_skip: false,
                ..Default::default()
            },
        )
        .unwrap();

        // Loading-screen frames with fewer than 250 draws keep the gate closed.
        boxon_core::frame_clock::note_present(12);
        boxon_core::frame_clock::note_present(80);
        assert_eq!(replayer.pad(0), Some(PadState::default()));

        // Crossing the threshold opens playback at the current presented frame (frame 3 => t=99 ms),
        // latching rel=0 for t_ms=0. Two more presents advance by 66 ms to trigger t_ms=66.
        boxon_core::frame_clock::note_present(300);
        assert_eq!(replayer.pad(0).unwrap().buttons, A);

        boxon_core::frame_clock::note_present(300);
        assert_eq!(replayer.pad(0).unwrap().buttons, A); // +33 ms < 66 ms

        boxon_core::frame_clock::note_present(300);
        assert_eq!(replayer.pad(0).unwrap().buttons, B); // +66 ms >= 66 ms
    }

    #[test]
    fn overlay_toggle_nav_and_input_masking() {
        let mut tracker = OverlayInputTracker::new();
        let mut pads: [Option<PadState>; PADS] = [
            Some(PadState {
                buttons: VIEW | MENU,
                left_trigger: 0.5,
                left_x: 0.75,
                ..Default::default()
            }),
            None,
            None,
            None,
        ];
        let mut keys = vec![KeyState {
            virtual_key: 0x26,
            ..Default::default()
        }];

        // Edge-triggered View + Menu requires 250 ms hold and toggles overlay once while held.
        let t0 = Instant::now();
        assert!(tracker.step_at(&pads, &keys, false, t0).is_empty());
        assert_eq!(
            tracker.step_at(&pads, &keys, false, t0 + VIEW_MENU_HOLD),
            vec![NAV_TOGGLE]
        );
        assert!(
            tracker
                .step_at(&pads, &keys, true, t0 + Duration::from_millis(400))
                .is_empty()
        );

        // Release View + Menu, press DPad Down + A + Tab.
        pads[0] = Some(PadState {
            buttons: DOWN | A,
            ..Default::default()
        });
        keys = vec![KeyState {
            virtual_key: 0x09,
            ..Default::default()
        }];
        let actions = tracker.step(&pads, &keys, true);
        assert_eq!(
            actions,
            vec![NAV_DOWN, NAV_CONFIRM, NAV_NEXT_TAB | NAV_ORIGIN_KEYBOARD]
        );

        // Input masking zeroes connected pad state and clears keys without disconnecting slot 0.
        let mut state = State {
            slots: Default::default(),
            callbacks: Vec::new(),
            pending: Vec::new(),
            running: Vec::new(),
            mouse_pos_x: 0,
            mouse_pos_y: 0,
            mouse_wheel_x: 0,
            mouse_wheel_y: 0,
            mouse_stick: MouseStickState::default(),
            sprint_toggle: SprintToggle::default(),
            mouse_cfg: MouseStickConfig::default(),
            last_poll_us: now(),
        };
        let devices = std::array::from_fn(Device::new);
        mask_inputs_for_overlay(&mut pads, &mut keys);
        assert_eq!(pads[0], Some(PadState::default()));
        assert!(pads[1].is_none());
        assert!(keys.is_empty());
        let events = state.poll(
            &devices,
            pads,
            keys,
            super::super::mouse::MouseSnapshot::default(),
        );
        assert!(events.is_empty());
        assert!(state.slots[0].connected);
    }

    #[test]
    fn view_menu_short_hold_under_250ms_does_not_open_overlay() {
        let mut tracker = OverlayInputTracker::new();
        let held: [Option<PadState>; PADS] = [
            Some(PadState {
                buttons: VIEW | MENU,
                ..Default::default()
            }),
            None,
            None,
            None,
        ];
        let released: [Option<PadState>; PADS] = [Some(PadState::default()), None, None, None];
        let t0 = Instant::now();

        // Short taps under 250 ms must not trigger toggle.
        assert!(tracker.step_at(&held, &[], false, t0).is_empty());
        assert!(
            tracker
                .step_at(&held, &[], false, t0 + Duration::from_millis(100))
                .is_empty()
        );
        assert!(
            tracker
                .step_at(&held, &[], false, t0 + Duration::from_millis(249))
                .is_empty()
        );

        // Releasing resets the hold timer so a subsequent press still requires a full 250 ms hold.
        assert!(
            tracker
                .step_at(&released, &[], false, t0 + Duration::from_millis(250))
                .is_empty()
        );
        let t1 = t0 + Duration::from_millis(300);
        assert!(tracker.step_at(&held, &[], false, t1).is_empty());
        assert!(
            tracker
                .step_at(&held, &[], false, t1 + Duration::from_millis(200))
                .is_empty()
        );
        assert_eq!(
            tracker.step_at(&held, &[], false, t1 + Duration::from_millis(250)),
            vec![NAV_TOGGLE]
        );
        // Re-evaluating while still held does not double-toggle.
        assert!(
            tracker
                .step_at(&held, &[], true, t1 + Duration::from_millis(600))
                .is_empty()
        );

        // After releasing, another >=250 ms hold toggles closed.
        assert!(
            tracker
                .step_at(&released, &[], true, t1 + Duration::from_millis(650))
                .is_empty()
        );
        let t2 = t1 + Duration::from_millis(700);
        assert!(tracker.step_at(&held, &[], true, t2).is_empty());
        assert_eq!(
            tracker.step_at(&held, &[], true, t2 + Duration::from_millis(250)),
            vec![NAV_TOGGLE]
        );
    }

    #[test]
    fn guide_button_toggles_overlay_once_per_press() {
        let mut tracker = OverlayInputTracker::new();
        let pads: [Option<PadState>; PADS] = [Some(PadState::default()), None, None, None];
        let t0 = Instant::now();

        // Idle: no toggle.
        assert!(tracker.step_at_with_guide(&pads, &[], false, false, t0).is_empty());

        // Rising edge on Guide immediately toggles overlay open once.
        assert_eq!(
            tracker.step_at_with_guide(&pads, &[], true, false, t0 + Duration::from_millis(8)),
            vec![NAV_TOGGLE]
        );

        // Holding Guide does not double-toggle.
        assert!(
            tracker
                .step_at_with_guide(&pads, &[], true, true, t0 + Duration::from_millis(16))
                .is_empty()
        );
        assert!(
            tracker
                .step_at_with_guide(&pads, &[], true, true, t0 + Duration::from_millis(300))
                .is_empty()
        );

        // Releasing Guide emits nothing.
        assert!(
            tracker
                .step_at_with_guide(&pads, &[], false, true, t0 + Duration::from_millis(320))
                .is_empty()
        );

        // Releasing Confirm while the overlay is open emits NAV_CONFIRM_RELEASE for hold-to-confirm (#339).
        let a_pad: [Option<PadState>; PADS] = [
            Some(PadState {
                buttons: A,
                ..PadState::default()
            }),
            None,
            None,
            None,
        ];
        assert_eq!(
            tracker.step_at_with_guide(&a_pad, &[], false, true, t0 + Duration::from_millis(325)),
            vec![NAV_CONFIRM]
        );
        assert_eq!(
            tracker.step_at_with_guide(&pads, &[], false, true, t0 + Duration::from_millis(333)),
            vec![NAV_CONFIRM_RELEASE]
        );

        // Next Guide press toggles overlay closed cleanly.
        assert_eq!(
            tracker.step_at_with_guide(&pads, &[], true, true, t0 + Duration::from_millis(340)),
            vec![NAV_TOGGLE]
        );
        assert!(
            tracker
                .step_at_with_guide(&pads, &[], true, false, t0 + Duration::from_millis(360))
                .is_empty()
        );
    }

    #[test]
    fn held_inputs_at_overlay_close_stay_masked_until_released_394() {
        let mut tracker = OverlayInputTracker::new();
        let mut pads: [Option<PadState>; PADS] = [
            Some(PadState {
                buttons: A | B,
                ..PadState::default()
            }),
            None,
            None,
            None,
        ];
        let mut keys = vec![
            KeyState {
                virtual_key: 0x0D, // Enter
                ..Default::default()
            },
            KeyState {
                virtual_key: 0x1B, // Esc
                ..Default::default()
            },
        ];

        // While open, everything is masked and currently held buttons/keys are latched.
        tracker.mask_for_title(&mut pads, &mut keys, true);
        assert_eq!(pads[0].unwrap().buttons, 0);
        assert!(keys.is_empty());

        // Immediately after close, A, B, Enter, and Esc are still held, while X and Space are newly pressed.
        pads[0] = Some(PadState {
            buttons: A | B | X,
            ..PadState::default()
        });
        keys = vec![
            KeyState {
                virtual_key: 0x0D,
                ..Default::default()
            },
            KeyState {
                virtual_key: 0x1B,
                ..Default::default()
            },
            KeyState {
                virtual_key: 0x20, // Space
                ..Default::default()
            },
        ];
        tracker.mask_for_title(&mut pads, &mut keys, false);
        assert_eq!(pads[0].unwrap().buttons, X);
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].virtual_key, 0x20);

        // Release A and Enter while keeping B and Esc held.
        pads[0] = Some(PadState {
            buttons: B,
            ..PadState::default()
        });
        keys = vec![KeyState {
            virtual_key: 0x1B,
            ..Default::default()
        }];
        tracker.mask_for_title(&mut pads, &mut keys, false);
        assert_eq!(pads[0].unwrap().buttons, 0);
        assert!(keys.is_empty());

        // Fresh press of A and Enter now passes through; B and Esc remain masked until released.
        pads[0] = Some(PadState {
            buttons: A | B,
            ..PadState::default()
        });
        keys = vec![
            KeyState {
                virtual_key: 0x0D,
                ..Default::default()
            },
            KeyState {
                virtual_key: 0x1B,
                ..Default::default()
            },
        ];
        tracker.mask_for_title(&mut pads, &mut keys, false);
        assert_eq!(pads[0].unwrap().buttons, A);
        assert_eq!(keys.len(), 1);
        assert_eq!(keys[0].virtual_key, 0x0D);
    }

    #[test]
    fn view_menu_combo_under_250ms_is_masked_from_title_394() {
        let mut tracker = OverlayInputTracker::new();
        let t0 = Instant::now();

        // Hold View + Menu + X for 100 ms (< 250 ms threshold): overlay stays closed, View & Menu are masked.
        let mut pads: [Option<PadState>; PADS] = [
            Some(PadState {
                buttons: VIEW | MENU | X,
                ..PadState::default()
            }),
            None,
            None,
            None,
        ];
        let mut keys = Vec::new();
        assert!(tracker.step_at(&pads, &keys, false, t0).is_empty());
        tracker.mask_for_title(&mut pads, &mut keys, false);
        assert_eq!(pads[0].unwrap().buttons, X);

        // Still held at 200 ms: still no toggle and still masked.
        pads[0] = Some(PadState {
            buttons: VIEW | MENU,
            ..PadState::default()
        });
        assert!(
            tracker
                .step_at(&pads, &keys, false, t0 + Duration::from_millis(200))
                .is_empty()
        );
        tracker.mask_for_title(&mut pads, &mut keys, false);
        assert_eq!(pads[0].unwrap().buttons, 0);

        // Staggered release: View released first, Menu still held for one poll — Menu stays masked!
        pads[0] = Some(PadState {
            buttons: MENU,
            ..PadState::default()
        });
        assert!(
            tracker
                .step_at(&pads, &keys, false, t0 + Duration::from_millis(210))
                .is_empty()
        );
        tracker.mask_for_title(&mut pads, &mut keys, false);
        assert_eq!(pads[0].unwrap().buttons, 0);

        // Release both, then press standalone Menu — must pass through normally to the game.
        pads[0] = Some(PadState::default());
        tracker.mask_for_title(&mut pads, &mut keys, false);
        pads[0] = Some(PadState {
            buttons: MENU,
            ..PadState::default()
        });
        tracker.mask_for_title(&mut pads, &mut keys, false);
        assert_eq!(pads[0].unwrap().buttons, MENU);
    }

    #[test]
    fn mouse_reading_and_vtable_slot_0x80_515() {
        struct FakeMouse {
            snap: Mutex<super::super::mouse::MouseSnapshot>,
        }
        impl Source for FakeMouse {
            fn pad(&mut self, _: usize) -> Option<PadState> {
                None
            }
            fn keys(&mut self) -> Vec<KeyState> {
                Vec::new()
            }
            fn mouse(&mut self) -> super::super::mouse::MouseSnapshot {
                *lock(&self.snap)
            }
            fn rumble(&mut self, _: usize, _: Motors) {}
        }

        let hub = Hub::new(Box::new(FakeMouse {
            snap: Mutex::new(super::super::mouse::MouseSnapshot {
                dx: 15,
                dy: -10,
                wheel_x: 0,
                wheel_y: 120,
                buttons: BTN_MOUSE1 | BTN_MOUSE2,
                captured: true,
                sensitivity: 1.0,
            }),
        }));
        hub.poll();

        let mut out: *const c_void = std::ptr::null();
        let hr = current_reading(&hub.object, MOUSE_KIND, std::ptr::null(), &mut out);
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        let reading = out.cast::<Reading>();
        assert_eq!(input_kind(reading), MOUSE_KIND);
        let mut st = MouseState::default();
        // Verify vtable slot 0x80 (index 16) points to `mouse_state`.
        assert_eq!(READING.0[16], mouse_state as *const ());
        assert!(mouse_state(reading, &mut st));
        assert_eq!(st.buttons, BTN_MOUSE1 | BTN_MOUSE2);
        assert_eq!(st.position_x, 15);
        assert_eq!(st.position_y, -10);
        assert_eq!(st.wheel_y, 120);
        reading_release(reading);
    }

    #[test]
    fn universal_mouse_buttons_and_virtual_right_stick_515() {
        let bindings = Bindings::defaults(Layout::Qwerty);
        let cfg = MouseStickConfig {
            smoothing_ms: 0.0,
            ..Default::default()
        };
        let mut stick = MouseStickState::default();
        let mut sprint = SprintToggle::default();
        let snap = super::super::mouse::MouseSnapshot {
            dx: 16,
            dy: -8,
            wheel_x: 0,
            wheel_y: 0,
            buttons: BTN_MOUSE1 | BTN_MOUSE2 | BTN_MOUSE4 | BTN_MOUSE5,
            captured: true,
            sensitivity: 1.0,
        };
        let pad = fallback_with_mouse(&bindings, &[], &snap, &mut stick, &mut sprint, &cfg, 8.0);
        assert_eq!(pad.right_trigger, 1.0);
        assert_eq!(pad.left_trigger, 1.0);
        assert_ne!(pad.buttons & LEFT_SHOULDER, 0);
        assert_ne!(pad.buttons & RIGHT_SHOULDER, 0);
        assert!(pad.right_x > 0.0 && pad.right_y > 0.0);

        // Uncaptured mouse resets virtual stick to exact zero.
        let uncaptured = super::super::mouse::MouseSnapshot {
            captured: false,
            ..snap
        };
        let pad2 = fallback_with_mouse(
            &bindings,
            &[],
            &uncaptured,
            &mut stick,
            &mut sprint,
            &cfg,
            8.0,
        );
        assert_eq!((pad2.right_x, pad2.right_y), (0.0, 0.0));
    }

    #[test]
    fn kbm_hot_switches_cleanly_with_physical_pad_515() {
        let physical = PadState {
            buttons: A,
            left_x: 0.75,
            left_y: 0.0,
            right_x: 0.0,
            right_y: 0.0,
            left_trigger: 0.0,
            right_trigger: 0.0,
        };
        let kbm = PadState {
            buttons: B,
            left_x: -1.0,
            left_y: 1.0,
            right_x: 0.5,
            right_y: -0.25,
            left_trigger: 1.0,
            right_trigger: 0.0,
        };
        let merged = merge_kbm_into_pad(physical, kbm);
        // Active physical left_x wins; idle axes and triggers accept KB+M seamlessly.
        assert_eq!(merged.left_x, 0.75);
        assert_eq!(merged.left_y, 1.0);
        assert_eq!(merged.right_x, 0.5);
        assert_eq!(merged.right_y, -0.25);
        assert_eq!(merged.left_trigger, 1.0);
        assert_eq!(merged.buttons, A | B);
    }
}

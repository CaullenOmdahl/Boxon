//! HID pad output: the title's four rumble levels, the lightbar and the
//! player LEDs as HID output reports. Started for the DualSense (`#222`);
//! since `#284` the same engine drives every model Boxon writes to, picked by
//! [`Protocol`] (DualSense here, DualShock 4 / DualShock 3 / Switch layouts in
//! [`super::hid_reports`]), and Xbox impulse triggers on native Windows
//! ([`Protocol::ImpulseTriggers`], written by [`super::wgi_triggers`] through
//! `Windows.Gaming.Input` instead of a HID handle). Since `#296` it also
//! drives pads of Boxon's native SDL3 library under Wine ([`Protocol::Sdl`],
//! [`Protocol::SdlDualSense`], written by [`super::sdl_pads`] as unix calls).
//!
//! This is the half of [`super::hidpad`] with no Windows calls, so its
//! encoding and state rules are tested on every host. It owns the user's
//! haptics settings, the DualSense report layouts and [`Output`]; the HID
//! handles live in `hidpad` and reach this module as a [`ReportSink`].
//!
//! Dataflow: `IGameInputDevice::SetRumbleState` -> `gameinput::dispatch_rumble`
//! -> [`Output::set`] (title thread, never touches the device) -> writer
//! thread -> [`Output::flush`] -> [`ReportSink::write`]. The slot a pad plays
//! reaches its player LEDs through [`Output::set_player`] (input poll thread).
//!
//! Locks: `port` (the device) is taken before `pending` (the wanted state),
//! never the other way round. `set` takes `pending` alone, so a slow HID
//! write cannot stall the title or the input poll.
//!
//! The trigger levels, which an Xbox pad plays as trigger vibration, become
//! adaptive-trigger resistance on a DualSense and impulse-trigger vibration
//! on an Xbox pad, both at the user's [`TriggerStrength`].

use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

/// Configurable adaptive-trigger resistance strength (`BOXON_DS_TRIGGER_STRENGTH`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TriggerStrength {
    Strong,
    #[default]
    Medium,
    Weak,
    /// No resistance; the trigger cues fold into the grip motors.
    Off,
}

impl TriggerStrength {
    pub fn from_env_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "strong" => Self::Strong,
            "weak" | "low" => Self::Weak,
            "off" | "0" | "none" | "false" => Self::Off,
            _ => Self::Medium,
        }
    }

    /// Scales a raw `0..=255` trigger force byte according to user strength preference.
    #[inline]
    pub fn scale_force(self, raw: u8) -> u8 {
        match self {
            Self::Strong => raw,
            Self::Medium => ((u16::from(raw) * 2) / 3) as u8,
            Self::Weak => raw / 3,
            Self::Off => 0,
        }
    }
}

/// Lightbar override mode (`BOXON_DS_LIGHTBAR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightbarMode {
    /// The state's own color; the title has no lightbar call, so [`BLUE`].
    #[default]
    Dynamic,
    Off,
    Fixed([u8; 3]),
}

/// The lightbar color while nothing overrides it.
const BLUE: [u8; 3] = [0, 64, 255];

impl LightbarMode {
    pub fn from_env_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" => Self::Off,
            "blue" => Self::Fixed(BLUE),
            "red" => Self::Fixed([255, 0, 0]),
            "green" => Self::Fixed([0, 220, 48]),
            "white" => Self::Fixed([220, 220, 220]),
            "purple" => Self::Fixed([160, 32, 240]),
            _ => Self::Dynamic,
        }
    }

    /// Resolves the RGB color to send given a dynamic title/battery RGB color.
    #[inline]
    pub fn resolve(self, dynamic_rgb: [u8; 3]) -> [u8; 3] {
        match self {
            Self::Dynamic => dynamic_rgb,
            Self::Off => [0, 0, 0],
            Self::Fixed(rgb) => rgb,
        }
    }
}

/// Clamps `BOXON_HAPTICS_GAIN_DB` to `[-30.0, +6.0]` dB and converts to linear amplitude gain.
///
/// INVARIANT (#540): Values `<= -30.0` dB (the Quick Menu / Settings vibration mute floor) return
/// exact `0.0` amplitude instead of `10^(-30/20) ~= 0.0316`, so muting vibration truly silences
/// all rumble motors.
#[inline]
pub fn haptics_linear_gain(gain_db: f32) -> f32 {
    if !gain_db.is_finite() {
        return 1.0;
    }
    if gain_db <= -30.0 {
        return 0.0;
    }
    let clamped = gain_db.clamp(-30.0, 6.0);
    10.0_f32.powf(clamped / 20.0)
}

/// The user's haptics settings. The lightbar applies to every pad with one
/// (DualSense, DualShock 4, `#284`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Haptics {
    pub strength: TriggerStrength,
    pub lightbar: LightbarMode,
    /// Linear gain on all four levels.
    pub gain: f32,
}

impl Default for Haptics {
    fn default() -> Self {
        Self {
            strength: TriggerStrength::default(),
            lightbar: LightbarMode::default(),
            gain: 1.0,
        }
    }
}

impl Haptics {
    /// Settings from `BOXON_DS_TRIGGER_STRENGTH`, `BOXON_DS_LIGHTBAR` and
    /// `BOXON_HAPTICS_GAIN_DB`, as `var` reports them.
    fn from_vars(var: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            strength: var("BOXON_DS_TRIGGER_STRENGTH")
                .map_or_else(Default::default, |v| TriggerStrength::from_env_str(&v)),
            lightbar: var("BOXON_DS_LIGHTBAR")
                .map_or_else(Default::default, |v| LightbarMode::from_env_str(&v)),
            gain: var("BOXON_HAPTICS_GAIN_DB")
                .and_then(|v| v.trim().parse().ok())
                .map_or(1.0, haptics_linear_gain),
        }
    }

    /// The process's haptics settings: launch-time trigger strength and lightbar cached once,
    /// paired with live `rumble_gain_db` from [`boxon_core::live_config::haptics_gain_db`] so
    /// mid-session Quick Menu vibration toggles take effect immediately (`#540`).
    pub fn from_env() -> Self {
        static BASE: LazyLock<(TriggerStrength, LightbarMode)> = LazyLock::new(|| {
            let parsed = Haptics::from_vars(boxon_core::env::var);
            (parsed.strength, parsed.lightbar)
        });
        let (strength, lightbar) = *BASE;
        Self {
            strength,
            lightbar,
            gain: haptics_linear_gain(boxon_core::live_config::haptics_gain_db()),
        }
    }

    /// `[low, high, left trigger, right trigger]` after gain, each 0 to 1
    /// (NaN reads as 0). With [`TriggerStrength::Off`] the trigger levels
    /// also reach the high-frequency motor at half strength.
    pub fn levels(self, levels: [f32; 4]) -> [f32; 4] {
        let [low, high, left, right] = levels.map(|v| {
            let v = v * self.gain;
            if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
        });
        let high = if self.strength == TriggerStrength::Off {
            high.max(left * 0.5).max(right * 0.5)
        } else {
            high
        };
        [low, high, left, right]
    }

    /// What a DualSense is told for the title's four levels.
    pub fn output_state(self, levels: [f32; 4]) -> OutputState {
        let [low, high, left, right] = self.levels(levels).map(|v| (v * 255.0).round() as u8);
        OutputState {
            low_motor: low,
            high_motor: high,
            left_trigger_force: self.strength.scale_force(left),
            right_trigger_force: self.strength.scale_force(right),
            lightbar: BLUE,
            player: 0,
        }
    }
}

/// Output state sent to an attached pad; each [`Protocol`] uses the fields
/// its model has. The default is everything off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputState {
    pub low_motor: u8,
    pub high_motor: u8,
    pub left_trigger_force: u8,
    pub right_trigger_force: u8,
    pub lightbar: [u8; 3],
    /// Player LEDs: the player number 1 to 4, 0 for off (`#284`).
    pub player: u8,
}

impl OutputState {
    /// Nothing moving, lightbar at its resting color.
    const IDLE: OutputState = OutputState {
        low_motor: 0,
        high_motor: 0,
        left_trigger_force: 0,
        right_trigger_force: 0,
        lightbar: BLUE,
        player: 0,
    };

    /// Only the fields `protocol`'s model has, so a change to another field
    /// writes nothing (a Switch pad gets a subcommand only for its lights).
    fn relevant(self, protocol: Protocol) -> OutputState {
        match protocol {
            Protocol::DualSense(_) | Protocol::Sdl | Protocol::SdlDualSense => self,
            Protocol::DualShock4(_) => OutputState {
                left_trigger_force: 0,
                right_trigger_force: 0,
                player: 0,
                ..self
            },
            Protocol::DualShock3 => OutputState {
                low_motor: self.low_motor,
                high_motor: self.high_motor,
                player: self.player,
                ..OutputState::default()
            },
            Protocol::Switch => OutputState {
                player: self.player,
                ..OutputState::default()
            },
            Protocol::ImpulseTriggers => OutputState {
                lightbar: [0; 3],
                player: 0,
                ..self
            },
        }
    }
}

/// Which output reports a pad takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    DualSense(Transport),
    DualShock4(Transport),
    /// USB report `0x01` (sent as a SET_REPORT by `hidpad`).
    DualShock3,
    /// Subcommand `0x30` (player lights) only; rumble is not encoded.
    Switch,
    /// An Xbox pad's four motors through `Windows.Gaming.Input`
    /// (`GamepadVibration`; [`super::wgi_triggers`]): the "report" is
    /// `[left grip, right grip, left trigger, right trigger]`, each 0 to 255,
    /// the triggers at the user's [`TriggerStrength`] (`#284`).
    ImpulseTriggers,
    /// A pad of Boxon's SDL3 library (`#296`): the "report" is [`sdl_levels`]
    /// (grip and trigger motors, the resolved lightbar, the player), which
    /// `sdl_pads` sends as `OP_OUTPUT` (SDL rumble, trigger rumble, LED,
    /// player index; the library leaves out what the pad cannot play).
    Sdl,
    /// A DualSense on Boxon's SDL3 library (`#296`): the 47-byte effect block
    /// of the DualSense output report ([`effect_block`], SDL's
    /// `DS5EffectsState_t`), sent with `SDL_SendGamepadEffect`, so grip
    /// rumble, adaptive-trigger resistance, lightbar and player LEDs are the
    /// bytes `#222` sends over HID.
    SdlDualSense,
}

impl Protocol {
    /// Writes `state`'s report into `buf` and returns its length. `first`
    /// is the connection's first report.
    fn encode(
        self,
        state: OutputState,
        mode: LightbarMode,
        sequence: &mut u8,
        first: bool,
        buf: &mut [u8],
    ) -> usize {
        use super::hid_reports as reports;
        let mut put = |r: &[u8]| {
            buf[..r.len()].copy_from_slice(r);
            r.len()
        };
        match self {
            Protocol::DualSense(Transport::Usb) => put(&build_usb_report(state, mode)),
            Protocol::DualSense(Transport::Bluetooth) => {
                let r = build_bluetooth_report(state, mode, *sequence, first);
                *sequence = (*sequence + 1) & 0x0f;
                put(&r)
            }
            Protocol::DualShock4(Transport::Usb) => put(&reports::ds4_usb_report(state, mode)),
            Protocol::DualShock4(Transport::Bluetooth) => {
                put(&reports::ds4_bluetooth_report(state, mode))
            }
            Protocol::DualShock3 => put(&reports::ds3_report(state)),
            Protocol::Switch => {
                let r = reports::switch_leds_report(*sequence, state.player);
                *sequence = (*sequence + 1) & 0x0f;
                put(&r)
            }
            Protocol::ImpulseTriggers => put(&impulse_levels(state)),
            Protocol::Sdl => put(&sdl_levels(state, mode)),
            Protocol::SdlDualSense => put(&effect_block(state, mode)),
        }
    }
}

/// How the pad is connected; each has its own output report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Usb,
    Bluetooth,
}

impl Transport {
    /// From the HID input report length: 64 bytes over USB, 78 over
    /// Bluetooth. Anything else is unknown and is not written to.
    pub fn from_input_len(len: usize) -> Option<Self> {
        match len {
            64 => Some(Self::Usb),
            78 => Some(Self::Bluetooth),
            _ => None,
        }
    }
}

/// [`Protocol::ImpulseTriggers`]' four motor levels: low frequency (left
/// grip), high frequency (right grip), left trigger, right trigger.
pub fn impulse_levels(state: OutputState) -> [u8; 4] {
    [
        state.low_motor,
        state.high_motor,
        state.left_trigger_force,
        state.right_trigger_force,
    ]
}

/// [`Protocol::Sdl`]'s levels: low (left grip), high (right grip), left
/// trigger, right trigger, the lightbar after `mode`, and the player (1 to
/// 4, 0 off).
pub fn sdl_levels(state: OutputState, mode: LightbarMode) -> [u8; 8] {
    let [r, g, b] = mode.resolve(state.lightbar);
    [
        state.low_motor,
        state.high_motor,
        state.left_trigger_force,
        state.right_trigger_force,
        r,
        g,
        b,
        state.player,
    ]
}

/// Bytes of the part both output reports share.
pub const COMMON: usize = 47;

/// The DualSense effect block (the part both output reports share), for
/// [`Protocol::SdlDualSense`].
pub fn effect_block(state: OutputState, mode: LightbarMode) -> [u8; COMMON] {
    let mut block = [0u8; COMMON];
    fill_common(&mut block, state, mode);
    block
}

/// `valid_flag0`: compatible vibration, haptics select, right and left
/// trigger. The other four bits would apply our zeroed audio volumes.
const VALID_MOTORS: u8 = 0x0f;
/// `valid_flag1`: lightbar color and player LEDs (`#284`).
const VALID_LIGHTBAR: u8 = 0x04;
const VALID_PLAYER_LEDS: u8 = 0x10;
/// The five player LEDs for players 1 to 4, centred as the console lights
/// them.
const PLAYER_LEDS: [u8; 4] = [0x04, 0x0a, 0x15, 0x1b];
/// Trigger effect modes: constant resistance from a position, and released.
const TRIGGER_RESIST: u8 = 0x01;
const TRIGGER_OFF: u8 = 0x05;

/// Fills the shared part of an output report.
fn fill_common(c: &mut [u8], state: OutputState, mode: LightbarMode) {
    c[0] = VALID_MOTORS;
    c[1] = VALID_LIGHTBAR | VALID_PLAYER_LEDS;
    c[2] = state.high_motor; // right grip
    c[3] = state.low_motor; // left grip
    // Right trigger at 10, left at 21: mode, start position, force.
    for (at, force) in [
        (10, state.right_trigger_force),
        (21, state.left_trigger_force),
    ] {
        if force > 0 {
            c[at] = TRIGGER_RESIST;
            c[at + 2] = force;
        } else {
            c[at] = TRIGGER_OFF;
        }
    }
    c[43] = match state.player {
        1..=4 => PLAYER_LEDS[usize::from(state.player - 1)],
        _ => 0,
    };
    c[44..47].copy_from_slice(&mode.resolve(state.lightbar));
}

/// Builds a 48-byte DualSense USB HID output report (Report ID `0x02`) from `state`.
pub fn build_usb_report(state: OutputState, mode: LightbarMode) -> [u8; 48] {
    let mut r = [0u8; 1 + COMMON];
    r[0] = 0x02;
    fill_common(&mut r[1..], state, mode);
    r
}

/// Builds a 78-byte DualSense Bluetooth output report (Report ID `0x31`)
/// with its CRC trailer. `sequence` counts reports (low four bits are
/// used). `take_lightbar` ends the firmware's own lightbar animation, which
/// the first report of a connection must do for colors to show.
pub fn build_bluetooth_report(
    state: OutputState,
    mode: LightbarMode,
    sequence: u8,
    take_lightbar: bool,
) -> [u8; 78] {
    let mut r = [0u8; 78];
    r[0] = 0x31;
    r[1] = sequence << 4;
    r[2] = 0x10; // the tag the pad requires
    let common = &mut r[3..3 + COMMON];
    fill_common(common, state, mode);
    if take_lightbar {
        common[38] = 0x02; // valid_flag2: lightbar setup
        common[41] = 0x02; // setup: fade the animation out
    }
    let crc = output_crc(&r[..74]);
    r[74..].copy_from_slice(&crc.to_le_bytes());
    r
}

/// The Bluetooth trailer: IEEE CRC-32 over the byte `0xA2` and then `report`
/// (DualSense and DualShock 4).
pub(crate) fn output_crc(report: &[u8]) -> u32 {
    !std::iter::once(&0xa2)
        .chain(report)
        .fold(!0u32, |crc, &byte| {
            (0..8).fold(crc ^ u32::from(byte), |c, _| {
                (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg())
            })
        })
}

/// The fields of an input report, in the shape `hid_reports::dualsense_raw` takes.
#[derive(Debug, PartialEq)]
pub struct RawInput {
    /// Left X, left Y, right X, right Y.
    pub sticks: [u32; 4],
    pub triggers: [u32; 2],
    pub hat: u32,
    /// Held buttons as HID usage numbers 1 to 14.
    pub usages: Vec<u16>,
}

/// Reads a Bluetooth `0x31` input report at its fixed offsets. A pad sends
/// these once it has been written to over Bluetooth, and its HID descriptor
/// declares no usages for them.
pub fn bluetooth_input(report: &[u8]) -> Option<RawInput> {
    if report.first() != Some(&0x31) {
        return None;
    }
    // Report ID, a sequence byte, then the same block as over USB.
    let body = report.get(2..12)?;
    let byte = |i: usize| u32::from(body[i]);
    let buttons = u32::from(body[7] >> 4) | u32::from(body[8]) << 4 | u32::from(body[9] & 3) << 12;
    Some(RawInput {
        sticks: [byte(0), byte(1), byte(2), byte(3)],
        triggers: [byte(4), byte(5)],
        hat: u32::from(body[7] & 0x0f),
        usages: (0..14)
            .filter(|bit| buttons & (1 << bit) != 0)
            .map(|bit| bit + 1)
            .collect(),
    })
}

/// A device that takes output reports.
pub trait ReportSink {
    /// Writes one whole report; `false` once the device no longer takes them.
    fn write(&mut self, report: &[u8]) -> bool;
}

/// Room for the longest output report a pad declares (547 over Bluetooth).
const MAX_REPORT: usize = 1024;

/// How long [`Output::shutdown`] waits for a write already under way.
const SHUTDOWN_WAIT: Duration = Duration::from_millis(100);

/// A connected, writable pad.
struct Port<S> {
    sink: S,
    protocol: Protocol,
    /// The user's lightbar setting.
    mode: LightbarMode,
    /// The device's output report length; Windows refuses shorter writes.
    len: usize,
    sequence: u8,
    /// What the pad was last told; `None` until the first write.
    sent: Option<OutputState>,
}

impl<S: ReportSink> Port<S> {
    fn send(&mut self, state: OutputState, mode: LightbarMode) -> bool {
        let mut buf = [0u8; MAX_REPORT];
        let first = self.sent.is_none();
        let len = self
            .protocol
            .encode(state, mode, &mut self.sequence, first, &mut buf);
        let written = self.sink.write(&buf[..len.max(self.len.min(MAX_REPORT))]);
        if written {
            self.sent = Some(state.relevant(self.protocol));
        }
        written
    }

    /// Whether `state` would change what the pad was last told.
    fn needs(&self, state: OutputState) -> bool {
        self.sent != Some(state.relevant(self.protocol))
    }
}

struct Pending {
    target: OutputState,
    /// Counts changes, so the writer can sleep until there is one.
    changes: u64,
    /// Set for good by [`Output::shutdown`].
    closed: bool,
}

/// The wanted output state and the pad it goes to, if one is connected.
pub struct Output<S> {
    pending: Mutex<Pending>,
    changed: Condvar,
    port: Mutex<Option<Port<S>>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn try_lock<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

impl<S: ReportSink> Default for Output<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: ReportSink> Output<S> {
    pub const fn new() -> Self {
        Self {
            pending: Mutex::new(Pending {
                target: OutputState::IDLE,
                changes: 0,
                closed: false,
            }),
            changed: Condvar::new(),
            port: Mutex::new(None),
        }
    }

    /// Wants `state`'s rumble, triggers and lightbar on the pad; the player
    /// LEDs stay what [`Output::set_player`] said. Never blocks on the
    /// device; with no pad connected it is only remembered.
    pub fn set(&self, state: OutputState) {
        self.update(|target| OutputState {
            player: target.player,
            ..state
        });
    }

    /// Lights the player LEDs for player `player` (1 to 4; 0 is off).
    ///
    /// INVARIANT (#284): rumble ([`Output::set`]) and the slot's lights are
    /// separate fields of one target, so neither ever undoes the other.
    pub fn set_player(&self, player: u8) {
        self.update(|target| OutputState { player, ..target });
    }

    fn update(&self, change: impl FnOnce(OutputState) -> OutputState) {
        let mut pending = lock(&self.pending);
        let state = change(pending.target);
        // INVARIANT (#222): nothing restarts a motor after `shutdown`.
        if pending.closed || pending.target == state {
            return;
        }
        pending.target = state;
        pending.changes += 1;
        self.changed.notify_all();
    }

    /// Stops motors and releases triggers (the lights stay); later
    /// [`Output::set`] calls work.
    pub fn reset(&self) {
        self.set(OutputState::IDLE);
    }

    /// A pad connected. It starts idle, never with rumble asked for before,
    /// and its first flush says so, which releases whatever a killed process
    /// left running. `len` is its output report length.
    pub fn attach(&self, sink: S, protocol: Protocol, len: usize, mode: LightbarMode) {
        let mut port = lock(&self.port);
        let mut pending = lock(&self.pending);
        if pending.closed {
            return;
        }
        *port = Some(Port {
            sink,
            protocol,
            mode,
            len,
            sequence: 0,
            sent: None,
        });
        // INVARIANT (#222): a reconnect does not resume old rumble.
        pending.target = OutputState::IDLE;
        pending.changes += 1;
        self.changed.notify_all();
    }

    /// The pad went away.
    pub fn detach(&self) {
        *lock(&self.port) = None;
    }

    /// Whether a pad is attached: `false` after [`Output::detach`], and after
    /// a refused write dropped the pad ([`Output::flush`]).
    pub fn attached(&self) -> bool {
        lock(&self.port).is_some()
    }

    /// Writes the wanted state if the pad does not have it yet. A refused
    /// write drops the pad.
    pub fn flush(&self) {
        let mut slot = lock(&self.port);
        let Some(port) = slot.as_mut() else { return };
        let state = {
            let pending = lock(&self.pending);
            // INVARIANT (#222): `shutdown`'s report is the last one.
            if pending.closed {
                return;
            }
            pending.target
        };
        // INVARIANT (#222): only changes are written.
        if port.needs(state) && !port.send(state, port.mode) {
            tracing::warn!("controller output write failed; rumble stops until it reconnects");
            *slot = None;
        }
    }

    /// Blocks until something changes after `seen`, and returns the new count.
    pub fn wait(&self, seen: u64) -> u64 {
        let mut pending = lock(&self.pending);
        while pending.changes == seen {
            pending = self
                .changed
                .wait(pending)
                .unwrap_or_else(PoisonError::into_inner);
        }
        pending.changes
    }

    /// For the end of the process: writes an all-zero state on this thread
    /// and refuses everything after it. Returns `false` when already done.
    /// Waits at most [`SHUTDOWN_WAIT`] for a write already under way.
    pub fn shutdown(&self) -> bool {
        {
            let mut pending = lock(&self.pending);
            if pending.closed {
                return false;
            }
            pending.closed = true;
            pending.target = OutputState::default();
        }
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        loop {
            if let Some(mut slot) = try_lock(&self.port) {
                if let Some(port) = slot.as_mut() {
                    port.send(OutputState::default(), LightbarMode::Off);
                }
                return true;
            }
            if Instant::now() >= deadline {
                return true;
            }
            std::thread::yield_now();
        }
    }

    /// For a panic or a crash: an idle report now, without waiting for any
    /// lock (the failing thread may hold one). Not final.
    pub fn quiet_now(&self) {
        let Some(mut slot) = try_lock(&self.port) else {
            return;
        };
        let Some(mut pending) = try_lock(&self.pending) else {
            return;
        };
        if pending.closed {
            return;
        }
        pending.target = OutputState::IDLE;
        if let Some(port) = slot.as_mut() {
            port.send(OutputState::IDLE, port.mode);
        }
    }

    /// For a panic or a crash when the pad's own stop goes another way that
    /// never waits (`sdl_pads`: the library's `op::QUIET`): wants idle and
    /// forgets what the pad was sent, so the next flush writes the wanted
    /// state again. Writes nothing and waits for no lock; not final.
    ///
    /// INVARIANT (#296): unlike [`Output::quiet_now`] this never calls the
    /// sink, whose write may wait on a lock the failing thread holds.
    pub fn idle_now(&self) {
        if let Some(mut pending) = try_lock(&self.pending)
            && !pending.closed
        {
            pending.target = OutputState::IDLE;
        }
        if let Some(mut slot) = try_lock(&self.port)
            && let Some(port) = slot.as_mut()
        {
            port.sent = None;
        }
    }

    /// For the end of the process when the pad's own final stop goes another
    /// way (`sdl_pads`: the library's bounded `op::SHUTDOWN`): refuses
    /// everything after it without writing. Waits at most [`SHUTDOWN_WAIT`],
    /// and only for the wanted state's lock, which no write holds.
    ///
    /// INVARIANT (#296): unlike [`Output::shutdown`] this never calls the
    /// sink, whose write may wait on a lock a thread that faulted holds.
    pub fn close_now(&self) {
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        loop {
            if let Some(mut pending) = try_lock(&self.pending) {
                pending.closed = true;
                pending.target = OutputState::default();
                return;
            }
            if Instant::now() >= deadline {
                return;
            }
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;

    /// A pad that keeps every report; `broken` makes it refuse them.
    #[derive(Clone, Default)]
    pub(crate) struct Fake {
        pub(crate) reports: Arc<Mutex<Vec<Vec<u8>>>>,
        broken: Arc<Mutex<bool>>,
    }

    impl Fake {
        pub(crate) fn count(&self) -> usize {
            lock(&self.reports).len()
        }
        pub(crate) fn last(&self) -> Vec<u8> {
            lock(&self.reports).last().cloned().unwrap()
        }
    }

    impl ReportSink for Fake {
        fn write(&mut self, report: &[u8]) -> bool {
            if *lock(&self.broken) {
                return false;
            }
            lock(&self.reports).push(report.to_vec());
            true
        }
    }

    const STATE: OutputState = OutputState {
        low_motor: 10,
        high_motor: 20,
        left_trigger_force: 30,
        right_trigger_force: 40,
        lightbar: [1, 2, 3],
        player: 0,
    };

    const USB: Protocol = Protocol::DualSense(Transport::Usb);

    fn usb() -> (Output<Fake>, Fake) {
        let (out, pad) = (Output::new(), Fake::default());
        out.attach(pad.clone(), USB, 48, LightbarMode::Dynamic);
        (out, pad)
    }

    #[test]
    fn settings_parse_and_default() {
        let none = Haptics::from_vars(|_| None);
        assert_eq!(none, Haptics::default());
        assert_eq!(none.strength, TriggerStrength::Medium);
        let set = Haptics::from_vars(|key| {
            Some(
                match key {
                    "BOXON_DS_TRIGGER_STRENGTH" => "Weak",
                    "BOXON_DS_LIGHTBAR" => "red",
                    _ => "-6.0",
                }
                .to_owned(),
            )
        });
        assert_eq!(set.strength, TriggerStrength::Weak);
        assert_eq!(set.lightbar, LightbarMode::Fixed([255, 0, 0]));
        assert!((set.gain - 0.501).abs() < 0.001);

        assert!((haptics_linear_gain(0.0) - 1.0).abs() < 1e-4);
        assert!((haptics_linear_gain(-100.0) - haptics_linear_gain(-30.0)).abs() < 1e-6);
        assert!((haptics_linear_gain(100.0) - haptics_linear_gain(6.0)).abs() < 1e-6);
        assert!((haptics_linear_gain(f32::NAN) - 1.0).abs() < 1e-6);

        assert_eq!(LightbarMode::from_env_str("off").resolve([9; 3]), [0; 3]);
        assert_eq!(LightbarMode::from_env_str("blue").resolve([9; 3]), BLUE);
        assert_eq!(LightbarMode::from_env_str("auto").resolve([9; 3]), [9; 3]);
    }

    #[test]
    fn each_strength_scales_the_triggers_and_off_folds_them_into_rumble() {
        for (name, force) in [("strong", 255), ("medium", 170), ("weak", 85), ("off", 0)] {
            let haptics = Haptics {
                strength: TriggerStrength::from_env_str(name),
                ..Haptics::default()
            };
            let state = haptics.output_state([1.0, 0.0, 1.0, 1.0]);
            assert_eq!(state.low_motor, 255, "{name}");
            assert_eq!(state.left_trigger_force, force, "{name}");
            assert_eq!(state.right_trigger_force, force, "{name}");
            assert_eq!(state.high_motor, if force == 0 { 128 } else { 0 }, "{name}");
        }
    }

    #[test]
    fn levels_clamp_after_gain() {
        let loud = Haptics {
            gain: 2.0,
            ..Haptics::default()
        };
        assert_eq!(
            loud.levels([0.75, -1.0, f32::NAN, 0.25]),
            [1.0, 0.0, 0.0, 0.5]
        );
        let state = loud.output_state([f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0]);
        assert_eq!((state.low_motor, state.high_motor), (255, 0));
    }

    #[test]
    fn usb_report_layout() {
        let r = build_usb_report(STATE, LightbarMode::Dynamic);
        let mut expected = [0u8; 48];
        expected[..5].copy_from_slice(&[0x02, 0x0f, 0x14, 20, 10]);
        expected[11..14].copy_from_slice(&[0x01, 0, 40]);
        expected[22..25].copy_from_slice(&[0x01, 0, 30]);
        expected[45..].copy_from_slice(&[1, 2, 3]);
        assert_eq!(r, expected);

        // Released triggers say so rather than leaving the mode at zero.
        let r = build_usb_report(OutputState::default(), LightbarMode::Fixed([7, 8, 9]));
        assert_eq!((r[1], r[11], r[13], r[22], r[24]), (0x0f, 0x05, 0, 0x05, 0));
        assert_eq!(r[45..], [7, 8, 9]);
        let r = build_usb_report(STATE, LightbarMode::Off);
        assert_eq!(r[45..], [0, 0, 0]);
        // Player LEDs (#284): the console's centred patterns, off for 0.
        for (player, leds) in [(1, 0x04), (2, 0x0a), (3, 0x15), (4, 0x1b), (0, 0), (7, 0)] {
            let r = build_usb_report(OutputState { player, ..STATE }, LightbarMode::Dynamic);
            assert_eq!(r[44], leds, "player {player}");
        }
    }

    #[test]
    fn bluetooth_report_layout_and_crc() {
        // Expected values computed with zlib: crc32(b"\xa2" + report[..74]).
        assert_eq!(output_crc(&[]), 0xeada_2d49);
        let r = build_bluetooth_report(STATE, LightbarMode::Dynamic, 0x1a, false);
        assert_eq!(r[..3], [0x31, 0xa0, 0x10]);
        let usb = build_usb_report(STATE, LightbarMode::Dynamic);
        assert_eq!(r[3..50], usb[1..], "the shared part matches USB");
        assert!(r[50..74].iter().all(|&b| b == 0));
        assert_eq!(r[74..], 0xfb57_ea3f_u32.to_le_bytes());

        let first = build_bluetooth_report(STATE, LightbarMode::Dynamic, 0, true);
        assert_eq!((first[41], first[44]), (0x02, 0x02));
        assert_eq!(first[74..], 0x410f_4d51_u32.to_le_bytes());
    }

    #[test]
    fn enhanced_bluetooth_input_is_read_at_fixed_offsets() {
        let mut report = [0u8; 78];
        report[0] = 0x31;
        report[2..8].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        report[9] = 0x20 | 0x02; // cross, hat right
        report[10] = 0x21; // L1, options
        report[11] = 0x05; // PS, and mute, which has no usage
        assert_eq!(
            bluetooth_input(&report),
            Some(RawInput {
                sticks: [1, 2, 3, 4],
                triggers: [5, 6],
                hat: 2,
                usages: vec![2, 5, 10, 13],
            })
        );
        assert_eq!(bluetooth_input(&report[..11]), None);
        assert_eq!(bluetooth_input(&[0x01; 64]), None);
        assert_eq!(Transport::from_input_len(64), Some(Transport::Usb));
        assert_eq!(Transport::from_input_len(78), Some(Transport::Bluetooth));
        assert_eq!(Transport::from_input_len(10), None);
    }

    #[test]
    fn only_changes_are_written() {
        let (out, pad) = usb();
        out.flush();
        out.flush();
        assert_eq!(pad.count(), 1, "one idle report on connect");
        out.set(STATE);
        out.flush();
        out.set(STATE);
        out.flush();
        assert_eq!(pad.count(), 2);
        assert_eq!(pad.last(), build_usb_report(STATE, LightbarMode::Dynamic));
        out.reset();
        out.flush();
        assert_eq!(pad.last()[3..5], [0, 0]);
        assert_eq!(pad.count(), 3);
    }

    #[test]
    fn writes_are_padded_to_the_device_report_length() {
        let (out, pad) = (Output::new(), Fake::default());
        out.attach(
            pad.clone(),
            Protocol::DualSense(Transport::Bluetooth),
            547,
            LightbarMode::Dynamic,
        );
        out.flush();
        out.set(STATE);
        out.flush();
        let reports = lock(&pad.reports).clone();
        assert!(reports.iter().all(|r| r.len() == 547));
        // The first report takes the lightbar; the sequence then advances.
        assert_eq!((reports[0][1], reports[0][44]), (0x00, 0x02));
        assert_eq!((reports[1][1], reports[1][44]), (0x10, 0x00));
        assert!(reports[1][78..].iter().all(|&b| b == 0));
    }

    #[test]
    fn no_pad_and_a_failed_write_are_quiet() {
        let none = Output::<Fake>::new();
        none.set(STATE);
        none.flush();
        none.quiet_now();
        assert!(none.shutdown());

        let (out, pad) = usb();
        assert!(out.attached());
        *lock(&pad.broken) = true;
        out.flush();
        assert!(lock(&out.port).is_none(), "a refused write drops the pad");
        // `wgi_triggers` routes a slot back to XInput on this (#284).
        assert!(!out.attached());
        out.set(STATE);
        out.flush();
        assert_eq!(pad.count(), 0);
    }

    #[test]
    fn reconnecting_does_not_resume_old_rumble() {
        let (out, _) = usb();
        out.set(STATE);
        out.detach();
        out.set(OutputState {
            low_motor: 99,
            ..STATE
        }); // while away
        let pad = Fake::default();
        out.attach(pad.clone(), USB, 48, LightbarMode::Fixed([7, 8, 9]));
        out.flush();
        assert_eq!(pad.last()[3..5], [0, 0]);
        assert_eq!(pad.last()[45..], [7, 8, 9], "the user's color");
    }

    #[test]
    fn shutdown_zeroes_once_and_is_final() {
        let (out, pad) = usb();
        out.set(STATE);
        out.flush();
        assert!(out.shutdown());
        assert_eq!(
            pad.last(),
            build_usb_report(OutputState::default(), LightbarMode::Off)
        );
        let count = pad.count();
        assert!(!out.shutdown());
        out.set(STATE);
        out.reset();
        out.flush();
        out.quiet_now();
        let late = Fake::default();
        out.attach(late.clone(), USB, 48, LightbarMode::Dynamic);
        out.flush();
        assert_eq!((pad.count(), late.count()), (count, 0));
    }

    #[test]
    fn quiet_now_releases_without_closing_and_never_waits() {
        let (out, pad) = usb();
        out.set(STATE);
        out.flush();
        out.quiet_now();
        assert_eq!(pad.last()[3..5], [0, 0]);
        out.set(STATE);
        out.flush();
        assert_eq!(pad.last()[3..5], [20, 10]);
        // A thread that panics while holding a lock must not hang on it.
        let held = lock(&out.pending);
        out.quiet_now();
        drop(held);
    }

    /// `#284` review, DualSense parity with `#222`: for the same rumble,
    /// trigger and lightbar state the reports are `#222`'s byte for byte but
    /// for `valid_flag1`'s player-LED bit (`0x10`; USB byte 2, Bluetooth
    /// byte 4) and the player-LED byte it validates (`0`, all off, for
    /// player 0); the Bluetooth CRC follows. The vectors are `#222`'s pinned
    /// ones (`usb_report_layout`, `bluetooth_report_layout_and_crc` at
    /// `3b8a1bd`).
    #[test]
    fn dualsense_reports_match_222_but_for_the_player_led_flag() {
        let mut usb = build_usb_report(STATE, LightbarMode::Dynamic);
        assert_eq!((usb[2], usb[44]), (VALID_LIGHTBAR | VALID_PLAYER_LEDS, 0));
        usb[2] &= !VALID_PLAYER_LEDS;
        let mut want_222 = [0u8; 48];
        want_222[..5].copy_from_slice(&[0x02, 0x0f, 0x04, 20, 10]);
        want_222[11..14].copy_from_slice(&[0x01, 0, 40]);
        want_222[22..25].copy_from_slice(&[0x01, 0, 30]);
        want_222[45..].copy_from_slice(&[1, 2, 3]);
        assert_eq!(usb, want_222);
        for (sequence, first, crc_222) in [(0x1a, false, 0x6d63_7f48_u32), (0, true, 0xd73b_d826)] {
            let mut bt = build_bluetooth_report(STATE, LightbarMode::Dynamic, sequence, first);
            assert_eq!(bt[4] & VALID_PLAYER_LEDS, VALID_PLAYER_LEDS);
            assert_eq!(bt[46], 0, "player 0 lights nothing");
            bt[4] &= !VALID_PLAYER_LEDS;
            assert_eq!(output_crc(&bt[..74]), crc_222, "first report: {first}");
        }
    }

    #[test]
    fn rumble_and_player_lights_never_undo_each_other() {
        let (out, pad) = usb();
        out.set_player(3);
        out.flush();
        assert_eq!(pad.last()[44], 0x15);
        out.set(STATE);
        out.flush();
        assert_eq!(
            (pad.last()[3], pad.last()[44]),
            (20, 0x15),
            "rumble keeps the lights"
        );
        out.set_player(1);
        out.flush();
        assert_eq!(
            (pad.last()[3], pad.last()[44]),
            (20, 0x04),
            "lights keep the rumble"
        );
        out.reset();
        out.flush();
        assert_eq!((pad.last()[3], pad.last()[44]), (0, 0x04));
    }

    /// Xbox impulse triggers (`#284`): the four levels at the user's trigger
    /// strength, `Off` folds the triggers into the right grip and leaves the
    /// trigger motors still, and lights never cause a write.
    #[test]
    fn impulse_triggers_play_the_four_levels_at_the_trigger_strength() {
        let levels = [0.5, 0.25, 1.0, 0.6];
        let medium = Haptics::default().output_state(levels);
        assert_eq!(impulse_levels(medium), [128, 64, 170, 102]);
        let strong = Haptics {
            strength: TriggerStrength::Strong,
            ..Haptics::default()
        };
        assert_eq!(
            impulse_levels(strong.output_state(levels)),
            [128, 64, 255, 153]
        );
        let off = Haptics {
            strength: TriggerStrength::Off,
            ..Haptics::default()
        };
        assert_eq!(impulse_levels(off.output_state(levels)), [128, 128, 0, 0]);
        let quiet = Haptics {
            gain: haptics_linear_gain(-30.0),
            ..Haptics::default()
        };
        assert!(impulse_levels(quiet.output_state(levels))[2] < 10);

        let out = Output::<Fake>::new();
        let pad = Fake::default();
        out.attach(
            pad.clone(),
            Protocol::ImpulseTriggers,
            4,
            LightbarMode::Dynamic,
        );
        out.flush();
        assert_eq!(pad.last(), [0, 0, 0, 0]);
        out.set(medium);
        out.flush();
        assert_eq!(pad.last(), [128, 64, 170, 102]);
        let writes = pad.count();
        out.set_player(2);
        out.set(OutputState {
            lightbar: [1, 2, 3],
            ..medium
        });
        out.flush();
        assert_eq!(pad.count(), writes, "lights are not an Xbox pad's");
        assert!(out.shutdown());
        assert_eq!(pad.last(), [0, 0, 0, 0]);
    }

    #[test]
    fn live_haptics_reload_and_true_mute_540() {
        assert_eq!(haptics_linear_gain(-30.0), 0.0);
        assert_eq!(haptics_linear_gain(-40.0), 0.0);
        assert!(haptics_linear_gain(-24.0) > 0.0);

        let prev = boxon_core::live_config::haptics_gain_db();
        boxon_core::live_config::apply_haptics_gain_db(-30.0);
        let muted = Haptics::from_env();
        assert_eq!(muted.gain, 0.0);
        assert_eq!(muted.levels([1.0, 1.0, 1.0, 1.0]), [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(impulse_levels(muted.output_state([1.0, 1.0, 1.0, 1.0])), [0, 0, 0, 0]);

        boxon_core::live_config::apply_haptics_gain_db(0.0);
        let active = Haptics::from_env();
        assert!((active.gain - 1.0).abs() < 1e-6);
        assert_eq!(active.levels([0.5, 0.25, 0.0, 0.0])[0], 0.5);

        boxon_core::live_config::apply_haptics_gain_db(prev);
    }

    #[test]
    fn each_protocol_writes_its_own_report_and_only_relevant_changes() {
        let cases = [
            (Protocol::DualShock4(Transport::Usb), 32, 0x05),
            (Protocol::DualShock4(Transport::Bluetooth), 78, 0x11),
            (Protocol::DualShock3, 49, 0x01),
            (Protocol::Switch, 49, 0x01),
        ];
        for (protocol, len, id) in cases {
            let (out, pad) = (Output::new(), Fake::default());
            out.attach(pad.clone(), protocol, len, LightbarMode::Dynamic);
            out.flush();
            assert_eq!(pad.count(), 1, "{protocol:?}: one idle report on connect");
            assert_eq!((pad.last().len(), pad.last()[0]), (len, id), "{protocol:?}");
            // Trigger forces mean nothing to these pads: no write.
            out.set(OutputState {
                left_trigger_force: 99,
                ..OutputState::IDLE
            });
            out.flush();
            assert_eq!(pad.count(), 1, "{protocol:?}");
            out.set_player(2);
            out.flush();
            let lit = pad.count();
            out.set(OutputState {
                low_motor: 200,
                ..OutputState::IDLE
            });
            out.flush();
            match protocol {
                Protocol::Switch => assert_eq!(pad.count(), lit, "no rumble subcommand"),
                _ => assert_eq!(pad.count(), lit + 1, "{protocol:?} rumble"),
            }
        }
        // The Switch packet counter advances per report.
        let (out, pad) = (Output::new(), Fake::default());
        out.attach(pad.clone(), Protocol::Switch, 49, LightbarMode::Dynamic);
        out.flush();
        out.set_player(4);
        out.flush();
        let reports = lock(&pad.reports).clone();
        assert_eq!((reports[0][1], reports[1][1]), (0, 1));
        assert_eq!((reports[0][10], reports[1][11]), (0x30, 0x08));
    }
}

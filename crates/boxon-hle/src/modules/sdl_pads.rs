//! Boxon's native SDL3 input library on the PE side (`#296`): which input
//! backend the run uses, the library's unix calls, and its pads as the input
//! poll and the rumble path see them.
//!
//! **Backend.** [`selection`] decides once, with
//! `boxon_core::controller::backend::select`, from `BOXON_INPUT_BACKEND`
//! (`pad_map::settings().input_backend`), whether the process runs under Wine,
//! and whether the library loads and SDL3 starts (`start_library`: load
//! through `boxon-gpu-vk` `unixgate::load_unixlib` exactly like
//! `libvkback_unix.so` (class 1002 by path, else the builtin stub
//! `boxon_input.dll` on `WINEDLLPATH`), `op::HELLO` with a version check,
//! `op::INIT` with the Linux lines of the user's `BOXON_PAD_DB` file). It logs
//! the backend and the reason once.
//!
//! **One owner per pad.** [`readers`] is the table the input poll and the
//! rumble path follow (`gameinput`'s host source): under `unixlib` only SDL3
//! is read, never XInput, the HID reader (with its `IG_` interfaces) or
//! `Windows.Gaming.Input`, so a pad Wine also presents is not read twice and
//! its rumble goes to SDL only (`#222`: rumble follows the device that plays
//! the slot).
//!
//! **Pads.** [`Pads::refresh`] polls the library once per input poll; the
//! pads it reports play the slots in the order they connected (the HID rule,
//! `pad_map::hid_pad_for_slot` with no XInput slot taken). A record becomes a
//! [`LogicalPad`] ([`logical_pad`]: SDL3's Xbox-layout buttons, paddles,
//! `misc1` and touchpad click are [`Control`]s, sticks flipped to Y up) and
//! goes through the user's remap like any other pad.
//!
//! **Output.** Each slot has one [`Output`] (the `#222` engine: the title's
//! thread never blocks on the device) whose sink is [`UnixSink`]: a DualSense
//! takes its effect block ([`Protocol::SdlDualSense`]: grip rumble,
//! adaptive-trigger resistance, lightbar, player LEDs), every other pad
//! [`Protocol::Sdl`] (rumble, impulse triggers where SDL's driver has them,
//! LED, player index). An Xbox pad whose connection has no trigger motors
//! ([`trigger_motors_missing`]) gets the trigger cues in its grips
//! ([`Pads::haptics`]), and the run says so once per pad. A writer thread per slot (`sdl-out-N`) flushes it.
//! [`shutdown`] and [`quiet`] stop every motor on the way out through the
//! library's own stop calls only (`op::SHUTDOWN`, bounded; `op::QUIET`, a
//! try-lock), never an output write that waits on the library's lock.
//!
//! Gyro is not wired: the title's gamepad reading has no motion fields, so
//! the library never enables SDL's sensors (`Family::support` says why).
//!
//! Threading: the selection is made once (`OnceLock`); [`Pads`] keeps the
//! last poll behind a mutex taken by the input poll thread and, briefly, by
//! the rumble path; unix calls go through `unixgate::dispatch`, so
//! `unixgate::close` drains them at the end of the process.

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, Once, OnceLock, PoisonError};
use std::time::Duration;

use boxon_core::controller::backend::{self, InputBackend, Selection};
use boxon_core::controller::family::Platform;
use boxon_core::controller::{Control, Family, LogicalPad, PadCal};
use input_abi::{self as abi, PadRecord, Wire, button};

use super::dualsense_output::{COMMON, Haptics, Output, Protocol, ReportSink, TriggerStrength};
use super::pad_map;

/// The title's pad slots.
pub const PADS: usize = 4;

/// The file name of the library (`tools/build-boxon-vulkan.sh` installs it
/// next to `libvkback_unix.so`).
pub const LIBRARY: &str = "libboxon_input_unix.so";

/// One unix call: `op` on `args`, returning the NTSTATUS. `unixgate::dispatch`
/// into the loaded library; a fake in tests.
pub trait Call: Sync {
    fn call(&self, op: u32, args: *mut c_void) -> i32;
}

/// Why a call failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallError {
    /// The entry refused the struct (NTSTATUS), e.g. a version mismatch.
    Refused(i32),
    /// The entry ran and reported this `input_abi::ST_*`.
    Status(i32),
}

/// Calls `op` with `args` (a whole call struct, header first).
fn invoke<W: Wire>(lib: &dyn Call, op: u32, args: &mut W) -> Result<(), CallError> {
    let ptr = (args as *mut W).cast::<c_void>();
    let nt = lib.call(op, ptr);
    // SAFETY: every call struct starts with its `Header` (`#[repr(C)]`).
    let status = unsafe { (*ptr.cast::<abi::Header>()).status };
    match (nt, status) {
        (abi::STATUS_SUCCESS, abi::ST_OK) => Ok(()),
        (abi::STATUS_SUCCESS, st) => Err(CallError::Status(st)),
        (nt, _) => Err(CallError::Refused(nt)),
    }
}

/// `op::HELLO`: the library must speak this ABI version and have every entry.
///
/// INVARIANT (#296): a library of another ABI version is refused here, on
/// the PE side, as well as by the library itself; nothing else is called.
pub fn hello(lib: &dyn Call) -> Result<(), String> {
    let mut hello = abi::Hello::new();
    let nt = lib.call(abi::op::HELLO, (&raw mut hello).cast());
    if hello.unix_version != abi::ABI_VERSION {
        return Err(format!(
            "{LIBRARY} speaks input ABI {} but this build speaks {} (rebuild both)",
            hello.unix_version,
            abi::ABI_VERSION
        ));
    }
    if nt != abi::STATUS_SUCCESS || hello.header.status != abi::ST_OK {
        return Err(format!("{LIBRARY} refused op::HELLO ({nt:#x})"));
    }
    if hello.op_count < abi::op::COUNT {
        return Err(format!(
            "{LIBRARY} has {} entries, {} needed",
            hello.op_count,
            abi::op::COUNT
        ));
    }
    Ok(())
}

/// `op::INIT` with `lines` (SDL mapping lines): `Ok` with SDL's version, which
/// SDL3 loaded (`BOXON_SDL3_LIB`, bundled next to the library, or the
/// system's) and what became of the lines, `Err` with the library's reason
/// (no SDL3 loads, `SDL_Init` failing). The run logs either once
/// ([`selection`]).
pub fn init(lib: &dyn Call, lines: &str) -> Result<String, String> {
    let mut init = abi::Init::new(lines.as_bytes());
    match invoke(lib, abi::op::INIT, &mut init) {
        Ok(()) => {
            let v = init.sdl_version;
            let from = abi::get_str(&init.sdl_from);
            let from = if from.is_empty() {
                String::new()
            } else {
                format!(" ({from})")
            };
            Ok(format!(
                "SDL {}.{}.{}{from}; {} of your mapping lines added, {} refused",
                v / 1_000_000,
                v / 1000 % 1000,
                v % 1000,
                init.mappings_added,
                init.mappings_failed
            ))
        }
        Err(CallError::Status(abi::ST_NO_SDL | abi::ST_SDL_FAILED)) => {
            Err(abi::get_str(&init.error))
        }
        Err(e) => Err(format!("{LIBRARY} op::INIT failed: {e:?}")),
    }
}

/// The lines of a user mapping file SDL3 on Linux should get: no comments or
/// blanks, only lines for Linux or for no platform. (The HID path keeps the
/// Windows lines of the same file, `pad_map::load_database`.)
pub fn sdl_lines(text: &str) -> (String, usize) {
    let mut kept = String::new();
    let mut other = 0;
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let platform = line
            .split(',')
            .filter_map(|f| f.trim().strip_prefix("platform:"))
            .next();
        if platform.is_none_or(|p| p.trim().eq_ignore_ascii_case("Linux")) {
            kept.push_str(line);
            kept.push('\n');
        } else {
            other += 1;
        }
    }
    (kept, other)
}

/// SDL3's gamepad buttons as controls (all of [`Control`]: SDL reports
/// Xbox-layout positions, so no mapping line is needed).
const BUTTONS: [(u8, Control); 21] = [
    (button::SOUTH, Control::A),
    (button::EAST, Control::B),
    (button::WEST, Control::X),
    (button::NORTH, Control::Y),
    (button::BACK, Control::Back),
    (button::GUIDE, Control::Guide),
    (button::START, Control::Start),
    (button::LEFT_STICK, Control::LeftStick),
    (button::RIGHT_STICK, Control::RightStick),
    (button::LEFT_SHOULDER, Control::LeftShoulder),
    (button::RIGHT_SHOULDER, Control::RightShoulder),
    (button::DPAD_UP, Control::DpUp),
    (button::DPAD_DOWN, Control::DpDown),
    (button::DPAD_LEFT, Control::DpLeft),
    (button::DPAD_RIGHT, Control::DpRight),
    (button::MISC1, Control::Misc1),
    (button::RIGHT_PADDLE1, Control::Paddle1),
    (button::LEFT_PADDLE1, Control::Paddle2),
    (button::RIGHT_PADDLE2, Control::Paddle3),
    (button::LEFT_PADDLE2, Control::Paddle4),
    (button::TOUCHPAD, Control::Touchpad),
];

/// A pad record as an Xbox-layout logical pad, before the user's remap:
/// sticks -1..=1 with Y up, triggers 0..=1, no dead zone (the user's, in the
/// remap).
pub fn logical_pad(record: &PadRecord) -> LogicalPad {
    let stick = |v: i16| (f32::from(v) / 32767.0).clamp(-1.0, 1.0);
    let trigger = |v: i16| (f32::from(v) / 32767.0).clamp(0.0, 1.0);
    let [lx, ly, rx, ry, lt, rt] = record.axes;
    let mut pad = LogicalPad {
        buttons: 0,
        // SDL's Y is down positive; the title's pad (and LogicalPad) up.
        axes: [
            stick(lx),
            -stick(ly),
            stick(rx),
            -stick(ry),
            trigger(lt),
            trigger(rt),
        ],
    };
    for (b, control) in BUTTONS {
        if record.held(b) {
            pad.press(control);
        }
    }
    pad
}

/// The family of a pad SDL reports: ids, else its name, else generic.
pub fn family(record: &PadRecord) -> Family {
    Family::resolve(record.vendor, record.product, &abi::get_str(&record.name))
}

/// What the readers of a backend are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readers {
    /// Boxon's SDL3 library.
    pub sdl: bool,
    /// XInput slots (`XInputGetState` / `XInputSetState`).
    pub xinput: bool,
    /// The HID reader (`hidpad`, with its `IG_` de-duplication).
    pub hid: bool,
    /// `Windows.Gaming.Input` impulse triggers (`wgi_triggers`).
    pub wgi: bool,
}

/// Who reads pads under `backend`.
///
/// INVARIANT (#296): exactly one of SDL3 or the Windows readers; under
/// `unixlib` no XInput, HID or WGI call is ever made, so each physical pad has
/// one owner and one rumble path.
pub fn readers(backend: InputBackend) -> Readers {
    let windows = backend.reads_windows_pads();
    Readers {
        sdl: !windows,
        xinput: windows,
        hid: windows,
        wgi: backend.uses_wgi(),
    }
}

/// What the run logs, once per pad, when a pad whose model has impulse
/// trigger motors connects without them.
pub const TRIGGER_MOTORS_UNAVAILABLE: &str = "trigger motors unavailable on this connection";

/// Whether `record` is a pad whose model has impulse trigger motors (Xbox One
/// / Series / Elite) but whose connection gives SDL none: SDL's per-pad
/// `SDL_PROP_GAMEPAD_CAP_TRIGGER_RUMBLE_BOOLEAN` (`CAP_TRIGGER_RUMBLE`, read
/// by the library when it opens the pad) is false, e.g. over USB through
/// Linux's `xpad` driver. Such a pad's trigger cues fold into its grips.
pub fn trigger_motors_missing(record: &PadRecord) -> bool {
    record.kind != abi::kind::PS5
        && record.caps & abi::CAP_TRIGGER_RUMBLE == 0
        && family(record).hardware().trigger_motors
}

/// Sends a pad's output state as unix calls.
pub struct UnixSink {
    lib: &'static dyn Call,
    id: u32,
    /// DualSense effect blocks go as `op::EFFECT` while SDL takes them.
    effects: bool,
}

impl UnixSink {
    fn output(&self, levels: [u8; 8], flags: u32) -> bool {
        let [low, high, left, right, r, g, b, player] = levels;
        let level = |v: u8| u16::from(v) * 257;
        let mut out = abi::Output::new(self.id);
        out.flags = flags;
        (out.low, out.high) = (level(low), level(high));
        (out.left_trigger, out.right_trigger) = (level(left), level(right));
        out.rgb = [r, g, b];
        out.player = player;
        invoke(self.lib, abi::op::OUTPUT, &mut out).is_ok()
    }
}

impl ReportSink for UnixSink {
    fn write(&mut self, report: &[u8]) -> bool {
        let all = abi::OUT_RUMBLE | abi::OUT_TRIGGERS | abi::OUT_LED | abi::OUT_PLAYER;
        if let Ok(levels) = <[u8; 8]>::try_from(report) {
            return self.output(levels, all);
        }
        if report.len() != COMMON {
            return false;
        }
        if self.effects {
            let Some(mut effect) = abi::Effect::new(self.id, report) else {
                return false;
            };
            match invoke(self.lib, abi::op::EFFECT, &mut effect) {
                Ok(()) => return true,
                Err(CallError::Status(abi::ST_NO_DEVICE)) => return false,
                Err(e) => {
                    // SDL reads the pad without its HIDAPI driver (no hidraw
                    // access): no effect packets, but rumble and the LED work.
                    tracing::warn!(
                        id = self.id,
                        error = ?e,
                        "DualSense effect packets refused by SDL (no hidraw access?); grip rumble and lightbar only"
                    );
                    self.effects = false;
                }
            }
        }
        // The effect block's grip motors (right at 2, left at 3) and colour.
        let levels = [
            report[3], report[2], 0, 0, report[44], report[45], report[46], 0,
        ];
        self.output(levels, abi::OUT_RUMBLE | abi::OUT_LED)
    }
}

/// What the last poll said.
#[derive(Default)]
struct Seen {
    generation: Option<u32>,
    /// Connected pads, in the order they connected.
    pads: Vec<PadRecord>,
    /// The pad id playing each slot's output.
    slots: [Option<u32>; PADS],
}

/// The library's pads, as the input poll reads them.
pub struct Pads {
    lib: &'static dyn Call,
    seen: Mutex<Seen>,
    outputs: &'static [Output<UnixSink>; PADS],
    /// Starts slot `n`'s writer thread (once).
    start_writer: fn(&'static Output<UnixSink>, usize),
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A readable list of `CAP_*` bits for the log.
fn caps_text(caps: u32) -> String {
    let names = [
        (abi::CAP_RUMBLE, "rumble"),
        (abi::CAP_TRIGGER_RUMBLE, "trigger-rumble"),
        (abi::CAP_RGB_LED, "rgb-led"),
        (abi::CAP_PLAYER_LED, "player-led"),
    ];
    let list: Vec<&str> = names
        .iter()
        .filter(|(bit, _)| caps & bit != 0)
        .map(|&(_, n)| n)
        .collect();
    if list.is_empty() {
        "none".into()
    } else {
        list.join(",")
    }
}

impl Pads {
    pub fn new(
        lib: &'static dyn Call,
        outputs: &'static [Output<UnixSink>; PADS],
        start_writer: fn(&'static Output<UnixSink>, usize),
    ) -> Pads {
        Pads {
            lib,
            seen: Mutex::new(Seen::default()),
            outputs,
            start_writer,
        }
    }

    /// Polls the library and moves each slot's output to the pad now playing
    /// the slot. Call once per input poll (slot 0's turn).
    pub fn refresh(&self) {
        let mut poll = abi::Poll::new();
        let ok = invoke(self.lib, abi::op::POLL, &mut poll).is_ok();
        let mut seen = lock(&self.seen);
        let mut pads: Vec<PadRecord> = Vec::new();
        if ok {
            for record in poll.pads() {
                // SDL never reports an id twice; one owner per pad even if it did.
                if record.id != 0 && !pads.iter().any(|p| p.id == record.id) {
                    pads.push(*record);
                }
            }
        }
        let generation = ok.then_some(poll.generation);
        if seen.generation != generation {
            for p in pads
                .iter()
                .filter(|p| !seen.pads.iter().any(|s| s.id == p.id))
            {
                tracing::info!(
                    id = p.id,
                    family = family(p).id(),
                    name = %abi::get_str(&p.name),
                    ids = format_args!("{:04x}:{:04x}", p.vendor, p.product),
                    wireless = p.connection == abi::CONNECTION_WIRELESS,
                    caps = %caps_text(p.caps),
                    "controller connected (SDL3)"
                );
                if trigger_motors_missing(p) {
                    tracing::warn!(
                        id = p.id,
                        family = family(p).id(),
                        "{TRIGGER_MOTORS_UNAVAILABLE} (SDL has no trigger rumble for this pad, e.g. USB through Linux's xpad driver; Bluetooth has it); its trigger cues fold into the grip rumble"
                    );
                }
            }
            for p in seen
                .pads
                .iter()
                .filter(|s| !pads.iter().any(|p| p.id == s.id))
            {
                tracing::info!(
                    id = p.id,
                    family = family(p).id(),
                    "controller disconnected (SDL3)"
                );
            }
            seen.generation = generation;
        }
        seen.pads = pads;
        let leds = pad_map::settings().player_leds;
        for slot in 0..PADS {
            let now = seen.pads.get(slot).copied();
            let out = &self.outputs[slot];
            if seen.slots[slot] != now.map(|p| p.id) {
                // INVARIANT (#222, #296): the pad that stops playing a slot
                // stops vibrating; the one that starts playing it starts idle.
                if seen.slots[slot].is_some() {
                    out.reset();
                    out.flush();
                    out.detach();
                }
                if let Some(record) = now {
                    let ps5 = record.kind == abi::kind::PS5;
                    let sink = UnixSink {
                        lib: self.lib,
                        id: record.id,
                        effects: ps5,
                    };
                    let protocol = if ps5 {
                        Protocol::SdlDualSense
                    } else {
                        Protocol::Sdl
                    };
                    out.attach(sink, protocol, 0, Haptics::from_env().lightbar);
                    (self.start_writer)(out, slot);
                }
                seen.slots[slot] = now.map(|p| p.id);
            }
            if now.is_some() {
                out.set_player(pad_map::player_for_slot(leds, slot));
            }
        }
    }

    /// The pad playing `slot`, its reading before the remap, and the user's
    /// calibration for it (by ids; the library reports no serial).
    ///
    /// INVARIANT (#297): SDL3 already applied the pad's factory calibration
    /// (Switch SPI, and its own per driver); only the user's layer is added,
    /// in `Mapper::apply`. The HID reader's Switch factory layer
    /// (`switch_hid`) never runs under this backend ([`readers`]).
    pub fn slot(&self, slot: usize) -> Option<(Family, LogicalPad, &'static PadCal)> {
        lock(&self.seen).pads.get(slot).map(|r| {
            let cal = pad_map::calibration(Some((r.vendor, r.product)), None);
            (family(r), logical_pad(r), cal)
        })
    }

    /// The haptics settings the rumble path uses for the pad playing `slot`:
    /// `haptics`, with the trigger strength `Off` when the pad's connection
    /// has no trigger motors ([`trigger_motors_missing`]).
    ///
    /// INVARIANT (#296): a trigger cue is never silently dropped on an Xbox
    /// pad SDL drives without trigger rumble; it folds into the grips by the
    /// `#222` `Off` rule (`Haptics::levels`), as on Wine's XInput path.
    pub fn haptics(&self, slot: usize, haptics: Haptics) -> Haptics {
        let missing = lock(&self.seen)
            .pads
            .get(slot)
            .is_some_and(trigger_motors_missing);
        if missing {
            Haptics {
                strength: TriggerStrength::Off,
                ..haptics
            }
        } else {
            haptics
        }
    }

    /// The output of the pad playing `slot`, if one does.
    pub fn output(&self, slot: usize) -> Option<&'static Output<UnixSink>> {
        let outputs = self.outputs;
        lock(&self.seen)
            .slots
            .get(slot)
            .copied()
            .flatten()
            .map(|_| &outputs[slot])
    }

    /// The end of the process (also a crash the title's filter does not
    /// handle, `abort` and `TerminateProcess`): closes every output without
    /// writing, then `op::SHUTDOWN`, which stops the motors, releases DualSense
    /// triggers, turns the lights off and quits SDL, waiting at most the
    /// library's `SHUTDOWN_WAIT` for its lock.
    ///
    /// INVARIANT (#296): the exit path never sends `op::OUTPUT` / `op::EFFECT`,
    /// which wait on the library's lock without a bound; a thread that faulted
    /// inside SDL may hold it for good. Past the bound the library leaves a
    /// stop request for the holder instead.
    pub fn shutdown(&self) {
        for out in self.outputs {
            out.close_now();
        }
        let _ = invoke(self.lib, abi::op::SHUTDOWN, &mut abi::Bare::new());
    }

    /// A crash or a panic: `op::QUIET` only (a try-lock in the library that
    /// leaves a stop request when the lock is held), and every output wants
    /// idle without writing.
    ///
    /// INVARIANT (#296): the crash path never waits. It never sends
    /// `op::OUTPUT` / `op::EFFECT` (an output engine's write takes the
    /// library's lock), so a fault inside SDL that reaches the crash handler
    /// while that lock is held cannot deadlock here.
    pub fn quiet(&self) {
        for out in self.outputs {
            out.idle_now();
        }
        let _ = invoke(self.lib, abi::op::QUIET, &mut abi::Bare::new());
    }
}

/// Each slot's output.
static OUTPUTS: [Output<UnixSink>; PADS] = [const { Output::new() }; PADS];

/// The library's pads, once [`start_library`] succeeded.
static PADS_STATE: OnceLock<Pads> = OnceLock::new();

/// The shortest time between two output writes.
const WRITE_INTERVAL: Duration = Duration::from_millis(4);

fn start_writer(out: &'static Output<UnixSink>, slot: usize) {
    static WRITERS: [Once; PADS] = [const { Once::new() }; PADS];
    #[cfg(windows)]
    super::quiet_controllers_on_panic();
    WRITERS[slot].call_once(|| {
        let _ = std::thread::Builder::new()
            .name(format!("sdl-out-{slot}"))
            .spawn(move || {
                let mut seen = 0;
                loop {
                    seen = out.wait(seen);
                    out.flush();
                    std::thread::sleep(WRITE_INTERVAL);
                }
            });
    });
}

/// Whether this process runs under Wine.
fn on_wine() -> bool {
    #[cfg(windows)]
    {
        super::vk_hle::xmem::on_wine()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The user's mapping lines for SDL3, read from `BOXON_PAD_DB`.
fn user_lines() -> String {
    let raw = &pad_map::settings().mapping_db;
    if raw.is_empty() {
        return String::new();
    }
    let path = pad_map::host_path(raw.as_ref());
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let (lines, other) = sdl_lines(&text);
            tracing::info!(
                path = %path.display(),
                lines = lines.lines().count(),
                other_platform = other,
                "controller mapping file lines for SDL3"
            );
            lines
        }
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "BOXON_PAD_DB");
            String::new()
        }
    }
}

/// Loads the library, checks its version and starts SDL3; on success the
/// pads are ready ([`pads`]). `Ok` carries SDL's version for the log.
fn start_library() -> Result<String, String> {
    let lib = host::load()?;
    hello(lib)?;
    let detail = init(lib, &user_lines())?;
    let _ = PADS_STATE.set(Pads::new(lib, &OUTPUTS, start_writer));
    Ok(detail)
}

/// The run's backend and why, decided (and logged) once.
///
/// The first caller decides, and that is the input poll (`gameinput`'s
/// source, under its lock, on the title's thread at the hub's first poll):
/// under Wine with `auto` / `unixlib` it loads the library and runs
/// `SDL_Init(SDL_INIT_GAMEPAD)` there, once, before that poll returns
/// (`U36` P11). It is not moved to a background thread on purpose:
/// until the backend is known no reader may run (the one-owner rule,
/// [`readers`]), so the first polls would report no pads, or a Windows reader
/// would take the pads and then hand them to SDL mid-run.
pub fn selection() -> &'static Selection {
    static SELECTION: OnceLock<Selection> = OnceLock::new();
    SELECTION.get_or_init(|| {
        let s = backend::select(pad_map::settings().input_backend, on_wine(), start_library);
        tracing::info!(
            backend = s.backend.as_str(),
            reason = %s.reason,
            "controller input backend"
        );
        s
    })
}

/// The run's backend.
pub fn backend() -> InputBackend {
    selection().backend
}

/// What `Family::support` describes the run's pads with.
pub fn platform() -> Platform {
    backend().platform()
}

/// The library's pads, when the run reads pads with it.
pub fn pads() -> Option<&'static Pads> {
    (backend() == InputBackend::Unixlib)
        .then(|| PADS_STATE.get())
        .flatten()
}

/// The end of the process (`modules::before_process_end`, before
/// `unixgate::close`): stops the library's pads and SDL. Does nothing when
/// the library was never started.
pub fn shutdown() {
    if let Some(pads) = PADS_STATE.get() {
        pads.shutdown();
    }
}

/// A crash or a panic (`modules::quiet_controllers`): never waits.
pub fn quiet() {
    if let Some(pads) = PADS_STATE.get() {
        pads.quiet();
    }
}

#[cfg(windows)]
mod host {
    use boxon_gpu_vk::unixgate;

    use super::{Call, LIBRARY};

    /// The loaded library: ntdll's dispatcher and its handle.
    struct Lib {
        dispatch: unixgate::Dispatcher,
        handle: u64,
    }

    impl Call for Lib {
        fn call(&self, op: u32, args: *mut std::ffi::c_void) -> i32 {
            // SAFETY: the library's handle and an argument struct of `op`
            // (every caller passes one through `invoke`/`hello`); the gate
            // refuses calls once the process is ending.
            unsafe { unixgate::dispatch(self.dispatch, self.handle, op, args) }
        }
    }

    /// Loads `libboxon_input_unix.so`: `BOXON_INPUT_SO`, else
    /// `$HOME/.cache/boxon-vulkan/bin/`, by path (class 1002), else the
    /// builtin stub `boxon_input.dll` on `WINEDLLPATH` (class 1000).
    pub(super) fn load() -> Result<&'static dyn Call, String> {
        let env_so = boxon_core::env::var("BOXON_INPUT_SO");
        let home = std::env::var("HOME").ok();
        let wine_home = std::env::var("WINEHOMEDIR").ok();
        let so = unixgate::resolve_lib(
            LIBRARY,
            env_so.as_deref(),
            home.as_deref(),
            wine_home.as_deref(),
            |p| std::path::Path::new(p).is_file(),
        );
        let (dispatch, handle) = unixgate::load_unixlib(so.as_deref(), c"boxon_input.dll", "input")
            .ok_or_else(|| format!("{LIBRARY} did not load (see the `input:` log lines)"))?;
        Ok(Box::leak(Box::new(Lib { dispatch, handle })))
    }
}

#[cfg(not(windows))]
mod host {
    use super::Call;

    /// No Wine unix library outside a Windows process; never asked
    /// (`select` only loads under Wine).
    pub(super) fn load() -> Result<&'static dyn Call, String> {
        Err("no Wine unix library outside Windows".into())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use boxon_core::controller::backend::BackendRequest;
    use boxon_core::controller::{Axis, ControllerSettings};
    use input_abi::{CAP_PLAYER_LED, CAP_RGB_LED, CAP_RUMBLE, CAP_TRIGGER_RUMBLE, put_str};

    use super::super::dualsense_output::{LightbarMode, OutputState, effect_block};
    use super::*;

    /// One call the fake library got, decoded.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) enum Got {
        Output(abi::Output),
        Effect(u32, Vec<u8>),
        Shutdown,
        Quiet,
    }

    /// The unix library as the ABI describes it, with pads a test plugs in.
    #[derive(Default)]
    pub(crate) struct FakeLib {
        pub(crate) pads: Mutex<Vec<PadRecord>>,
        pub(crate) generation: Mutex<u32>,
        pub(crate) got: Mutex<Vec<Got>>,
        /// `unix_version` the fake answers (0 = this ABI's).
        pub(crate) version: u32,
        /// Effect packets the fake refuses (SDL without HIDAPI).
        pub(crate) refuse_effects: bool,
        pub(crate) init_error: Option<String>,
        /// The library's lock is held by a thread stuck inside SDL: a call
        /// that waits on it (`op::OUTPUT`, `op::EFFECT`) would never return,
        /// so it panics here; the stop calls answer `ST_BUSY`.
        pub(crate) stuck: std::sync::atomic::AtomicBool,
    }

    impl FakeLib {
        pub(crate) fn leak(self) -> &'static FakeLib {
            Box::leak(Box::new(self))
        }

        pub(crate) fn plug(&self, record: PadRecord) {
            lock(&self.pads).push(record);
            *lock(&self.generation) += 1;
        }

        pub(crate) fn unplug(&self, id: u32) {
            lock(&self.pads).retain(|p| p.id != id);
            *lock(&self.generation) += 1;
        }

        pub(crate) fn got(&self) -> Vec<Got> {
            lock(&self.got).clone()
        }
    }

    /// Reads and writes a `W` at `args`, as the library would.
    fn with<W: Wire>(args: *mut c_void, f: impl FnOnce(&mut W) -> i32) -> i32 {
        // SAFETY: the tests pass the struct of each op.
        let w = unsafe { &mut *args.cast::<W>() };
        let status = f(w);
        // SAFETY: header first.
        unsafe { (*args.cast::<abi::Header>()).status = status };
        abi::STATUS_SUCCESS
    }

    impl Call for FakeLib {
        fn call(&self, op: u32, args: *mut c_void) -> i32 {
            match op {
                abi::op::HELLO => {
                    // SAFETY: a Hello.
                    let h = unsafe { &mut *args.cast::<abi::Hello>() };
                    h.unix_version = if self.version == 0 {
                        abi::ABI_VERSION
                    } else {
                        self.version
                    };
                    h.op_count = abi::op::COUNT;
                    if h.unix_version == abi::ABI_VERSION {
                        abi::STATUS_SUCCESS
                    } else {
                        h.header.status = abi::ST_VERSION;
                        abi::STATUS_REVISION_MISMATCH
                    }
                }
                abi::op::INIT => with::<abi::Init>(args, |init| match &self.init_error {
                    Some(e) => {
                        put_str(&mut init.error, e);
                        abi::ST_NO_SDL
                    }
                    None => {
                        init.sdl_version = 3_004_022;
                        init.mappings_added = init.mappings_len.min(1);
                        put_str(&mut init.sdl_from, "bundled: /opt/boxon/libSDL3.so.0");
                        abi::ST_OK
                    }
                }),
                abi::op::POLL => with::<abi::Poll>(args, |poll| {
                    let pads = lock(&self.pads);
                    poll.generation = *lock(&self.generation);
                    poll.count = pads.len() as u32;
                    for (slot, p) in poll.pads.iter_mut().zip(pads.iter()) {
                        *slot = *p;
                    }
                    abi::ST_OK
                }),
                abi::op::OUTPUT | abi::op::EFFECT
                    if self.stuck.load(std::sync::atomic::Ordering::SeqCst) =>
                {
                    panic!("op {op} waits on the library's lock, which a stuck thread holds")
                }
                abi::op::SHUTDOWN | abi::op::QUIET
                    if self.stuck.load(std::sync::atomic::Ordering::SeqCst) =>
                {
                    with::<abi::Bare>(args, |_| {
                        lock(&self.got).push(if op == abi::op::QUIET {
                            Got::Quiet
                        } else {
                            Got::Shutdown
                        });
                        abi::ST_BUSY
                    })
                }
                abi::op::OUTPUT => with::<abi::Output>(args, |o| {
                    if !lock(&self.pads).iter().any(|p| p.id == o.id) {
                        return abi::ST_NO_DEVICE;
                    }
                    lock(&self.got).push(Got::Output(*o));
                    abi::ST_OK
                }),
                abi::op::EFFECT => with::<abi::Effect>(args, |e| {
                    if self.refuse_effects {
                        return abi::ST_REFUSED;
                    }
                    lock(&self.got).push(Got::Effect(e.id, e.bytes().unwrap().to_vec()));
                    abi::ST_OK
                }),
                abi::op::SHUTDOWN => with::<abi::Bare>(args, |_| {
                    lock(&self.got).push(Got::Shutdown);
                    abi::ST_OK
                }),
                abi::op::QUIET => with::<abi::Bare>(args, |_| {
                    lock(&self.got).push(Got::Quiet);
                    abi::ST_OK
                }),
                _ => abi::STATUS_INVALID_PARAMETER,
            }
        }
    }

    pub(crate) fn record(
        id: u32,
        vendor: u16,
        product: u16,
        kind: u8,
        caps: u32,
        name: &str,
    ) -> PadRecord {
        let mut r = PadRecord {
            id,
            vendor,
            product,
            kind,
            caps,
            ..PadRecord::EMPTY
        };
        put_str(&mut r.name, name);
        r
    }

    pub(crate) fn dualsense(id: u32) -> PadRecord {
        record(
            id,
            0x054c,
            0x0ce6,
            abi::kind::PS5,
            CAP_RUMBLE | CAP_RGB_LED | CAP_PLAYER_LED,
            "DualSense Wireless Controller",
        )
    }

    pub(crate) fn xbox_series(id: u32) -> PadRecord {
        record(
            id,
            0x045e,
            0x0b13,
            abi::kind::XBOXONE,
            CAP_RUMBLE | CAP_TRIGGER_RUMBLE,
            "Xbox Series X Controller",
        )
    }

    fn no_writer(_: &'static Output<UnixSink>, _: usize) {}

    pub(crate) fn pads(lib: &'static FakeLib) -> &'static Pads {
        let outputs: &'static [Output<UnixSink>; PADS] =
            Box::leak(Box::new([const { Output::new() }; PADS]));
        Box::leak(Box::new(Pads::new(lib, outputs, no_writer)))
    }

    #[test]
    fn hello_refuses_another_abi_version_and_init_reports_why() {
        let lib = FakeLib::default().leak();
        assert_eq!(hello(lib), Ok(()));
        let newer = FakeLib {
            version: abi::ABI_VERSION + 1,
            ..FakeLib::default()
        }
        .leak();
        let err = hello(newer).unwrap_err();
        let want = format!(
            "input ABI {} but this build speaks {}",
            abi::ABI_VERSION + 1,
            abi::ABI_VERSION
        );
        assert!(err.contains(&want), "{err}");

        let detail = init(lib, "line\n").unwrap();
        assert!(
            detail.starts_with(
                "SDL 3.4.22 (bundled: /opt/boxon/libSDL3.so.0); 1 of your mapping lines added"
            ),
            "{detail}"
        );
        let missing = FakeLib {
            init_error: Some("SDL3 not found (libSDL3.so.0: cannot open)".into()),
            ..FakeLib::default()
        }
        .leak();
        assert_eq!(
            init(missing, "").unwrap_err(),
            "SDL3 not found (libSDL3.so.0: cannot open)"
        );
    }

    /// Backend selection with injected availability, through the library
    /// calls the run makes: a library that refuses the version or cannot
    /// start SDL3 leaves the run on Wine's HID path.
    #[test]
    fn selection_takes_unixlib_only_when_the_library_starts() {
        let start = |lib: &'static FakeLib| move || hello(lib).and_then(|()| init(lib, ""));
        let good = FakeLib::default().leak();
        let s = backend::select(BackendRequest::Auto, true, start(good));
        assert_eq!(s.backend, InputBackend::Unixlib);
        assert!(s.reason.contains("SDL 3.4.22"), "{}", s.reason);
        let old = FakeLib {
            version: 7,
            ..FakeLib::default()
        }
        .leak();
        let s = backend::select(BackendRequest::Auto, true, start(old));
        assert_eq!(s.backend, InputBackend::Hid);
        assert!(s.reason.contains("input ABI 7"), "{}", s.reason);
        let no_sdl = FakeLib {
            init_error: Some("SDL3 not found".into()),
            ..FakeLib::default()
        }
        .leak();
        assert_eq!(
            backend::select(BackendRequest::Unixlib, true, start(no_sdl)).backend,
            InputBackend::Hid
        );
        assert_eq!(
            backend::select(BackendRequest::Auto, false, start(good)).backend,
            InputBackend::Native
        );
    }

    #[test]
    fn mapping_lines_for_sdl_keep_linux_and_platformless_lines() {
        let text = "# pads\n\
            030000004c050000e60c000000000000,DualSense,a:b1,platform:Windows,\n\
            050000004c050000e60c000000000000,DualSense,a:b0,platform:Linux,\n\
            \n\
            03000000aaaa0000bbbb000000000000,Any,a:b0,\n\
            03000000aaaa0000cccc000000000000,Mac,a:b0,platform:Mac OS X,\n";
        let (lines, other) = sdl_lines(text);
        assert_eq!(other, 2);
        assert_eq!(
            lines,
            "050000004c050000e60c000000000000,DualSense,a:b0,platform:Linux,\n\
             03000000aaaa0000bbbb000000000000,Any,a:b0,\n"
        );
    }

    /// SDL event state (as the library reports it) -> the title's controls:
    /// every SDL button, paddles and the mic button included, and the axes.
    #[test]
    fn records_become_logical_pads() {
        let mut r = dualsense(3);
        for (b, _) in BUTTONS {
            r.buttons |= 1 << b;
        }
        r.buttons |= 1 << button::MISC2; // no control: ignored
        r.axes = [-32768, -32768, 32767, 32767, 32767, 0];
        let pad = logical_pad(&r);
        for c in Control::ALL {
            assert!(pad.is_pressed(c), "{c:?}");
        }
        assert_eq!(pad.axis(Axis::LeftX), -1.0);
        assert_eq!(pad.axis(Axis::LeftY), 1.0, "SDL up is the title's up");
        assert_eq!(pad.axis(Axis::RightX), 1.0);
        assert_eq!(pad.axis(Axis::RightY), -1.0);
        assert_eq!(
            (pad.axis(Axis::LeftTrigger), pad.axis(Axis::RightTrigger)),
            (1.0, 0.0)
        );
        let mut mic = dualsense(3);
        mic.buttons = 1 << button::MISC1 | 1 << button::LEFT_PADDLE1;
        let pad = logical_pad(&mic);
        assert!(pad.is_pressed(Control::Misc1) && pad.is_pressed(Control::Paddle2));
        assert_eq!(pad.buttons.count_ones(), 2);
        assert_eq!(family(&mic), Family::DualSense);
        assert_eq!(family(&xbox_series(1)), Family::XboxSeries);
        // A paddle reaches the title only through the remap (the default binds none).
        let mut settings = ControllerSettings::default();
        settings.bind("xbox_elite", "paddle1", "a").unwrap();
        let mut elite = record(4, 0x045e, 0x0b00, abi::kind::XBOXONE, 0, "Xbox Elite");
        elite.buttons = 1 << button::RIGHT_PADDLE1;
        assert_eq!(family(&elite), Family::XboxElite);
        let out = settings
            .mapper(family(&elite))
            .apply(logical_pad(&elite), &PadCal::default());
        assert!(out.holds(boxon_core::key_bindings::Action::A));
    }

    /// `#297`: no double calibration under SDL3. SDL already applied the
    /// Switch Pro's factory calibration, so its values reach the remap as
    /// they are: the HID reader (whose Switch factory layer is
    /// `switch_hid`) is not a reader under this backend, the slot carries
    /// only the user's layer (by ids; identity when none is set), and the
    /// family table says SDL owns the factory calibration.
    #[test]
    fn sdl_pads_are_not_calibrated_twice() {
        use boxon_core::controller::family::{Feature, Support};
        assert!(!readers(InputBackend::Unixlib).hid);
        assert!(matches!(
            Family::SwitchPro.support(Feature::FactoryCalibration, Platform::Unixlib),
            Support::Driven { note } if note.contains("SDL3")
        ));
        let lib = FakeLib::default().leak();
        let mut pro = record(5, 0x057e, 0x2009, abi::kind::UNKNOWN, 0, "Pro Controller");
        // Full right and up, a diagonal, partial values, a trigger.
        pro.axes = [32767, -32767, 23170, 23170, 0, 32767];
        lib.plug(pro);
        let pads = pads(lib);
        pads.refresh();
        let (fam, pad, cal) = pads.slot(0).unwrap();
        assert_eq!(fam, Family::SwitchPro);
        assert!(cal.is_identity(), "no user calibration in this run");
        assert_eq!(pad, logical_pad(&pro));
        let out = ControllerSettings::default().mapper(fam).apply(pad, cal);
        assert_eq!((out.left_x, out.left_y), (1.0, 1.0));
        assert_eq!((out.right_x, out.right_y), (pad.axes[2], pad.axes[3]));
        assert_eq!((out.left_trigger, out.right_trigger), (0.0, 1.0));
    }

    /// INVARIANT (#296) one owner per pad: under `unixlib` the Windows
    /// readers are never asked, so Wine's XInput / HID / `IG_` view of the
    /// same pad cannot fill a second slot; elsewhere SDL is never read.
    #[test]
    fn one_owner_per_physical_pad() {
        assert_eq!(
            readers(InputBackend::Unixlib),
            Readers {
                sdl: true,
                xinput: false,
                hid: false,
                wgi: false
            }
        );
        assert_eq!(
            readers(InputBackend::Hid),
            Readers {
                sdl: false,
                xinput: true,
                hid: true,
                wgi: false
            }
        );
        assert!(readers(InputBackend::Native).wgi && !readers(InputBackend::Native).sdl);

        // The library lists one physical DualSense once, even if a broken
        // report repeated it: it plays slot 0 and nothing else.
        let lib = FakeLib::default().leak();
        lib.plug(dualsense(5));
        lib.plug(dualsense(5));
        let pads = pads(lib);
        pads.refresh();
        assert!(pads.slot(0).is_some());
        assert!(pads.slot(1).is_none(), "a twin never plays a second slot");
        assert!(pads.output(0).is_some() && pads.output(1).is_none());
    }

    #[test]
    fn slots_follow_connection_order_and_hot_plug() {
        let lib = FakeLib::default().leak();
        let pads = pads(lib);
        pads.refresh();
        assert!(pads.slot(0).is_none());
        lib.plug(xbox_series(7));
        lib.plug(dualsense(9));
        pads.refresh();
        assert_eq!(pads.slot(0).unwrap().0, Family::XboxSeries);
        assert_eq!(pads.slot(1).unwrap().0, Family::DualSense);
        lib.unplug(7);
        pads.refresh();
        assert_eq!(pads.slot(0).unwrap().0, Family::DualSense);
        assert!(pads.slot(1).is_none() && pads.output(1).is_none());
    }

    /// `#222`'s rumble rule on SDL pads: an Xbox pad's four levels reach SDL
    /// rumble and trigger rumble at the trigger strength; a DualSense gets the
    /// effect block (adaptive triggers); the pad that leaves a slot is
    /// stopped before the next one takes it.
    #[test]
    fn output_reaches_the_pad_that_plays_the_slot() {
        let lib = FakeLib::default().leak();
        lib.plug(xbox_series(7));
        lib.plug(dualsense(9));
        let pads = pads(lib);
        pads.refresh();
        let haptics = Haptics::default();
        let xbox = pads.output(0).unwrap();
        xbox.flush();
        xbox.set(haptics.output_state([1.0, 0.5, 0.0, 1.0]));
        xbox.flush();
        let Some(Got::Output(o)) = lib
            .got()
            .into_iter()
            .rev()
            .find(|g| matches!(g, Got::Output(o) if o.id == 7))
        else {
            panic!("{:?}", lib.got());
        };
        assert_eq!((o.low, o.high), (0xffff, 128 * 257));
        // Medium strength scales a full trigger to 2/3.
        assert_eq!((o.left_trigger, o.right_trigger), (0, 170 * 257));
        assert_eq!(
            o.flags,
            abi::OUT_RUMBLE | abi::OUT_TRIGGERS | abi::OUT_LED | abi::OUT_PLAYER
        );
        assert_eq!(o.player, 1, "slot 0 shows player 1");

        let ds = pads.output(1).unwrap();
        ds.set(haptics.output_state([0.0, 0.0, 1.0, 0.0]));
        ds.flush();
        let Some(Got::Effect(9, block)) = lib
            .got()
            .into_iter()
            .rev()
            .find(|g| matches!(g, Got::Effect(9, _)))
        else {
            panic!("{:?}", lib.got());
        };
        assert_eq!(block.len(), COMMON);
        assert_eq!(block[21], 0x01, "left trigger resistance on");
        assert_eq!(block[43], 0x0a, "player 2 LEDs");

        // The Xbox pad leaves: the DualSense moves from slot 1 to slot 0, and
        // its rumble for slot 1 is stopped before slot 0's output takes it.
        ds.set(haptics.output_state([1.0, 1.0, 0.0, 0.0]));
        ds.flush();
        lib.got.lock().unwrap().clear();
        lib.unplug(7);
        pads.refresh();
        assert_eq!(pads.slot(0).unwrap().0, Family::DualSense);
        let got = lib.got();
        let Some(Got::Effect(9, stop)) = got.first() else {
            panic!("{got:?}");
        };
        assert_eq!((stop[2], stop[3]), (0, 0), "slot 1's rumble stopped");
        assert!(pads.output(1).is_none());
    }

    /// INVARIANT (#296) P10: an Xbox pad SDL drives without trigger rumble
    /// (USB through `xpad`) gets the title's trigger cues in its grips by the
    /// `#222` `Off` rule; with trigger motors (Bluetooth) they stay on the
    /// triggers. The DualSense and pads without trigger motors are untouched.
    #[test]
    fn trigger_cues_fold_into_the_grips_without_trigger_motors() {
        let mut usb = xbox_series(7);
        usb.caps = CAP_RUMBLE;
        assert!(trigger_motors_missing(&usb));
        assert!(!trigger_motors_missing(&xbox_series(8)));
        assert!(!trigger_motors_missing(&dualsense(9)));
        let ds4 = record(10, 0x054c, 0x09cc, abi::kind::PS4, CAP_RUMBLE, "DS4");
        assert!(!trigger_motors_missing(&ds4), "no trigger motors to miss");

        let lib = FakeLib::default().leak();
        lib.plug(usb);
        lib.plug(xbox_series(8));
        let pads = pads(lib);
        pads.refresh();
        let base = Haptics::default();
        assert_eq!(pads.haptics(0, base).strength, TriggerStrength::Off);
        assert_eq!(pads.haptics(1, base), base);
        assert_eq!(pads.haptics(3, base), base, "no pad: unchanged");

        let last = |id| {
            lib.got()
                .into_iter()
                .rev()
                .find_map(|g| match g {
                    Got::Output(o) if o.id == id => Some(o),
                    _ => None,
                })
                .unwrap()
        };
        // A right-trigger cue only.
        let cue = [0.0, 0.0, 0.0, 1.0];
        for slot in 0..2 {
            let out = pads.output(slot).unwrap();
            out.flush();
            out.set(pads.haptics(slot, base).output_state(cue));
            out.flush();
        }
        let folded = last(7);
        assert_eq!(
            (folded.high, folded.left_trigger, folded.right_trigger),
            (128 * 257, 0, 0),
            "half strength into the right grip"
        );
        let kept = last(8);
        assert_eq!((kept.high, kept.right_trigger), (0, 170 * 257));
    }

    #[test]
    fn a_dualsense_without_effect_packets_keeps_rumble_and_light() {
        let lib = FakeLib {
            refuse_effects: true,
            ..FakeLib::default()
        }
        .leak();
        lib.plug(dualsense(9));
        let pads = pads(lib);
        pads.refresh();
        let out = pads.output(0).unwrap();
        out.set(Haptics::default().output_state([1.0, 0.0, 0.0, 0.0]));
        out.flush();
        let Some(Got::Output(o)) = lib.got().into_iter().last() else {
            panic!("{:?}", lib.got());
        };
        assert_eq!(
            (o.id, o.low, o.flags),
            (9, 0xffff, abi::OUT_RUMBLE | abi::OUT_LED)
        );
        assert_eq!(o.rgb, [0, 64, 255], "the resting blue");
    }

    #[test]
    fn shutdown_and_quiet_reach_the_library() {
        let lib = FakeLib::default().leak();
        lib.plug(xbox_series(7));
        let pads = pads(lib);
        pads.refresh();
        let out = pads.output(0).unwrap();
        out.flush();
        out.set(Haptics::default().output_state([1.0; 4]));
        out.flush();
        lib.got.lock().unwrap().clear();
        pads.quiet();
        assert_eq!(lib.got(), [Got::Quiet], "quiet writes no output");
        // Not final: the title's next rumble is written again, even the same
        // levels as before the panic.
        out.set(Haptics::default().output_state([1.0; 4]));
        out.flush();
        assert!(
            matches!(lib.got().last(), Some(Got::Output(o)) if o.low == 0xffff),
            "{:?}",
            lib.got()
        );
        lib.got.lock().unwrap().clear();
        pads.shutdown();
        assert_eq!(lib.got(), [Got::Shutdown], "the library stops and darkens");
        // Final: nothing is written after it.
        out.set(Haptics::default().output_state([1.0; 4]));
        out.flush();
        assert_eq!(lib.got(), [Got::Shutdown]);
    }

    /// INVARIANT (#296) P5: a fault inside SDL that reaches the crash handler
    /// (or the exit path) while the library's lock is held never deadlocks
    /// it: only `op::QUIET` / `op::SHUTDOWN` are sent (the fake panics on any
    /// call that would wait on the lock), with a DualSense and an Xbox pad
    /// rumbling and a writer mid-way.
    #[test]
    fn the_stop_path_sends_nothing_that_waits_on_the_librarys_lock() {
        let lib = FakeLib::default().leak();
        lib.plug(xbox_series(7));
        lib.plug(dualsense(9));
        let pads = pads(lib);
        pads.refresh();
        for slot in 0..2 {
            let out = pads.output(slot).unwrap();
            out.flush();
            out.set(Haptics::default().output_state([1.0; 4]));
            out.flush();
        }
        lib.stuck.store(true, std::sync::atomic::Ordering::SeqCst);
        lib.got.lock().unwrap().clear();
        let started = std::time::Instant::now();
        pads.quiet();
        pads.shutdown();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(lib.got(), [Got::Quiet, Got::Shutdown]);
    }

    /// The library's own release block (sent at shutdown, `#222`) is this
    /// engine's all-off DualSense report without its light flags.
    #[test]
    fn the_librarys_dualsense_release_block_matches_the_engines() {
        let mut block = effect_block(OutputState::default(), LightbarMode::Off);
        block[1] = 0;
        assert_eq!(block, abi::PS5_RELEASE_EFFECT);
    }

    /// Without the library nothing is selected or started on a non-Windows
    /// host (the run is not under Wine), and the globals stay empty.
    #[test]
    fn off_wine_the_library_is_never_started() {
        // INVARIANT (#245): `tools/ci-local.sh --wine-tests` runs every listed test under
        // Wine where `on_wine()` is true by definition; skip cleanly there and keep the full
        // assertion on native Linux and native Windows.
        if on_wine() {
            println!("SKIPPED: requires a non-Wine host (#245)");
            return;
        }
        assert!(!on_wine());
        assert!(PADS_STATE.get().is_none());
        shutdown();
        quiet();
    }
}

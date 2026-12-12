//! Xbox impulse triggers on native Windows (`#284`, the open part of `#222`).
//!
//! XInput has two grip motors only; the trigger motors of Xbox One / Series /
//! Elite pads are reached through `Windows.Gaming.Input`
//! (`Gamepad::SetVibration` with a `GamepadVibration`). Wine has no
//! `Windows.Gaming.Input`, so under Wine / Proton this module never calls it
//! (Rule 15: the launcher shows the feature disabled with that reason,
//! `Family::support` with [`runtime_platform`]); there Boxon's SDL3 library
//! drives trigger motors instead (`sdl_pads`, `#296`). WGI runs only when
//! `sdl_pads::readers` says so (the `native` backend).
//!
//! **Slot matching.** The title's rumble goes to an XInput slot, and WGI does
//! not say which slot a `Gamepad` plays. [`match_slots`] pairs them: only WGI
//! pads whose ids are a family with trigger motors; a slot and a pad pair
//! when their ids agree (the slot's from `XInputGetCapabilitiesEx`), kept
//! while they still agree, confirmed by the same held buttons when two pads
//! could play one slot, or the only candidate left. A slot without a sure
//! pad keeps XInput's two motors (`#222`'s rule: rumble follows the device
//! that plays the slot, never a guess).
//!
//! **Threading.** The title's `SetRumbleState` never calls WGI: it sets the
//! slot's [`Output`] (`gameinput::dispatch_rumble`), whose writer thread
//! (`wgi-out-N`) calls `SetVibration`, like a HID pad's writer. The matcher
//! (`wgi-triggers`) lists pads every two seconds (every 100 ms while a match
//! is ambiguous), attaches and detaches each slot's output, and publishes
//! [`routed`]. Neither thread holds a lock the title takes while in WGI.
//!
//! **Shutdown.** `modules::before_process_end` zeroes every slot's motors
//! (`Output::shutdown`), a crash or panic quiets them without waiting
//! (`Output::quiet_now`), and a pad that stops playing a slot is zeroed when
//! its sink drops. A pad whose `SetVibration` fails is dropped by its
//! output, and the matcher then gives the slot back to XInput's grips.
//!
//! The pure half (matching, fingerprints, the platform) builds and is tested
//! on every host; the WGI calls are in the Windows-only `host` module.

use std::sync::atomic::{AtomicBool, Ordering};

use boxon_core::controller::family::Platform;
use boxon_core::controller::{Axis, Control, Family, LogicalPad};

/// The title's pad slots.
pub const PADS: usize = 4;

/// Whether a WGI pad plays slot `slot`'s rumble now; the matcher sets it.
static ROUTED: [AtomicBool; PADS] = [const { AtomicBool::new(false) }; PADS];

/// What the runtime's pads are driven through: the run's input backend
/// (`sdl_pads::platform`, `#296`: [`Platform::Unixlib`] for Boxon's SDL3
/// library, [`Platform::Wine`] for Wine's HID / XInput,
/// [`Platform::NativeWindows`] on Windows). Off Windows (a launcher on
/// Linux) it is [`Platform::Wine`]; the launcher asks
/// `backend::expected` for what a run would pick.
pub fn runtime_platform() -> Platform {
    #[cfg(windows)]
    {
        // The run's input backend (`#296`): native Windows, Wine's HID /
        // XInput, or Boxon's SDL3 library.
        super::sdl_pads::platform()
    }
    #[cfg(not(windows))]
    {
        Platform::Wine
    }
}

/// Whether slot `slot`'s rumble goes to a WGI pad (all four motors) instead
/// of XInput. Never blocks; always `false` under Wine.
pub fn routed(slot: usize) -> bool {
    ROUTED.get(slot).is_some_and(|r| r.load(Ordering::Acquire))
}

/// What the matcher knows of a connected XInput slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotProbe {
    /// From `XInputGetCapabilitiesEx`; `None` matches any pad.
    pub ids: Option<(u16, u16)>,
    /// [`fingerprint`] of the slot's reading.
    pub fingerprint: u32,
}

/// What the matcher knows of a WGI gamepad.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WgiProbe {
    /// `RawGameController::NonRoamableId`: stable while the pad is connected.
    pub key: String,
    /// `RawGameController::HardwareVendorId` / `HardwareProductId`.
    pub ids: (u16, u16),
    pub fingerprint: u32,
}

/// The slots' pads ([`match_slots`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Matching {
    /// Per slot, an index into the WGI pads.
    pub pads: [Option<usize>; PADS],
    /// A slot has trigger-motor candidates but no sure match yet: look again
    /// soon (the held buttons settle it).
    pub ambiguous: bool,
}

/// Controls both XInput and WGI report (no guide, paddles or extras).
const COMMON: [Control; 14] = [
    Control::A,
    Control::B,
    Control::X,
    Control::Y,
    Control::Back,
    Control::Start,
    Control::LeftStick,
    Control::RightStick,
    Control::LeftShoulder,
    Control::RightShoulder,
    Control::DpUp,
    Control::DpDown,
    Control::DpLeft,
    Control::DpRight,
];

/// What is held on a pad, comparable between XInput and WGI: the common
/// buttons, and a bit each for a trigger past half way and a stick pushed
/// past half way. `0` is a pad at rest, which tells nothing.
pub fn fingerprint(pad: &LogicalPad) -> u32 {
    let buttons = COMMON
        .iter()
        .enumerate()
        .filter(|&(_, &c)| pad.is_pressed(c))
        .fold(0u32, |all, (i, _)| all | 1 << i);
    let past_half = |v: f32| v.abs() > 0.5;
    let analog = [
        past_half(pad.axis(Axis::LeftTrigger)),
        past_half(pad.axis(Axis::RightTrigger)),
        past_half(pad.axis(Axis::LeftX)) || past_half(pad.axis(Axis::LeftY)),
        past_half(pad.axis(Axis::RightX)) || past_half(pad.axis(Axis::RightY)),
    ];
    analog
        .iter()
        .enumerate()
        .filter(|&(_, &on)| on)
        .fold(buttons, |all, (i, _)| all | 1 << (16 + i))
}

/// Whether a WGI pad with `ids` has impulse trigger motors.
fn has_trigger_motors(ids: (u16, u16)) -> bool {
    Family::from_ids(ids.0, ids.1).is_some_and(|f| f.hardware().trigger_motors)
}

/// Which WGI pad (index into `pads`) plays each connected slot's rumble.
/// `previous` is the last match by [`WgiProbe::key`].
///
/// INVARIANT (#222, #284): rumble follows the device that plays the slot. A
/// slot gets a WGI pad only when the evidence names exactly one (ids agree,
/// and the previous match, the same held buttons, or being the only
/// candidate left); one WGI pad never plays two slots; anything uncertain
/// keeps XInput's grip motors. A previous match is dropped only when another
/// pad holds exactly what the slot holds and it does not: XInput and WGI are
/// read a moment apart, so one differing sample mid-game must not detach (and
/// zero) a pad that is still the right one.
pub fn match_slots(
    slots: &[Option<SlotProbe>; PADS],
    pads: &[WgiProbe],
    previous: &[Option<String>; PADS],
) -> Matching {
    let mut out = Matching::default();
    let mut taken = vec![false; pads.len()];
    let fits = |slot: &SlotProbe, pad: &WgiProbe| {
        has_trigger_motors(pad.ids) && slot.ids.is_none_or(|ids| ids == pad.ids)
    };
    // Disagreeing non-rest fingerprints prove two devices differ.
    let contradicts = |slot: &SlotProbe, pad: &WgiProbe| {
        slot.fingerprint != 0 && pad.fingerprint != 0 && slot.fingerprint != pad.fingerprint
    };
    // Another pad holding exactly what the slot holds, while `pad` does not.
    let elsewhere = |slot: &SlotProbe, pad: usize| {
        slot.fingerprint != 0
            && pads[pad].fingerprint != slot.fingerprint
            && pads.iter().enumerate().any(|(q, other)| {
                q != pad && other.fingerprint == slot.fingerprint && fits(slot, other)
            })
    };
    // 1. The same held buttons, when they single out one pair: positive
    //    evidence, so it goes first (it also moves pads that swapped slots).
    for (s, slot) in slots.iter().enumerate() {
        let Some(slot) = slot else { continue };
        if slot.fingerprint == 0 {
            continue;
        }
        let same: Vec<usize> = (0..pads.len())
            .filter(|&i| fits(slot, &pads[i]) && pads[i].fingerprint == slot.fingerprint)
            .collect();
        let rivals = slots.iter().enumerate().any(|(o, other)| {
            o != s && other.is_some_and(|other| other.fingerprint == slot.fingerprint)
        });
        if let [i] = same[..]
            && !rivals
            && !taken[i]
        {
            out.pads[s] = Some(i);
            taken[i] = true;
        }
    }
    // 2. Keep a previous match that still fits.
    for (s, slot) in slots.iter().enumerate() {
        let (Some(slot), Some(key)) = (slot, &previous[s]) else {
            continue;
        };
        if out.pads[s].is_some() {
            continue;
        }
        if let Some(i) = pads.iter().position(|p| &p.key == key)
            && !taken[i]
            && fits(slot, &pads[i])
            && !elsewhere(slot, i)
        {
            out.pads[s] = Some(i);
            taken[i] = true;
        }
    }
    // 3. The only candidate left, when no other open slot could take it.
    loop {
        let mut changed = false;
        for (s, slot) in slots.iter().enumerate() {
            let Some(slot) = slot else { continue };
            if out.pads[s].is_some() {
                continue;
            }
            let candidates: Vec<usize> = (0..pads.len())
                .filter(|&i| !taken[i] && fits(slot, &pads[i]) && !contradicts(slot, &pads[i]))
                .collect();
            let [i] = candidates[..] else { continue };
            let shared = slots.iter().enumerate().any(|(o, other)| {
                o != s && out.pads[o].is_none() && other.is_some_and(|other| fits(&other, &pads[i]))
            });
            if !shared {
                out.pads[s] = Some(i);
                taken[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    out.ambiguous = slots.iter().enumerate().any(|(s, slot)| {
        slot.is_some_and(|slot| {
            out.pads[s].is_none() && (0..pads.len()).any(|i| !taken[i] && fits(&slot, &pads[i]))
        })
    });
    out
}

/// Starts the matcher once, on native Windows only; under Wine it logs why
/// impulse triggers stay off and never touches `Windows.Gaming.Input`.
pub fn start() {
    #[cfg(windows)]
    host::start();
}

#[cfg(windows)]
pub(super) use host::outputs;

/// The Windows half: `Windows.Gaming.Input` calls, the matcher thread and
/// the per-slot writers.
#[cfg(windows)]
mod host {
    use std::sync::Once;
    use std::time::Duration;

    use windows::Gaming::Input::{
        Gamepad, GamepadButtons, GamepadReading, GamepadVibration, IGameController,
        RawGameController,
    };
    use windows::core::Interface;
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};

    use super::super::dualsense_output::{LightbarMode, Output, Protocol, ReportSink};
    use super::super::hidpad;
    use super::*;

    /// The slot outputs, by XInput slot.
    static OUTPUTS: [Output<WgiSink>; PADS] = [const { Output::new() }; PADS];

    /// Every slot's output, for the end of the process and crashes.
    pub(in crate::modules) fn outputs() -> &'static [Output<WgiSink>] {
        &OUTPUTS
    }

    /// The output of slot `slot`, for `gameinput`'s rumble.
    pub(in crate::modules) fn output(slot: usize) -> &'static Output<WgiSink> {
        &OUTPUTS[slot]
    }

    /// A gamepad's motors (`Gamepad` is agile: callable from any thread).
    pub(in crate::modules) struct WgiSink {
        pad: Gamepad,
    }

    impl ReportSink for WgiSink {
        fn write(&mut self, report: &[u8]) -> bool {
            let level = |i: usize| f64::from(report.get(i).copied().unwrap_or(0)) / 255.0;
            self.pad
                .SetVibration(GamepadVibration {
                    LeftMotor: level(0),
                    RightMotor: level(1),
                    LeftTrigger: level(2),
                    RightTrigger: level(3),
                })
                .is_ok()
        }
    }

    impl Drop for WgiSink {
        fn drop(&mut self) {
            // INVARIANT (#284): a pad that stops playing a slot stops
            // vibrating (`#222`'s rule for HID pads).
            let _ = self.pad.SetVibration(GamepadVibration::default());
        }
    }

    /// The shortest time between two vibration updates.
    const WRITE_INTERVAL: Duration = Duration::from_millis(4);

    fn start_writer(slot: usize) {
        static WRITERS: [Once; PADS] = [const { Once::new() }; PADS];
        super::super::quiet_controllers_on_panic();
        WRITERS[slot].call_once(|| {
            let _ = std::thread::Builder::new()
                .name(format!("wgi-out-{slot}"))
                .spawn(move || {
                    let out = &OUTPUTS[slot];
                    let mut seen = 0;
                    loop {
                        seen = out.wait(seen);
                        out.flush();
                        std::thread::sleep(WRITE_INTERVAL);
                    }
                });
        });
    }

    pub(super) fn start() {
        static START: Once = Once::new();
        START.call_once(|| {
            if !super::super::sdl_pads::readers(super::super::sdl_pads::backend()).wgi {
                // INVARIANT (#284, #296): never call Windows.Gaming.Input
                // under Wine or another input backend; the launcher shows why
                // (`Family::support`).
                tracing::info!(
                    platform = ?runtime_platform(),
                    "impulse triggers off here: no Windows.Gaming.Input; XInput plays the grip motors"
                );
                return;
            }
            let _ = std::thread::Builder::new()
                .name("wgi-triggers".into())
                .spawn(run);
        });
    }

    fn run() {
        let mut keys: [Option<String>; PADS] = Default::default();
        loop {
            let ambiguous = step(&mut keys);
            std::thread::sleep(if ambiguous {
                Duration::from_millis(100)
            } else {
                Duration::from_secs(2)
            });
        }
    }

    /// WGI's buttons as controls (the [`COMMON`] set).
    const BUTTONS: [(GamepadButtons, Control); 14] = [
        (GamepadButtons::A, Control::A),
        (GamepadButtons::B, Control::B),
        (GamepadButtons::X, Control::X),
        (GamepadButtons::Y, Control::Y),
        (GamepadButtons::View, Control::Back),
        (GamepadButtons::Menu, Control::Start),
        (GamepadButtons::LeftThumbstick, Control::LeftStick),
        (GamepadButtons::RightThumbstick, Control::RightStick),
        (GamepadButtons::LeftShoulder, Control::LeftShoulder),
        (GamepadButtons::RightShoulder, Control::RightShoulder),
        (GamepadButtons::DPadUp, Control::DpUp),
        (GamepadButtons::DPadDown, Control::DpDown),
        (GamepadButtons::DPadLeft, Control::DpLeft),
        (GamepadButtons::DPadRight, Control::DpRight),
    ];

    fn convert(reading: &GamepadReading) -> LogicalPad {
        let mut pad = LogicalPad {
            buttons: 0,
            axes: [
                reading.LeftThumbstickX as f32,
                reading.LeftThumbstickY as f32,
                reading.RightThumbstickX as f32,
                reading.RightThumbstickY as f32,
                reading.LeftTrigger as f32,
                reading.RightTrigger as f32,
            ],
        };
        for (button, control) in BUTTONS {
            if reading.Buttons.0 & button.0 != 0 {
                pad.press(control);
            }
        }
        pad
    }

    /// One pass: lists WGI pads and XInput slots, matches them, and moves
    /// each slot's output to its pad. Returns whether a match is ambiguous.
    fn step(keys: &mut [Option<String>; PADS]) -> bool {
        let mut pads = Vec::new();
        let mut objects = Vec::new();
        if let Ok(list) = Gamepad::Gamepads() {
            for i in 0..list.Size().unwrap_or(0) {
                let Ok(pad) = list.GetAt(i) else { continue };
                let Some(probe) = probe(&pad) else { continue };
                pads.push(probe);
                objects.push(pad);
            }
        }
        let slots: [Option<SlotProbe>; PADS] = std::array::from_fn(|slot| {
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                return None;
            }
            Some(SlotProbe {
                ids: hidpad::xinput_record(slot as u8).and_then(|r| r.ids),
                fingerprint: fingerprint(&super::super::gameinput::xinput_pad(&state.Gamepad)),
            })
        });
        let matching = match_slots(&slots, &pads, keys);
        for slot in 0..PADS {
            let key = matching.pads[slot].map(|i| pads[i].key.clone());
            if key == keys[slot] {
                // INVARIANT (#284): a refused `SetVibration` drops the
                // output's pad (`Output::flush`); the slot's rumble then goes
                // back to XInput's grip motors instead of nowhere. The pad
                // is routed again once it stops playing the slot and returns.
                if key.is_some()
                    && !OUTPUTS[slot].attached()
                    && ROUTED[slot].swap(false, Ordering::AcqRel)
                {
                    tracing::warn!(
                        slot,
                        "impulse triggers lost: Windows.Gaming.Input refused a write; XInput plays the slot"
                    );
                }
                continue;
            }
            ROUTED[slot].store(false, Ordering::Release);
            OUTPUTS[slot].detach();
            if let Some(i) = matching.pads[slot] {
                start_writer(slot);
                OUTPUTS[slot].attach(
                    WgiSink {
                        pad: objects[i].clone(),
                    },
                    Protocol::ImpulseTriggers,
                    4,
                    LightbarMode::Off,
                );
                ROUTED[slot].store(true, Ordering::Release);
                let (vendor, product) = pads[i].ids;
                tracing::info!(
                    slot,
                    vendor = format_args!("{vendor:#06x}"),
                    product = format_args!("{product:#06x}"),
                    "impulse triggers through Windows.Gaming.Input"
                );
            } else {
                tracing::info!(slot, "impulse triggers released; XInput plays the slot");
            }
            keys[slot] = key;
        }
        matching.ambiguous
    }

    fn probe(pad: &Gamepad) -> Option<WgiProbe> {
        let controller: IGameController = pad.cast().ok()?;
        let raw = RawGameController::FromGameController(&controller).ok()?;
        Some(WgiProbe {
            key: raw.NonRoamableId().ok()?.to_string(),
            ids: (raw.HardwareVendorId().ok()?, raw.HardwareProductId().ok()?),
            fingerprint: pad
                .GetCurrentReading()
                .map(|r| fingerprint(&convert(&r)))
                .unwrap_or(0),
        })
    }
}

#[cfg(windows)]
pub(super) use host::output;

#[cfg(test)]
mod tests {
    use super::*;

    const SERIES: (u16, u16) = (0x045e, 0x0b12);
    const ONE: (u16, u16) = (0x045e, 0x02ea);
    const X360: (u16, u16) = (0x045e, 0x028e);

    fn wgi(key: &str, ids: (u16, u16), fingerprint: u32) -> WgiProbe {
        WgiProbe {
            key: key.into(),
            ids,
            fingerprint,
        }
    }

    fn slot(ids: Option<(u16, u16)>, fingerprint: u32) -> Option<SlotProbe> {
        Some(SlotProbe { ids, fingerprint })
    }

    const NONE: [Option<String>; PADS] = [None, None, None, None];

    #[test]
    fn ids_pair_a_slot_with_its_pad() {
        // A Series pad in slot 1 and an Xbox 360 pad (no trigger motors) in slot 0.
        let slots = [slot(Some(X360), 0), slot(Some(SERIES), 0), None, None];
        let pads = [wgi("a", X360, 0), wgi("b", SERIES, 0)];
        let m = match_slots(&slots, &pads, &NONE);
        assert_eq!(m.pads, [None, Some(1), None, None]);
        assert!(!m.ambiguous);
        // Two different trigger pads: each by its ids.
        let slots = [slot(Some(ONE), 0), slot(Some(SERIES), 0), None, None];
        let pads = [wgi("b", SERIES, 0), wgi("a", ONE, 0)];
        assert_eq!(
            match_slots(&slots, &pads, &NONE).pads,
            [Some(1), Some(0), None, None]
        );
    }

    #[test]
    fn two_identical_pads_wait_for_held_buttons() {
        let slots = [slot(Some(SERIES), 0), slot(Some(SERIES), 0), None, None];
        let pads = [wgi("a", SERIES, 0), wgi("b", SERIES, 0)];
        let m = match_slots(&slots, &pads, &NONE);
        assert_eq!(m.pads, [None; PADS], "no guess");
        assert!(m.ambiguous);
        // The player in slot 1 holds A on pad "a": that settles both.
        let slots = [slot(Some(SERIES), 0), slot(Some(SERIES), 1), None, None];
        let pads = [wgi("a", SERIES, 1), wgi("b", SERIES, 0)];
        let m = match_slots(&slots, &pads, &NONE);
        assert_eq!(m.pads, [Some(1), Some(0), None, None]);
        assert!(!m.ambiguous);
        // Both at rest later: the previous match holds.
        let previous = [Some("b".to_owned()), Some("a".to_owned()), None, None];
        let slots = [slot(Some(SERIES), 0), slot(Some(SERIES), 0), None, None];
        let pads = [wgi("a", SERIES, 0), wgi("b", SERIES, 0)];
        assert_eq!(
            match_slots(&slots, &pads, &previous).pads,
            [Some(1), Some(0), None, None]
        );
        // The same buttons held on both slots prove nothing.
        let slots = [slot(Some(SERIES), 4), slot(Some(SERIES), 4), None, None];
        let pads = [wgi("a", SERIES, 4), wgi("b", SERIES, 0)];
        assert_eq!(match_slots(&slots, &pads, &NONE).pads, [None; PADS]);
    }

    #[test]
    fn a_previous_match_moves_only_on_positive_evidence() {
        let previous = [Some("a".to_owned()), None, None, None];
        // One sample a moment apart differs: still the same pad.
        let slots = [slot(Some(SERIES), 2), None, None, None];
        let pads = [wgi("a", SERIES, 8)];
        assert_eq!(
            match_slots(&slots, &pads, &previous).pads,
            [Some(0), None, None, None]
        );
        // The pads swapped slots: pad "b" holds what slot 0 holds.
        let previous = [Some("a".to_owned()), Some("b".to_owned()), None, None];
        let slots = [slot(Some(SERIES), 2), slot(Some(SERIES), 0), None, None];
        let pads = [wgi("a", SERIES, 0), wgi("b", SERIES, 2)];
        assert_eq!(
            match_slots(&slots, &pads, &previous).pads,
            [Some(1), Some(0), None, None]
        );
        // Unplugged: gone.
        let slots = [slot(Some(SERIES), 0), None, None, None];
        assert_eq!(match_slots(&slots, &[], &previous).pads, [None; PADS]);
    }

    #[test]
    fn without_slot_ids_only_a_sure_pair_matches() {
        // `XInputGetCapabilities` only: one slot, one trigger pad.
        let slots = [slot(None, 0), None, None, None];
        let pads = [wgi("a", X360, 0), wgi("b", SERIES, 0)];
        assert_eq!(
            match_slots(&slots, &pads, &NONE).pads,
            [Some(1), None, None, None]
        );
        // Two slots of unknown model and one Series pad: which slot plays
        // it is unknown until a button says so.
        let slots = [slot(None, 0), slot(None, 0), None, None];
        let m = match_slots(&slots, &pads, &NONE);
        assert_eq!(m.pads, [None; PADS]);
        assert!(m.ambiguous);
        let slots = [slot(None, 0), slot(None, 32), None, None];
        let pads = [wgi("a", X360, 0), wgi("b", SERIES, 32)];
        assert_eq!(
            match_slots(&slots, &pads, &NONE).pads,
            [None, Some(1), None, None]
        );
    }

    #[test]
    fn a_pad_never_plays_two_slots_and_no_motors_means_no_match() {
        let slots = [slot(Some(SERIES), 0), None, None, slot(Some(SERIES), 0)];
        let pads = [wgi("a", SERIES, 0)];
        let m = match_slots(&slots, &pads, &NONE);
        assert_eq!(m.pads.iter().flatten().count(), 0);
        let slots = [slot(Some(X360), 0), None, None, None];
        let m = match_slots(&slots, &[wgi("a", X360, 0)], &NONE);
        assert_eq!(m.pads, [None; PADS]);
        assert!(!m.ambiguous, "nothing to wait for");
    }

    #[test]
    fn fingerprints_compare_xinput_and_wgi_readings() {
        let mut pad = LogicalPad::default();
        assert_eq!(fingerprint(&pad), 0);
        pad.press(Control::A);
        pad.press(Control::DpLeft);
        assert_eq!(fingerprint(&pad), 1 | 1 << 12);
        // Guide and paddles are not in both APIs.
        pad.press(Control::Guide);
        pad.press(Control::Paddle1);
        assert_eq!(fingerprint(&pad), 1 | 1 << 12);
        pad.axes[Axis::RightTrigger.index()] = 0.9;
        pad.axes[Axis::LeftY.index()] = -0.8;
        assert_eq!(fingerprint(&pad), 1 | 1 << 12 | 1 << 17 | 1 << 18);
    }

    #[test]
    fn off_windows_the_runtime_is_wine_and_nothing_is_routed() {
        #[cfg(not(windows))]
        assert_eq!(runtime_platform(), Platform::Wine);
        assert!((0..PADS + 1).all(|s| !routed(s)));
    }
}

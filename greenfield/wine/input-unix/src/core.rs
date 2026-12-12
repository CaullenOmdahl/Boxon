//! The library's logic over any [`Sdl`]: start-up, the event -> pad-state mapping, output and
//! shutdown. Pure apart from the calls it makes on its [`Sdl`], so it is tested against a fake.
//!
//! Dataflow: [`Core::poll`] pumps SDL and applies every queued event ([`Core::apply`]) to the
//! open pads' [`PadRecord`]s, which the PE side copies out ([`input_abi::Poll`]). A pad is
//! opened on its `ADDED` event (SDL sends one per pad already present at `SDL_Init`, so start-up
//! and hot-plug are one path), snapshotted then and on `REMAPPED`, and closed on `REMOVED`.
//!
//! Rumble lasts until it is changed, as the title asks for it: each output is sent with a
//! [`RUMBLE_MS`] lease and every poll renews the lease of a pad still rumbling (SDL only moves
//! the expiry when the values are unchanged). Every nonzero rumble and trigger rumble SDL is
//! given carries that bounded lease; the stops (zero levels) carry none.
//!
//! The lease is **not** a stop guarantee. SDL checks rumble expiry only in
//! `SDL_UpdateJoysticks`, which runs inside `SDL_PumpEvents`, i.e. inside [`Core::poll`]. While
//! polls keep coming the lease is renewed anyway; when they stop (a stalled title thread, a
//! crash, a thread stuck inside SDL) nothing pumps SDL, so the lease never runs out and the pad
//! keeps the last rumble. What stops a pad is the stop path: [`Core::quiet`] through `op::QUIET`
//! / `op::SHUTDOWN` (never waiting on a lock, `crate::Library`), and the PE side's reset of a
//! slot's output when its pad changes.
//!
//! Threading: one `Core` lives behind the library's mutex (`crate::State`); nothing here locks.

use input_abi::{
    CAP_PLAYER_LED, CAP_RGB_LED, CAP_TRIGGER_RUMBLE, MAX_PADS, OUT_LED, OUT_PLAYER, OUT_RUMBLE,
    OUT_TRIGGERS, PS5_RELEASE_EFFECT, PadRecord, Poll, ST_NO_DEVICE, ST_OK, kind, put_str,
};

use crate::sdl::{PadInfo, Sdl, SdlEvent};

/// How long one rumble command lasts unless renewed by a poll, counted only while SDL is pumped
/// (module docs: a stalled poll does not let it run out).
///
/// INVARIANT (#296): every nonzero `SDL_RumbleGamepad` / `SDL_RumbleGamepadTriggers` the library
/// makes carries this bounded duration, never 0 (SDL's "until changed").
pub const RUMBLE_MS: u32 = 1000;

/// Hints set before `SDL_Init`.
///
/// INVARIANT (#296): SDL never installs signal handlers in a Wine process (Wine owns SIGINT /
/// SIGTERM; SDL's would turn them into an `SDL_EVENT_QUIT` nobody reads), and pads are read
/// whether or not a window of ours has focus, as XInput reads them. Steam Input's
/// `SDL_GAMECONTROLLER_IGNORE_DEVICES` is left to SDL, which reads it from the environment
/// like `boxon_core::controller::host::SteamIgnore`: a pad Steam presents stays Steam's.
pub const HINTS: [(&str, &str); 2] = [
    ("SDL_NO_SIGNAL_HANDLERS", "1"),
    ("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1"),
];

/// What a pad is wanted to do (renewed while nonzero).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rumble {
    low: u16,
    high: u16,
    left: u16,
    right: u16,
}

struct Pad {
    record: PadRecord,
    rumble: Rumble,
}

/// How start-up went.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Started {
    pub sdl_version: u32,
    /// Which SDL3 loaded, from where ([`Sdl::origin`]).
    pub sdl_from: String,
    pub mappings_added: u32,
    pub mappings_failed: u32,
}

/// The running library: SDL and its open pads, in connection order.
pub struct Core<S> {
    sdl: S,
    pads: Vec<Pad>,
    generation: u32,
}

/// `PadInfo` -> the record the PE side reads.
fn record(id: u32, info: &PadInfo) -> PadRecord {
    let mut record = PadRecord {
        id,
        vendor: info.vendor,
        product: info.product,
        buttons: info.buttons,
        axes: info.axes,
        caps: info.caps,
        kind: info.kind,
        connection: info.connection,
        ..PadRecord::EMPTY
    };
    put_str(&mut record.name, &info.name);
    record
}

impl<S: Sdl> Core<S> {
    /// Sets [`HINTS`], starts SDL's gamepad subsystem and adds the user's mapping `lines`
    /// (blank lines and `#` comments skipped). `Err` carries SDL's message.
    pub fn start(mut sdl: S, lines: &str) -> Result<(Core<S>, Started), String> {
        for (name, value) in HINTS {
            sdl.set_hint(name, value);
        }
        let sdl_version = sdl.init()?;
        let mut started = Started {
            sdl_version,
            sdl_from: sdl.origin(),
            ..Started::default()
        };
        // After `SDL_Init`: SDL keeps its mapping list in the gamepad subsystem. A pad already
        // present is opened at the first poll, so it is opened with these lines in place.
        for line in lines
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            if sdl.add_mapping(line) {
                started.mappings_added += 1;
            } else {
                started.mappings_failed += 1;
            }
        }
        Ok((
            Core {
                sdl,
                pads: Vec::new(),
                generation: 0,
            },
            started,
        ))
    }

    fn pad(&mut self, id: u32) -> Option<&mut Pad> {
        self.pads.iter_mut().find(|p| p.record.id == id)
    }

    /// One SDL event onto the pads' state.
    pub fn apply(&mut self, event: SdlEvent) {
        match event {
            SdlEvent::Added(id) => {
                // SDL never reuses an id while it runs; an ADDED for an open pad is a repeat.
                if self.pad(id).is_some() || self.pads.len() >= MAX_PADS {
                    return;
                }
                if let Some(info) = self.sdl.open(id) {
                    self.pads.push(Pad {
                        record: record(id, &info),
                        rumble: Rumble::default(),
                    });
                    self.generation = self.generation.wrapping_add(1);
                }
            }
            SdlEvent::Removed(id) => {
                if let Some(at) = self.pads.iter().position(|p| p.record.id == id) {
                    self.pads.remove(at);
                    self.sdl.close(id);
                    self.generation = self.generation.wrapping_add(1);
                }
            }
            SdlEvent::Remapped(id) => {
                if let Some((buttons, axes)) = self.sdl.snapshot(id)
                    && let Some(pad) = self.pad(id)
                {
                    pad.record.buttons = buttons;
                    pad.record.axes = axes;
                }
            }
            SdlEvent::Button { id, button, down } => {
                if let Some(pad) = self.pad(id)
                    && button < 32
                {
                    let bit = 1u32 << button;
                    if down {
                        pad.record.buttons |= bit;
                    } else {
                        pad.record.buttons &= !bit;
                    }
                }
            }
            SdlEvent::Axis { id, axis, value } => {
                if let Some(pad) = self.pad(id)
                    && let Some(slot) = pad.record.axes.get_mut(usize::from(axis))
                {
                    *slot = value;
                }
            }
            SdlEvent::Other => {}
        }
    }

    /// Pumps SDL, applies every queued event, renews running rumble, and reports the pads.
    pub fn poll(&mut self, out: &mut Poll) {
        self.sdl.pump();
        while let Some(event) = self.sdl.poll_event() {
            self.apply(event);
        }
        for pad in &self.pads {
            let (id, r, caps) = (pad.record.id, pad.rumble, pad.record.caps);
            if r.low != 0 || r.high != 0 {
                self.sdl.rumble(id, r.low, r.high, RUMBLE_MS);
            }
            if caps & CAP_TRIGGER_RUMBLE != 0 && (r.left != 0 || r.right != 0) {
                self.sdl.rumble_triggers(id, r.left, r.right, RUMBLE_MS);
            }
        }
        out.generation = self.generation;
        out.count = self.pads.len() as u32;
        out.pads = [PadRecord::EMPTY; MAX_PADS];
        for (slot, pad) in out.pads.iter_mut().zip(&self.pads) {
            *slot = pad.record;
        }
    }

    /// Applies an output; returns `(status, applied OUT_* bits)`. A part the pad cannot play
    /// (no trigger motors, no RGB or player LEDs) is not sent and not reported applied.
    pub fn output(&mut self, o: &input_abi::Output) -> (i32, u32) {
        let Some(pad) = self.pads.iter_mut().find(|p| p.record.id == o.id) else {
            return (ST_NO_DEVICE, 0);
        };
        let (id, caps) = (o.id, pad.record.caps);
        let mut applied = 0;
        if o.flags & OUT_RUMBLE != 0 {
            pad.rumble.low = o.low;
            pad.rumble.high = o.high;
            if self.sdl.rumble(id, o.low, o.high, RUMBLE_MS) {
                applied |= OUT_RUMBLE;
            }
        }
        if o.flags & OUT_TRIGGERS != 0 && caps & CAP_TRIGGER_RUMBLE != 0 {
            pad.rumble.left = o.left_trigger;
            pad.rumble.right = o.right_trigger;
            if self
                .sdl
                .rumble_triggers(id, o.left_trigger, o.right_trigger, RUMBLE_MS)
            {
                applied |= OUT_TRIGGERS;
            }
        }
        if o.flags & OUT_LED != 0 && caps & CAP_RGB_LED != 0 && self.sdl.set_led(id, o.rgb) {
            applied |= OUT_LED;
        }
        if o.flags & OUT_PLAYER != 0
            && caps & CAP_PLAYER_LED != 0
            && self.sdl.set_player(id, i32::from(o.player) - 1)
        {
            applied |= OUT_PLAYER;
        }
        (ST_OK, applied)
    }

    /// Sends a raw effect packet; `false` when SDL refused it.
    pub fn effect(&mut self, id: u32, data: &[u8]) -> Result<bool, i32> {
        if self.pad(id).is_none() {
            return Err(ST_NO_DEVICE);
        }
        Ok(self.sdl.send_effect(id, data))
    }

    /// Stops every motor and releases DualSense triggers (lights stay).
    ///
    /// INVARIANT (#222, #296): no pad keeps vibrating or keeps a stiff trigger after the
    /// process stops wanting it; `SDL_RumbleGamepad(0, 0)` does not release a DualSense trigger
    /// effect, so those get [`PS5_RELEASE_EFFECT`] too.
    pub fn quiet(&mut self) {
        for pad in &mut self.pads {
            let id = pad.record.id;
            pad.rumble = Rumble::default();
            self.sdl.rumble(id, 0, 0, 0);
            if pad.record.caps & CAP_TRIGGER_RUMBLE != 0 {
                self.sdl.rumble_triggers(id, 0, 0, 0);
            }
            if pad.record.kind == kind::PS5 {
                self.sdl.send_effect(id, &PS5_RELEASE_EFFECT);
            }
        }
    }

    /// [`Core::quiet`], then turns every pad's lightbar and player LEDs off, closes every pad
    /// and quits SDL.
    ///
    /// INVARIANT (#296): the lights go off here, under the bounded `op::SHUTDOWN`, not in a
    /// final `op::OUTPUT` from the PE side's output engine, which would wait on the library's
    /// lock at the end of the process (`boxon-hle` `sdl_pads::Pads::shutdown`).
    pub fn shutdown(mut self) {
        self.quiet();
        for pad in std::mem::take(&mut self.pads) {
            let (id, caps) = (pad.record.id, pad.record.caps);
            if caps & CAP_RGB_LED != 0 {
                self.sdl.set_led(id, [0; 3]);
            }
            if caps & CAP_PLAYER_LED != 0 {
                self.sdl.set_player(id, -1);
            }
            self.sdl.close(id);
        }
        self.sdl.quit();
    }

    #[cfg(test)]
    pub(crate) fn sdl_mut(&mut self) -> &mut S {
        &mut self.sdl
    }
}

#[cfg(test)]
pub(crate) mod fake {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::mpsc::{Receiver, Sender};
    use std::sync::{Arc, Mutex};

    use super::*;

    /// One call the fake saw.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Call {
        Hint(String, String),
        Init,
        Mapping(String),
        Open(u32),
        Close(u32),
        Rumble(u32, u16, u16, u32),
        Triggers(u32, u16, u16, u32),
        Led(u32, [u8; 3]),
        Player(u32, i32),
        Effect(u32, Vec<u8>),
        Quit,
    }

    /// The calls a fake made; a clone outlives the fake (and a `Core` that consumed it).
    #[derive(Clone, Default)]
    pub struct Log(Arc<Mutex<Vec<Call>>>);

    impl Log {
        fn push(&self, call: Call) {
            self.0.lock().unwrap().push(call);
        }
        pub fn calls(&self) -> Vec<Call> {
            self.0.lock().unwrap().clone()
        }
        pub fn clear(&self) {
            self.0.lock().unwrap().clear();
        }
    }

    /// SDL without devices: pads are what the test plugs in, events what it queues.
    #[derive(Default)]
    pub struct FakeSdl {
        pub log: Log,
        pub events: VecDeque<SdlEvent>,
        /// Pads SDL would open, by id.
        pub present: BTreeMap<u32, PadInfo>,
        pub init_error: Option<String>,
        /// Mapping lines SDL refuses (contain this text).
        pub bad_mapping: Option<String>,
        /// `SDL_SendGamepadEffect` fails (a pad read without SDL's HIDAPI driver).
        pub refuse_effects: bool,
        /// `SDL_PumpEvents` says it entered on the sender and stays inside until the receiver
        /// gets a message: a call stuck inside SDL while it holds the library's lock.
        pub pump_gate: Option<(Sender<()>, Receiver<()>)>,
    }

    impl FakeSdl {
        pub fn plug(&mut self, id: u32, info: PadInfo) {
            self.present.insert(id, info);
            self.events.push_back(SdlEvent::Added(id));
        }

        pub fn unplug(&mut self, id: u32) {
            self.present.remove(&id);
            self.events.push_back(SdlEvent::Removed(id));
        }
    }

    impl Sdl for FakeSdl {
        fn origin(&self) -> String {
            "bundled: /opt/boxon/libSDL3.so.0".into()
        }
        fn set_hint(&mut self, name: &str, value: &str) {
            self.log.push(Call::Hint(name.into(), value.into()));
        }
        fn init(&mut self) -> Result<u32, String> {
            self.log.push(Call::Init);
            match &self.init_error {
                Some(e) => Err(e.clone()),
                None => Ok(3_004_022),
            }
        }
        fn add_mapping(&mut self, line: &str) -> bool {
            self.log.push(Call::Mapping(line.into()));
            !self.bad_mapping.as_ref().is_some_and(|b| line.contains(b))
        }
        fn pump(&mut self) {
            if let Some((entered, release)) = &self.pump_gate {
                let _ = entered.send(());
                let _ = release.recv();
            }
        }
        fn poll_event(&mut self) -> Option<SdlEvent> {
            self.events.pop_front()
        }
        fn open(&mut self, id: u32) -> Option<PadInfo> {
            self.log.push(Call::Open(id));
            self.present.get(&id).cloned()
        }
        fn snapshot(&mut self, id: u32) -> Option<(u32, [i16; 6])> {
            self.present.get(&id).map(|p| (p.buttons, p.axes))
        }
        fn close(&mut self, id: u32) {
            self.log.push(Call::Close(id));
        }
        fn rumble(&mut self, id: u32, low: u16, high: u16, ms: u32) -> bool {
            self.log.push(Call::Rumble(id, low, high, ms));
            true
        }
        fn rumble_triggers(&mut self, id: u32, left: u16, right: u16, ms: u32) -> bool {
            self.log.push(Call::Triggers(id, left, right, ms));
            true
        }
        fn set_led(&mut self, id: u32, rgb: [u8; 3]) -> bool {
            self.log.push(Call::Led(id, rgb));
            true
        }
        fn set_player(&mut self, id: u32, index: i32) -> bool {
            self.log.push(Call::Player(id, index));
            true
        }
        fn send_effect(&mut self, id: u32, data: &[u8]) -> bool {
            self.log.push(Call::Effect(id, data.to_vec()));
            !self.refuse_effects
        }
        fn quit(&mut self) {
            self.log.push(Call::Quit);
        }
    }

    pub fn dualsense() -> PadInfo {
        PadInfo {
            vendor: 0x054c,
            product: 0x0ce6,
            name: "DualSense Wireless Controller".into(),
            kind: kind::PS5,
            connection: input_abi::CONNECTION_WIRELESS,
            caps: input_abi::CAP_RUMBLE | CAP_RGB_LED | CAP_PLAYER_LED,
            buttons: 0,
            axes: [0; 6],
        }
    }

    pub fn xbox_series() -> PadInfo {
        PadInfo {
            vendor: 0x045e,
            product: 0x0b13,
            name: "Xbox Series X Controller".into(),
            kind: kind::XBOXONE,
            connection: input_abi::CONNECTION_WIRED,
            caps: input_abi::CAP_RUMBLE | CAP_TRIGGER_RUMBLE,
            buttons: 1 << input_abi::button::SOUTH,
            axes: [0, 0, 0, 0, 0, 32767],
        }
    }
}

#[cfg(test)]
mod tests {
    use input_abi::{Output, button};

    use super::fake::{Call, FakeSdl, Log, dualsense, xbox_series};
    use super::*;

    fn started(sdl: FakeSdl) -> (Core<FakeSdl>, Log) {
        let log = sdl.log.clone();
        (Core::start(sdl, "").unwrap().0, log)
    }

    fn poll(core: &mut Core<FakeSdl>) -> Poll {
        let mut out = Poll::new();
        core.poll(&mut out);
        out
    }

    #[test]
    fn start_sets_the_hints_before_init_and_adds_user_lines() {
        let sdl = FakeSdl {
            bad_mapping: Some("broken".into()),
            ..FakeSdl::default()
        };
        let log = sdl.log.clone();
        let lines = "# comment\n\n030000004c050000e60c000000000000,Pad,a:b0,platform:Linux,\n broken line \n";
        let (_core, started) = Core::start(sdl, lines).unwrap();
        assert_eq!(
            started,
            Started {
                sdl_version: 3_004_022,
                sdl_from: "bundled: /opt/boxon/libSDL3.so.0".into(),
                mappings_added: 1,
                mappings_failed: 1
            }
        );
        let calls = log.calls();
        assert_eq!(
            calls[0],
            Call::Hint("SDL_NO_SIGNAL_HANDLERS".into(), "1".into())
        );
        let init = calls.iter().position(|c| *c == Call::Init).unwrap();
        assert!(
            calls[..init].iter().all(|c| matches!(c, Call::Hint(..))),
            "every hint goes in before SDL_Init: {calls:?}"
        );
        assert!(matches!(&calls[init + 1], Call::Mapping(l) if l.starts_with("0300")));

        let failing = FakeSdl {
            init_error: Some("No such device".into()),
            ..FakeSdl::default()
        };
        assert_eq!(
            Core::start(failing, "").err().as_deref(),
            Some("No such device")
        );
    }

    #[test]
    fn events_map_onto_pad_state_and_hot_plug() {
        let mut sdl = FakeSdl::default();
        sdl.plug(7, xbox_series());
        let (mut core, log) = started(sdl);

        // ADDED at start-up opens the pad with its state at that moment.
        let out = poll(&mut core);
        assert_eq!((out.count, out.generation), (1, 1));
        let pad = out.pads[0];
        assert_eq!((pad.id, pad.vendor, pad.product), (7, 0x045e, 0x0b13));
        assert!(pad.held(button::SOUTH));
        assert_eq!(pad.axes[5], 32767);
        assert_eq!(input_abi::get_str(&pad.name), "Xbox Series X Controller");

        // Buttons and axes follow their events; another pad's events do not touch it.
        for event in [
            SdlEvent::Button {
                id: 7,
                button: button::SOUTH,
                down: false,
            },
            SdlEvent::Button {
                id: 7,
                button: button::MISC1,
                down: true,
            },
            SdlEvent::Button {
                id: 7,
                button: button::LEFT_PADDLE2,
                down: true,
            },
            SdlEvent::Axis {
                id: 7,
                axis: 1,
                value: -32768,
            },
            SdlEvent::Axis {
                id: 7,
                axis: 9,
                value: 5,
            },
            SdlEvent::Button {
                id: 99,
                button: button::NORTH,
                down: true,
            },
            SdlEvent::Other,
        ] {
            core.sdl_mut().events.push_back(event);
        }
        let pad = poll(&mut core).pads[0];
        assert!(!pad.held(button::SOUTH) && !pad.held(button::NORTH));
        assert!(pad.held(button::MISC1) && pad.held(button::LEFT_PADDLE2));
        assert_eq!(pad.axes, [0, -32768, 0, 0, 0, 32767]);

        // Hot-plug: a second pad joins after the first, then the first leaves.
        core.sdl_mut().plug(9, dualsense());
        let out = poll(&mut core);
        assert_eq!((out.count, out.generation), (2, 2));
        assert_eq!(out.pads[1].id, 9);
        core.sdl_mut().unplug(7);
        let out = poll(&mut core);
        assert_eq!((out.count, out.generation), (1, 3));
        assert_eq!(out.pads[0].id, 9);
        assert_eq!(out.pads[1], PadRecord::EMPTY);
        assert!(log.calls().contains(&Call::Close(7)));

        // A repeated ADDED opens nothing twice; a pad that does not open is not listed.
        core.sdl_mut().events.push_back(SdlEvent::Added(9));
        core.sdl_mut().events.push_back(SdlEvent::Added(42));
        let out = poll(&mut core);
        assert_eq!((out.count, out.generation), (1, 3));
        assert_eq!(
            log.calls().iter().filter(|c| **c == Call::Open(9)).count(),
            1
        );
    }

    #[test]
    fn a_remap_resnapshots_the_pad() {
        let mut sdl = FakeSdl::default();
        sdl.plug(3, dualsense());
        let (mut core, _) = started(sdl);
        poll(&mut core);
        core.sdl_mut().present.get_mut(&3).unwrap().buttons = 1 << button::EAST;
        core.sdl_mut().events.push_back(SdlEvent::Remapped(3));
        assert!(poll(&mut core).pads[0].held(button::EAST));
    }

    #[test]
    fn outputs_go_only_where_the_pad_can_play_them() {
        let mut sdl = FakeSdl::default();
        sdl.plug(7, xbox_series());
        sdl.plug(9, dualsense());
        let (mut core, log) = started(sdl);
        poll(&mut core);
        log.clear();

        let all = OUT_RUMBLE | OUT_TRIGGERS | OUT_LED | OUT_PLAYER;
        let mut o = Output::new(7);
        (o.flags, o.low, o.high, o.left_trigger, o.right_trigger) = (all, 100, 200, 300, 400);
        o.rgb = [1, 2, 3];
        o.player = 2;
        // The Xbox pad has trigger motors, no lights.
        assert_eq!(core.output(&o), (ST_OK, OUT_RUMBLE | OUT_TRIGGERS));
        // The DualSense (as SDL reports it) has lights, no trigger motors.
        o.id = 9;
        assert_eq!(core.output(&o), (ST_OK, OUT_RUMBLE | OUT_LED | OUT_PLAYER));
        assert_eq!(
            log.calls(),
            vec![
                Call::Rumble(7, 100, 200, RUMBLE_MS),
                Call::Triggers(7, 300, 400, RUMBLE_MS),
                Call::Rumble(9, 100, 200, RUMBLE_MS),
                Call::Led(9, [1, 2, 3]),
                Call::Player(9, 1),
            ]
        );
        o.id = 1;
        assert_eq!(core.output(&o), (ST_NO_DEVICE, 0));
        assert_eq!(core.effect(1, &[1]), Err(ST_NO_DEVICE));
        assert_eq!(core.effect(9, &[1, 2]), Ok(true));

        // Running rumble is renewed at every poll, and only while nonzero.
        log.clear();
        poll(&mut core);
        assert_eq!(
            log.calls(),
            vec![
                Call::Rumble(7, 100, 200, RUMBLE_MS),
                Call::Triggers(7, 300, 400, RUMBLE_MS),
                Call::Rumble(9, 100, 200, RUMBLE_MS),
            ]
        );
        let mut stop = Output::new(7);
        stop.flags = OUT_RUMBLE | OUT_TRIGGERS;
        core.output(&stop);
        stop.id = 9;
        core.output(&stop);
        log.clear();
        poll(&mut core);
        assert!(log.calls().is_empty(), "{:?}", log.calls());
        // Player 0 clears the index.
        let mut off = Output::new(9);
        (off.flags, off.player) = (OUT_PLAYER, 0);
        core.output(&off);
        assert_eq!(log.calls().last(), Some(&Call::Player(9, -1)));
    }

    /// INVARIANT (#296) P6: every nonzero rumble SDL is given (output, renewal at a poll, the
    /// trigger motors) has the bounded [`RUMBLE_MS`] lease; only the stops have none.
    #[test]
    fn every_rumble_is_bounded() {
        let mut sdl = FakeSdl::default();
        sdl.plug(7, xbox_series());
        sdl.plug(9, dualsense());
        let (mut core, log) = started(sdl);
        poll(&mut core);
        for (id, low, high, left, right) in [(7, 1, 0, 0, 2), (9, 0, 3, 4, 0), (7, 0, 0, 0, 0)] {
            let mut o = Output::new(id);
            (o.flags, o.low, o.high) = (OUT_RUMBLE | OUT_TRIGGERS, low, high);
            (o.left_trigger, o.right_trigger) = (left, right);
            core.output(&o);
            poll(&mut core);
        }
        core.quiet();
        let calls = log.calls();
        let mut nonzero = 0;
        for call in &calls {
            if let Call::Rumble(_, a, b, ms) | Call::Triggers(_, a, b, ms) = *call
                && (a != 0 || b != 0)
            {
                nonzero += 1;
                assert_eq!(ms, RUMBLE_MS, "{call:?}");
            }
        }
        assert!(nonzero >= 4, "{calls:?}");
    }

    /// P10: an Xbox pad SDL reports without trigger rumble (USB through `xpad`) gets no
    /// `SDL_RumbleGamepadTriggers`, and the trigger part is not reported applied; the record
    /// carries the missing cap so the PE side folds the cues into the grips.
    #[test]
    fn a_pad_without_trigger_rumble_on_its_connection_gets_none() {
        let mut usb = xbox_series();
        usb.caps = input_abi::CAP_RUMBLE;
        let mut sdl = FakeSdl::default();
        sdl.plug(7, usb);
        let (mut core, log) = started(sdl);
        let out = poll(&mut core);
        assert_eq!(out.pads[0].caps & CAP_TRIGGER_RUMBLE, 0);
        log.clear();
        let mut o = Output::new(7);
        (o.flags, o.high, o.right_trigger) = (OUT_RUMBLE | OUT_TRIGGERS, 5, 6);
        assert_eq!(core.output(&o), (ST_OK, OUT_RUMBLE));
        poll(&mut core);
        assert!(
            log.calls().iter().all(|c| !matches!(c, Call::Triggers(..))),
            "{:?}",
            log.calls()
        );
    }

    #[test]
    fn quiet_and_shutdown_stop_motors_release_triggers_and_quit() {
        let mut sdl = FakeSdl::default();
        sdl.plug(7, xbox_series());
        sdl.plug(9, dualsense());
        let (mut core, log) = started(sdl);
        poll(&mut core);
        let mut o = Output::new(7);
        (o.flags, o.low, o.left_trigger) = (OUT_RUMBLE | OUT_TRIGGERS, 9, 9);
        core.output(&o);
        log.clear();
        core.quiet();
        let quiet = vec![
            Call::Rumble(7, 0, 0, 0),
            Call::Triggers(7, 0, 0, 0),
            Call::Rumble(9, 0, 0, 0),
            Call::Effect(9, PS5_RELEASE_EFFECT.to_vec()),
        ];
        assert_eq!(log.calls(), quiet);
        // Nothing is renewed after quiet.
        log.clear();
        poll(&mut core);
        assert!(log.calls().is_empty());

        core.shutdown();
        let mut expected = quiet;
        // The lights go off with the pads that have them (the DualSense here).
        expected.extend([
            Call::Close(7),
            Call::Led(9, [0; 3]),
            Call::Player(9, -1),
            Call::Close(9),
            Call::Quit,
        ]);
        assert_eq!(log.calls(), expected);
    }
}

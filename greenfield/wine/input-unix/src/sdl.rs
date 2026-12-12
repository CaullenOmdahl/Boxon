//! The seam between the library's logic ([`crate::core`]) and SDL3.
//!
//! [`Sdl`] is every SDL call the library makes, by pad id instead of by `SDL_Gamepad *`. The
//! real implementation is [`crate::dl::DlSdl`] (`dlopen` of the first SDL3 found); tests drive
//! [`crate::core::Core`] with a fake that never opens a device.
//!
//! [`decode_event`] reads the few `SDL_Event` members the library uses from the union's bytes,
//! at the offsets of SDL3's public headers (`SDL_events.h`, stable across 3.x).

/// One SDL event the library acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdlEvent {
    /// `SDL_EVENT_GAMEPAD_ADDED`: also sent once per pad already present at `SDL_Init`.
    Added(u32),
    /// `SDL_EVENT_GAMEPAD_REMOVED`.
    Removed(u32),
    /// `SDL_EVENT_GAMEPAD_REMAPPED`: its mapping changed (a user line was added).
    Remapped(u32),
    /// `SDL_EVENT_GAMEPAD_BUTTON_DOWN` / `_UP`.
    Button { id: u32, button: u8, down: bool },
    /// `SDL_EVENT_GAMEPAD_AXIS_MOTION`.
    Axis { id: u32, axis: u8, value: i16 },
    /// Anything else (joystick-level twins, sensors, touchpad fingers, ...).
    Other,
}

/// `SDL_EventType` values (`SDL_events.h`).
pub const EVENT_GAMEPAD_AXIS_MOTION: u32 = 0x650;
pub const EVENT_GAMEPAD_BUTTON_DOWN: u32 = 0x651;
pub const EVENT_GAMEPAD_BUTTON_UP: u32 = 0x652;
pub const EVENT_GAMEPAD_ADDED: u32 = 0x653;
pub const EVENT_GAMEPAD_REMOVED: u32 = 0x654;
pub const EVENT_GAMEPAD_REMAPPED: u32 = 0x655;

/// `sizeof(SDL_Event)`.
pub const EVENT_SIZE: usize = 128;

/// Decodes an `SDL_Event`'s bytes. Every gamepad event starts `type` (u32 @0), `reserved`
/// (u32 @4), `timestamp` (u64 @8), `which` (u32 @16); a button event has `button` (u8 @20) and
/// `down` (bool @21), an axis event `axis` (u8 @20) and `value` (i16 @24).
pub fn decode_event(raw: &[u8; EVENT_SIZE]) -> SdlEvent {
    let u32_at = |at: usize| u32::from_ne_bytes(raw[at..at + 4].try_into().expect("4 bytes"));
    let which = u32_at(16);
    match u32_at(0) {
        EVENT_GAMEPAD_ADDED => SdlEvent::Added(which),
        EVENT_GAMEPAD_REMOVED => SdlEvent::Removed(which),
        EVENT_GAMEPAD_REMAPPED => SdlEvent::Remapped(which),
        kind @ (EVENT_GAMEPAD_BUTTON_DOWN | EVENT_GAMEPAD_BUTTON_UP) => SdlEvent::Button {
            id: which,
            button: raw[20],
            // `down` is authoritative; the type says the same.
            down: raw[21] != 0 && kind == EVENT_GAMEPAD_BUTTON_DOWN,
        },
        EVENT_GAMEPAD_AXIS_MOTION => SdlEvent::Axis {
            id: which,
            axis: raw[20],
            value: i16::from_ne_bytes([raw[24], raw[25]]),
        },
        _ => SdlEvent::Other,
    }
}

/// What SDL says about a pad when it is opened.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PadInfo {
    pub vendor: u16,
    pub product: u16,
    pub name: String,
    /// `SDL_GamepadType`.
    pub kind: u8,
    /// `input_abi::CONNECTION_*`.
    pub connection: u8,
    /// `input_abi::CAP_*`.
    pub caps: u32,
    /// The state at opening: bit per held button, and the six axes.
    pub buttons: u32,
    pub axes: [i16; 6],
}

/// Every SDL3 call the library makes. Ids are SDL joystick instance ids.
pub trait Sdl {
    /// Which SDL3 this is and where it was loaded from (`crate::dl` search order), for the log.
    fn origin(&self) -> String;
    /// `SDL_SetHint` (before [`Sdl::init`]).
    fn set_hint(&mut self, name: &str, value: &str);
    /// `SDL_Init(SDL_INIT_GAMEPAD)`; `Ok(SDL_GetVersion())`, or SDL's error.
    fn init(&mut self) -> Result<u32, String>;
    /// `SDL_AddGamepadMapping`: whether SDL took the line.
    fn add_mapping(&mut self, line: &str) -> bool;
    /// `SDL_PumpEvents` (updates every pad and queues events).
    fn pump(&mut self);
    /// `SDL_PollEvent`, decoded.
    fn poll_event(&mut self) -> Option<SdlEvent>;
    /// `SDL_OpenGamepad` and what it reports; `None` when it does not open.
    fn open(&mut self, id: u32) -> Option<PadInfo>;
    /// The held buttons and axes of an open pad now.
    fn snapshot(&mut self, id: u32) -> Option<(u32, [i16; 6])>;
    /// `SDL_CloseGamepad`.
    fn close(&mut self, id: u32);
    /// `SDL_RumbleGamepad`.
    fn rumble(&mut self, id: u32, low: u16, high: u16, ms: u32) -> bool;
    /// `SDL_RumbleGamepadTriggers`.
    fn rumble_triggers(&mut self, id: u32, left: u16, right: u16, ms: u32) -> bool;
    /// `SDL_SetGamepadLED`.
    fn set_led(&mut self, id: u32, rgb: [u8; 3]) -> bool;
    /// `SDL_SetGamepadPlayerIndex` (-1 clears it).
    fn set_player(&mut self, id: u32, index: i32) -> bool;
    /// `SDL_SendGamepadEffect`.
    fn send_effect(&mut self, id: u32, data: &[u8]) -> bool;
    /// `SDL_Quit`.
    fn quit(&mut self);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: u32, which: u32) -> [u8; EVENT_SIZE] {
        let mut raw = [0u8; EVENT_SIZE];
        raw[..4].copy_from_slice(&kind.to_ne_bytes());
        raw[8..16].copy_from_slice(&123_456_789u64.to_ne_bytes());
        raw[16..20].copy_from_slice(&which.to_ne_bytes());
        raw
    }

    #[test]
    fn gamepad_events_decode_at_sdl3s_offsets() {
        assert_eq!(decode_event(&event(0x653, 9)), SdlEvent::Added(9));
        assert_eq!(decode_event(&event(0x654, 9)), SdlEvent::Removed(9));
        assert_eq!(decode_event(&event(0x655, 9)), SdlEvent::Remapped(9));

        let mut down = event(0x651, 4);
        down[20] = 15; // MISC1
        down[21] = 1;
        assert_eq!(
            decode_event(&down),
            SdlEvent::Button {
                id: 4,
                button: 15,
                down: true
            }
        );
        let mut up = event(0x652, 4);
        up[20] = 15;
        assert_eq!(
            decode_event(&up),
            SdlEvent::Button {
                id: 4,
                button: 15,
                down: false
            }
        );

        let mut axis = event(0x650, 4);
        axis[20] = 1;
        axis[24..26].copy_from_slice(&(-32768i16).to_ne_bytes());
        assert_eq!(
            decode_event(&axis),
            SdlEvent::Axis {
                id: 4,
                axis: 1,
                value: -32768
            }
        );
        // The joystick-level twin (SDL_EVENT_JOYSTICK_BUTTON_DOWN, 0x603) is not ours.
        assert_eq!(decode_event(&event(0x603, 4)), SdlEvent::Other);
    }
}

//! The unix-call ABI of Boxon's native input library (`#296`): one definition for both sides.
//!
//! * **PE side:** `boxon-hle` `modules::sdl_pads` (a Windows process, native or under Wine)
//!   fills these structs and calls the library through ntdll's `__wine_unix_call_dispatcher`
//!   (`boxon-gpu-vk` `unixgate`, the same gate `vkback` uses).
//! * **Unix side:** `input-unix` (`libboxon_input_unix.so`, exports `__wine_unix_call_funcs`)
//!   reads them, drives SDL3, and writes the results back.
//!
//! Every call takes a pointer to one struct that starts with a [`Header`]. The library checks
//! the header's [`MAGIC`], [`ABI_VERSION`] and the struct's size before it reads anything else,
//! and refuses a mismatch ([`STATUS_REVISION_MISMATCH`], header status [`ST_VERSION`]).
//! [`op::HELLO`]'s struct ([`Hello`]) is frozen for every version, so the PE side can always learn
//! the library's version and refuse it too.
//!
//! All structs are `#[repr(C)]`, made of integers and byte arrays only, with no implicit padding
//! (checked at compile time below), so any byte pattern is a valid value and [`Wire`] can copy
//! them to and from bytes. Pointers inside a struct ([`Init::mappings_ptr`]) are PE-process
//! addresses, valid for the call only: Wine's unix side shares the address space.
//!
//! Button, axis and gamepad-type values are SDL3's own enum values (`SDL_GamepadButton`,
//! `SDL_GamepadAxis`, `SDL_GamepadType`), which SDL keeps stable across 3.x.
//!
//! Threading: values only.

/// Bumped on any change to a struct, an op or a constant's meaning (2: [`op::EFFECT`] reports
/// [`ST_REFUSED`] when SDL refuses the packet; 3: [`op::QUIET`] leaves a stop request when the
/// library is busy and [`op::SHUTDOWN`] waits a bounded time, and [`Init::sdl_from`] says which
/// SDL3 loaded).
pub const ABI_VERSION: u32 = 3;
/// `BXIN`, little endian.
pub const MAGIC: u32 = u32::from_le_bytes(*b"BXIN");

/// Pads the library reports at once.
pub const MAX_PADS: usize = 8;
/// Bytes of a pad name, NUL padded.
pub const NAME_LEN: usize = 64;
/// Bytes of an error message, NUL padded.
pub const ERROR_LEN: usize = 128;
/// Bytes of a library path, NUL padded.
pub const PATH_LEN: usize = 256;
/// Largest effect packet ([`Effect`]); a DualSense effect block is 47 bytes.
pub const EFFECT_LEN: usize = 64;

/// The library's call codes (its own space: not `greenfield/wine/codes.rs`, which is vkback's).
pub mod op {
    /// Version check; answers [`Hello`](super::Hello) whatever the version (its layout never changes).
    pub const HELLO: u32 = 0;
    /// Loads SDL3, sets the hints and starts its gamepad subsystem ([`Init`](super::Init)).
    pub const INIT: u32 = 1;
    /// Pumps SDL's events and reports every open pad ([`Poll`](super::Poll)).
    pub const POLL: u32 = 2;
    /// Rumble, trigger rumble, lightbar and player LEDs of one pad ([`Output`](super::Output)).
    pub const OUTPUT: u32 = 3;
    /// A raw effect packet for one pad (`SDL_SendGamepadEffect`, [`Effect`](super::Effect)).
    pub const EFFECT: u32 = 4;
    /// Stops every motor, turns the lights off, closes the pads and quits SDL; later calls
    /// report [`ST_NOT_READY`](super::ST_NOT_READY). Waits a bounded time for the library's lock:
    /// when it is still held, the call leaves a stop request (as [`QUIET`]) and reports
    /// [`ST_BUSY`](super::ST_BUSY).
    pub const SHUTDOWN: u32 = 5;
    /// Stops every motor now without waiting for a lock (a crash or a panic); not final. When the
    /// library is busy it leaves a stop request that the call holding the lock carries out
    /// before it returns (or the next call does), and reports [`ST_BUSY`](super::ST_BUSY).
    pub const QUIET: u32 = 6;
    /// Entries in the library's call table. Wine does not bounds-check a call code.
    pub const COUNT: u32 = 7;
}

/// What an entry returns (NTSTATUS): the call was read and handled; see [`Header::status`].
pub const STATUS_SUCCESS: i32 = 0;
/// A null argument pointer or a bad magic.
pub const STATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;
/// The struct's version or size is not this library's.
pub const STATUS_REVISION_MISMATCH: i32 = 0xC000_0059_u32 as i32;

/// [`Header::status`] values.
pub const ST_OK: i32 = 0;
/// Version or size mismatch: nothing past the header was read.
pub const ST_VERSION: i32 = 1;
/// [`op::INIT`] has not succeeded, or [`op::SHUTDOWN`] ran.
pub const ST_NOT_READY: i32 = 2;
/// No SDL3 loads (`BOXON_SDL3_LIB`, the bundled copy, the system's), or it lacks a function the
/// library calls ([`Init::error`] names every attempt).
pub const ST_NO_SDL: i32 = 3;
/// `SDL_Init` failed ([`Init::error`] says why).
pub const ST_SDL_FAILED: i32 = 4;
/// No open pad has that id.
pub const ST_NO_DEVICE: i32 = 5;
/// An effect longer than [`EFFECT_LEN`].
pub const ST_BAD_ARGS: i32 = 6;
/// [`op::QUIET`] (or [`op::SHUTDOWN`], after its bounded wait) found the library busy: it left a
/// stop request for the call holding the lock instead of waiting.
pub const ST_BUSY: i32 = 7;
/// The library panicked inside the call; the call did nothing.
pub const ST_PANIC: i32 = 8;
/// SDL refused the call: [`op::EFFECT`] on a pad SDL reads without its HIDAPI driver (no hidraw
/// access), which takes no effect packets. The PE side falls back to [`op::OUTPUT`].
pub const ST_REFUSED: i32 = 9;

/// `SDL_GamepadButton` values: bit `1 << n` of [`PadRecord::buttons`].
pub mod button {
    pub const SOUTH: u8 = 0;
    pub const EAST: u8 = 1;
    pub const WEST: u8 = 2;
    pub const NORTH: u8 = 3;
    pub const BACK: u8 = 4;
    pub const GUIDE: u8 = 5;
    pub const START: u8 = 6;
    pub const LEFT_STICK: u8 = 7;
    pub const RIGHT_STICK: u8 = 8;
    pub const LEFT_SHOULDER: u8 = 9;
    pub const RIGHT_SHOULDER: u8 = 10;
    pub const DPAD_UP: u8 = 11;
    pub const DPAD_DOWN: u8 = 12;
    pub const DPAD_LEFT: u8 = 13;
    pub const DPAD_RIGHT: u8 = 14;
    /// Xbox Series share, DualSense microphone, Switch capture.
    pub const MISC1: u8 = 15;
    /// Upper paddle under the right hand (Xbox Elite P1, DualSense Edge right back button).
    pub const RIGHT_PADDLE1: u8 = 16;
    pub const LEFT_PADDLE1: u8 = 17;
    pub const RIGHT_PADDLE2: u8 = 18;
    pub const LEFT_PADDLE2: u8 = 19;
    pub const TOUCHPAD: u8 = 20;
    pub const MISC2: u8 = 21;
    pub const MISC6: u8 = 25;
    /// `SDL_GAMEPAD_BUTTON_COUNT`.
    pub const COUNT: u8 = 26;
}

/// `SDL_GamepadAxis` values: index into [`PadRecord::axes`].
pub mod axis {
    pub const LEFT_X: u8 = 0;
    pub const LEFT_Y: u8 = 1;
    pub const RIGHT_X: u8 = 2;
    pub const RIGHT_Y: u8 = 3;
    pub const LEFT_TRIGGER: u8 = 4;
    pub const RIGHT_TRIGGER: u8 = 5;
    /// `SDL_GAMEPAD_AXIS_COUNT`.
    pub const COUNT: u8 = 6;
}

/// `SDL_GamepadType` values the PE side tells apart ([`PadRecord::kind`]).
pub mod kind {
    pub const UNKNOWN: u8 = 0;
    pub const XBOX360: u8 = 2;
    pub const XBOXONE: u8 = 3;
    pub const PS3: u8 = 4;
    pub const PS4: u8 = 5;
    /// Takes DualSense effect blocks through [`super::op::EFFECT`].
    pub const PS5: u8 = 6;
}

/// [`PadRecord::connection`]: `SDL_JoystickConnectionState`.
pub const CONNECTION_UNKNOWN: u8 = 0;
pub const CONNECTION_WIRED: u8 = 1;
pub const CONNECTION_WIRELESS: u8 = 2;

/// [`PadRecord::caps`]: what SDL says the pad takes (`SDL_PROP_GAMEPAD_CAP_*`).
pub const CAP_RUMBLE: u32 = 1 << 0;
pub const CAP_TRIGGER_RUMBLE: u32 = 1 << 1;
pub const CAP_RGB_LED: u32 = 1 << 2;
pub const CAP_PLAYER_LED: u32 = 1 << 3;

/// [`Output::flags`] / [`Output::applied`]: which parts of an output to apply / were accepted.
pub const OUT_RUMBLE: u32 = 1 << 0;
pub const OUT_TRIGGERS: u32 = 1 << 1;
pub const OUT_LED: u32 = 1 << 2;
pub const OUT_PLAYER: u32 = 1 << 3;

/// Bytes of a DualSense effect block (SDL's `DS5EffectsState_t`, the common part of the
/// DualSense output report that `boxon-hle` `dualsense_output` builds).
pub const PS5_EFFECT_LEN: usize = 47;

/// A DualSense effect block that stops both grip motors and releases both adaptive triggers
/// (enable bits `0x0f`: compatible vibration, haptics select, right and left trigger; trigger
/// mode `0x05` = off at bytes 10 and 21), leaving the lights alone. The library sends it to
/// every [`kind::PS5`] pad at [`op::SHUTDOWN`] / [`op::QUIET`], because `SDL_RumbleGamepad(0, 0)`
/// does not release trigger resistance.
///
/// INVARIANT (#222, #296): equal to `dualsense_output`'s all-off report without its light flags
/// (`sdl_pads::tests` checks it), so a crash never leaves a trigger stiff.
pub const PS5_RELEASE_EFFECT: [u8; PS5_EFFECT_LEN] = {
    let mut block = [0u8; PS5_EFFECT_LEN];
    block[0] = 0x0f;
    block[10] = 0x05;
    block[21] = 0x05;
    block
};

/// The first 16 bytes of every call's struct. Frozen across versions.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Header {
    pub magic: u32,
    pub version: u32,
    /// `size_of` the whole struct, as the PE side built it.
    pub size: u32,
    /// Written by the library: one of the `ST_*` values.
    pub status: i32,
}

impl Header {
    /// A header for a struct of type `T` at this ABI version.
    pub const fn new<T>() -> Header {
        Header {
            magic: MAGIC,
            version: ABI_VERSION,
            size: size_of::<T>() as u32,
            status: ST_OK,
        }
    }

    /// The library's check before it reads a `T`: `Err(NTSTATUS)` on a bad magic, version or
    /// size.
    ///
    /// INVARIANT (#296): a struct from another ABI version is never read past its header;
    /// both sides refuse a version mismatch instead of guessing a layout.
    pub fn check<T>(&self) -> Result<(), i32> {
        if self.magic != MAGIC {
            Err(STATUS_INVALID_PARAMETER)
        } else if self.version != ABI_VERSION || self.size != size_of::<T>() as u32 {
            Err(STATUS_REVISION_MISMATCH)
        } else {
            Ok(())
        }
    }
}

/// [`op::HELLO`]. Frozen layout: the PE side reads `unix_version` whatever the version.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hello {
    pub header: Header,
    /// Out: the library's [`ABI_VERSION`].
    pub unix_version: u32,
    /// Out: entries in the library's call table ([`op::COUNT`]).
    pub op_count: u32,
}

/// [`op::INIT`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Init {
    pub header: Header,
    /// User mapping lines (`SDL_GameControllerDB` format, newline separated, UTF-8) for
    /// `SDL_AddGamepadMapping`, or 0. A PE address, read during the call only.
    pub mappings_ptr: u64,
    pub mappings_len: u32,
    /// Out: `SDL_GetVersion()`.
    pub sdl_version: u32,
    /// Out: lines SDL took, and lines it refused.
    pub mappings_added: u32,
    pub mappings_failed: u32,
    /// Out: why it failed (NUL padded UTF-8), on [`ST_NO_SDL`] / [`ST_SDL_FAILED`].
    pub error: [u8; ERROR_LEN],
    /// Out: which SDL3 loaded and its file (`BOXON_SDL3_LIB`, `bundled` next to the library, or
    /// `system`), NUL padded UTF-8, on [`ST_OK`].
    pub sdl_from: [u8; PATH_LEN],
}

/// One open pad, as [`op::POLL`] reports it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadRecord {
    /// SDL's joystick instance id: never 0, never reused while SDL runs.
    pub id: u32,
    pub vendor: u16,
    pub product: u16,
    /// Bit `1 << b` per held [`button`] `b`.
    pub buttons: u32,
    /// [`axis`] order, SDL ranges: sticks -32768..=32767 with Y **down** positive, triggers
    /// 0..=32767.
    pub axes: [i16; 6],
    /// `CAP_*` bits.
    pub caps: u32,
    /// [`kind`] (`SDL_GamepadType`).
    pub kind: u8,
    /// `CONNECTION_*`.
    pub connection: u8,
    pub reserved: [u8; 2],
    /// `SDL_GetGamepadName`, NUL padded UTF-8.
    pub name: [u8; NAME_LEN],
}

/// [`op::POLL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Poll {
    pub header: Header,
    /// Out: bumped on every pad added or removed.
    pub generation: u32,
    /// Out: valid entries in `pads`, in the order they connected.
    pub count: u32,
    pub pads: [PadRecord; MAX_PADS],
}

/// [`op::OUTPUT`]: levels are SDL's `0..=0xFFFF`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Output {
    pub header: Header,
    pub id: u32,
    /// `OUT_*`: which of the fields below to apply.
    pub flags: u32,
    pub low: u16,
    pub high: u16,
    pub left_trigger: u16,
    pub right_trigger: u16,
    pub rgb: [u8; 3],
    /// Player 1 to 4, 0 for off.
    pub player: u8,
    /// Out: the `OUT_*` parts SDL accepted (a part the pad cannot play is left out).
    pub applied: u32,
}

/// [`op::EFFECT`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Effect {
    pub header: Header,
    pub id: u32,
    pub len: u32,
    pub data: [u8; EFFECT_LEN],
}

/// [`op::SHUTDOWN`] and [`op::QUIET`]: the header only.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bare {
    pub header: Header,
}

// No implicit padding anywhere: the sizes are the sums of the fields, so [`Wire`] never reads
// an uninitialised byte.
const _: () = {
    assert!(size_of::<Header>() == 16);
    assert!(size_of::<Hello>() == 16 + 8);
    assert!(size_of::<Init>() == 16 + 8 + 4 * 4 + ERROR_LEN + PATH_LEN);
    assert!(size_of::<PadRecord>() == 4 + 2 + 2 + 4 + 12 + 4 + 1 + 1 + 2 + NAME_LEN);
    assert!(size_of::<Poll>() == 16 + 8 + MAX_PADS * size_of::<PadRecord>());
    assert!(size_of::<Output>() == 16 + 4 + 4 + 8 + 3 + 1 + 4);
    assert!(size_of::<Effect>() == 16 + 8 + EFFECT_LEN);
    assert!(size_of::<Bare>() == 16);
    assert!(std::mem::offset_of!(Init, mappings_ptr) == 16);
    assert!(std::mem::offset_of!(Poll, pads) == 24);
    assert!(std::mem::offset_of!(PadRecord, name) == 32);
    assert!(std::mem::offset_of!(Output, applied) == 36);
};

/// A call struct: plain data with no padding, so it round-trips through bytes.
///
/// # Safety
/// Implementors are `#[repr(C)]`, made of integers and integer arrays only, with no padding.
pub unsafe trait Wire: Copy {
    /// The struct's bytes.
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; size_of::<Self>()];
        // SAFETY: `Self` has no padding (trait contract), so all its bytes are initialised.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (self as *const Self).cast::<u8>(),
                out.as_mut_ptr(),
                out.len(),
            )
        };
        out
    }

    /// A struct from exactly `size_of::<Self>()` bytes.
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        (bytes.len() == size_of::<Self>()).then(|| {
            // SAFETY: the length matches and every byte pattern is a valid `Self` (trait contract).
            unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<Self>()) }
        })
    }
}

// SAFETY: each is `#[repr(C)]`, integers and integer arrays only, padding-free (asserted above).
unsafe impl Wire for Header {}
// SAFETY: as above.
unsafe impl Wire for Hello {}
// SAFETY: as above.
unsafe impl Wire for Init {}
// SAFETY: as above.
unsafe impl Wire for PadRecord {}
// SAFETY: as above.
unsafe impl Wire for Poll {}
// SAFETY: as above.
unsafe impl Wire for Output {}
// SAFETY: as above.
unsafe impl Wire for Effect {}
// SAFETY: as above.
unsafe impl Wire for Bare {}

impl Hello {
    pub fn new() -> Hello {
        Hello {
            header: Header::new::<Hello>(),
            unix_version: 0,
            op_count: 0,
        }
    }
}

impl Default for Hello {
    fn default() -> Self {
        Hello::new()
    }
}

impl Init {
    /// An init call passing `mappings` (which must outlive the call).
    pub fn new(mappings: &[u8]) -> Init {
        Init {
            header: Header::new::<Init>(),
            mappings_ptr: if mappings.is_empty() {
                0
            } else {
                mappings.as_ptr() as u64
            },
            mappings_len: mappings.len() as u32,
            sdl_version: 0,
            mappings_added: 0,
            mappings_failed: 0,
            error: [0; ERROR_LEN],
            sdl_from: [0; PATH_LEN],
        }
    }
}

impl PadRecord {
    pub const EMPTY: PadRecord = PadRecord {
        id: 0,
        vendor: 0,
        product: 0,
        buttons: 0,
        axes: [0; 6],
        caps: 0,
        kind: kind::UNKNOWN,
        connection: CONNECTION_UNKNOWN,
        reserved: [0; 2],
        name: [0; NAME_LEN],
    };

    /// Whether button `b` ([`button`]) is held.
    pub fn held(&self, b: u8) -> bool {
        b < 32 && self.buttons & (1 << b) != 0
    }
}

impl Default for PadRecord {
    fn default() -> Self {
        PadRecord::EMPTY
    }
}

impl Poll {
    pub fn new() -> Poll {
        Poll {
            header: Header::new::<Poll>(),
            generation: 0,
            count: 0,
            pads: [PadRecord::EMPTY; MAX_PADS],
        }
    }

    /// The valid entries.
    pub fn pads(&self) -> &[PadRecord] {
        &self.pads[..(self.count as usize).min(MAX_PADS)]
    }
}

impl Default for Poll {
    fn default() -> Self {
        Poll::new()
    }
}

impl Output {
    pub fn new(id: u32) -> Output {
        Output {
            header: Header::new::<Output>(),
            id,
            ..Output::default()
        }
    }
}

impl Effect {
    /// An effect packet for pad `id`; `None` when `data` is longer than [`EFFECT_LEN`].
    pub fn new(id: u32, data: &[u8]) -> Option<Effect> {
        let mut effect = Effect {
            header: Header::new::<Effect>(),
            id,
            len: data.len() as u32,
            data: [0; EFFECT_LEN],
        };
        effect.data.get_mut(..data.len())?.copy_from_slice(data);
        Some(effect)
    }

    /// The packet's bytes; `None` when `len` is out of range.
    pub fn bytes(&self) -> Option<&[u8]> {
        self.data.get(..self.len as usize)
    }
}

impl Bare {
    pub fn new() -> Bare {
        Bare {
            header: Header::new::<Bare>(),
        }
    }
}

/// Writes `s` into `dst` NUL padded, cut at a character boundary so at least one NUL remains.
pub fn put_str(dst: &mut [u8], s: &str) {
    dst.fill(0);
    let mut end = s.len().min(dst.len().saturating_sub(1));
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    dst[..end].copy_from_slice(&s.as_bytes()[..end]);
}

/// The text before the first NUL (invalid UTF-8 is replaced).
pub fn get_str(src: &[u8]) -> String {
    let end = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    String::from_utf8_lossy(&src[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pad() -> PadRecord {
        let mut name = [0; NAME_LEN];
        put_str(&mut name, "DualSense Wireless Controller");
        PadRecord {
            id: 7,
            vendor: 0x054c,
            product: 0x0ce6,
            buttons: 1 << button::SOUTH | 1 << button::MISC1 | 1 << button::TOUCHPAD,
            axes: [-32768, 32767, 0, -1, 0, 32767],
            caps: CAP_RUMBLE | CAP_RGB_LED | CAP_PLAYER_LED,
            kind: kind::PS5,
            connection: CONNECTION_WIRELESS,
            reserved: [0; 2],
            name,
        }
    }

    #[test]
    fn every_struct_round_trips_through_bytes() {
        let mut poll = Poll::new();
        poll.generation = 3;
        poll.count = 1;
        poll.pads[0] = pad();
        let bytes = poll.to_bytes();
        assert_eq!(bytes.len(), size_of::<Poll>());
        assert_eq!(Poll::from_bytes(&bytes), Some(poll));
        assert_eq!(Poll::from_bytes(&bytes[1..]), None, "wrong length");

        let mappings = b"030000005e040000120b000000000000,Pad,a:b0,platform:Linux,";
        let init = Init::new(mappings);
        assert_eq!(Init::from_bytes(&init.to_bytes()), Some(init));
        assert_eq!(init.mappings_len as usize, mappings.len());

        let mut out = Output::new(7);
        out.flags = OUT_RUMBLE | OUT_TRIGGERS;
        (out.low, out.high, out.left_trigger, out.right_trigger) = (1, 2, 3, 0xffff);
        out.rgb = [0, 64, 255];
        out.player = 2;
        assert_eq!(Output::from_bytes(&out.to_bytes()), Some(out));

        let effect = Effect::new(7, &[0x0f; 47]).unwrap();
        let back = Effect::from_bytes(&effect.to_bytes()).unwrap();
        assert_eq!(back.bytes(), Some(&[0x0f; 47][..]));
        assert!(Effect::new(7, &[0; EFFECT_LEN + 1]).is_none());

        let hello = Hello {
            unix_version: 1,
            op_count: op::COUNT,
            ..Hello::new()
        };
        assert_eq!(Hello::from_bytes(&hello.to_bytes()), Some(hello));
        assert_eq!(Bare::from_bytes(&Bare::new().to_bytes()), Some(Bare::new()));
    }

    #[test]
    fn the_header_is_little_endian_and_frozen() {
        let bytes = Bare::new().to_bytes();
        assert_eq!(&bytes[..4], b"BXIN");
        assert_eq!(
            u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            ABI_VERSION
        );
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 16);
        // Hello's layout is what a PE side of any version reads.
        let hello = Hello {
            unix_version: 9,
            op_count: 4,
            ..Hello::new()
        };
        let bytes = hello.to_bytes();
        assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 9);
        assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), 4);
    }

    #[test]
    fn a_version_or_size_mismatch_is_refused() {
        assert_eq!(Header::new::<Poll>().check::<Poll>(), Ok(()));
        let older = Header {
            version: ABI_VERSION + 1,
            ..Header::new::<Poll>()
        };
        assert_eq!(older.check::<Poll>(), Err(STATUS_REVISION_MISMATCH));
        assert_eq!(
            Header::new::<Output>().check::<Poll>(),
            Err(STATUS_REVISION_MISMATCH),
            "a struct of another size"
        );
        let junk = Header {
            magic: 0,
            ..Header::new::<Poll>()
        };
        assert_eq!(junk.check::<Poll>(), Err(STATUS_INVALID_PARAMETER));
    }

    #[test]
    fn strings_are_cut_at_a_character_and_keep_a_nul() {
        let mut buf = [0xffu8; 6];
        put_str(&mut buf, "ab\u{e9}cd");
        assert_eq!(buf[5], 0);
        assert_eq!(get_str(&buf), "ab\u{e9}c");
        put_str(&mut buf, "\u{e9}\u{e9}\u{e9}");
        assert_eq!(get_str(&buf), "\u{e9}\u{e9}");
        assert_eq!(get_str(b"no nul"), "no nul");
        let p = pad();
        assert_eq!(get_str(&p.name), "DualSense Wireless Controller");
        assert!(p.held(button::MISC1) && !p.held(button::EAST) && !p.held(40));
    }
}

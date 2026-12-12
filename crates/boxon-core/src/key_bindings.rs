//! Keyboard bindings of the stand-in gamepad, by **physical scancode** (`#274`).
//!
//! While no gamepad is connected the keyboard drives one stand-in pad (see
//! `boxon-hle`'s `gameinput`). Bindings used to be virtual-key codes, which
//! follow the *label* of a key: on AZERTY or QWERTZ the keys under the left
//! hand's WASD cluster are labelled differently, so the default movement
//! landed on the wrong keys and two actions could collide. A scancode names
//! the *position* of a key and is the same on every layout, so a binding made
//! by scancode moves the same physical key everywhere.
//!
//! Ownership and dataflow:
//!
//! * This module is pure (no OS calls) and shared: the launcher
//!   (`apps/boxon-gui`) edits and persists [`Overrides`], exports them as
//!   [`Bindings::to_env_spec`] in `BOXON_KEY_BINDINGS`, and the HLE reads the
//!   same variable with [`Bindings::from_env_spec`]. Empty means the defaults
//!   below, so a CLI run and a launcher run start from identical bindings.
//! * [`Layout`] (`auto`, `qwerty`, `azerty`, `qwertz`) only names which keycap
//!   labels to show and how a legacy label-based binding (`vk:0x57`, `"W"`) is
//!   resolved to a position when an old config is migrated; it never changes
//!   which physical key triggers an action.
//! * Scancodes are Windows set-1 make codes; extended keys carry `0xE000`
//!   (`0xE048` is the up arrow). The browser's `KeyboardEvent.code` maps to
//!   them through [`from_dom_code`], so the rebinding UI captures positions.
//!
//! Threading: values only; nothing here is shared or locked.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A physical key: Windows set-1 scancode, `0xE0xx` when extended.
pub type Scancode = u16;

/// Most keys one action can have (the default `B` has two: Backspace and `O`).
pub const MAX_KEYS_PER_ACTION: usize = 2;

/// Host keyboard layout the user declares for labels and legacy migration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    /// Labels come from the host (the launcher asks the browser engine's
    /// keyboard layout map) and fall back to QWERTY.
    #[default]
    Auto,
    Qwerty,
    Azerty,
    Qwertz,
}

impl Layout {
    /// All values, in the order the launcher shows them.
    pub const ALL: [Layout; 4] = [Layout::Auto, Layout::Qwerty, Layout::Azerty, Layout::Qwertz];

    /// The persisted / displayed id.
    pub fn as_str(self) -> &'static str {
        match self {
            Layout::Auto => "auto",
            Layout::Qwerty => "qwerty",
            Layout::Azerty => "azerty",
            Layout::Qwertz => "qwertz",
        }
    }

    /// Parses an id, ignoring case; anything unknown is [`Layout::Auto`].
    pub fn parse(raw: &str) -> Layout {
        Layout::ALL
            .into_iter()
            .find(|l| l.as_str().eq_ignore_ascii_case(raw.trim()))
            .unwrap_or(Layout::Auto)
    }
}

/// One thing the stand-in pad can do. Ids are persisted; never rename one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Action {
    Menu,
    View,
    A,
    B,
    X,
    Y,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
    LeftShoulder,
    RightShoulder,
    LeftStickClick,
    RightStickClick,
    LeftTrigger,
    RightTrigger,
    LeftStickUp,
    LeftStickDown,
    LeftStickLeft,
    LeftStickRight,
    RightStickUp,
    RightStickDown,
    RightStickLeft,
    RightStickRight,
}

impl Action {
    /// Every action, in display order.
    pub const ALL: [Action; 24] = [
        Action::LeftStickUp,
        Action::LeftStickDown,
        Action::LeftStickLeft,
        Action::LeftStickRight,
        Action::RightStickUp,
        Action::RightStickDown,
        Action::RightStickLeft,
        Action::RightStickRight,
        Action::LeftStickClick,
        Action::RightStickClick,
        Action::A,
        Action::B,
        Action::X,
        Action::Y,
        Action::LeftShoulder,
        Action::RightShoulder,
        Action::LeftTrigger,
        Action::RightTrigger,
        Action::DpadUp,
        Action::DpadDown,
        Action::DpadLeft,
        Action::DpadRight,
        Action::Menu,
        Action::View,
    ];

    /// The persisted id (`left_stick_up`, `dpad_left`, `a`, ...).
    pub fn id(self) -> &'static str {
        match self {
            Action::Menu => "menu",
            Action::View => "view",
            Action::A => "a",
            Action::B => "b",
            Action::X => "x",
            Action::Y => "y",
            Action::DpadUp => "dpad_up",
            Action::DpadDown => "dpad_down",
            Action::DpadLeft => "dpad_left",
            Action::DpadRight => "dpad_right",
            Action::LeftShoulder => "left_shoulder",
            Action::RightShoulder => "right_shoulder",
            Action::LeftStickClick => "left_stick_click",
            Action::RightStickClick => "right_stick_click",
            Action::LeftTrigger => "left_trigger",
            Action::RightTrigger => "right_trigger",
            Action::LeftStickUp => "left_stick_up",
            Action::LeftStickDown => "left_stick_down",
            Action::LeftStickLeft => "left_stick_left",
            Action::LeftStickRight => "left_stick_right",
            Action::RightStickUp => "right_stick_up",
            Action::RightStickDown => "right_stick_down",
            Action::RightStickLeft => "right_stick_left",
            Action::RightStickRight => "right_stick_right",
        }
    }

    /// Looks an action up by its persisted id.
    pub fn from_id(id: &str) -> Option<Action> {
        Action::ALL.into_iter().find(|a| a.id() == id)
    }

    /// Human label for the launcher.
    pub fn label(self) -> &'static str {
        match self {
            Action::Menu => "Menu (Start)",
            Action::View => "View (Back)",
            Action::A => "A / Confirm",
            Action::B => "B / Back",
            Action::X => "X",
            Action::Y => "Y",
            Action::DpadUp => "D-pad up",
            Action::DpadDown => "D-pad down",
            Action::DpadLeft => "D-pad left",
            Action::DpadRight => "D-pad right",
            Action::LeftShoulder => "Left bumper",
            Action::RightShoulder => "Right bumper",
            Action::LeftStickClick => "Left stick click",
            Action::RightStickClick => "Right stick click",
            Action::LeftTrigger => "Left trigger",
            Action::RightTrigger => "Right trigger",
            Action::LeftStickUp => "Left stick up",
            Action::LeftStickDown => "Left stick down",
            Action::LeftStickLeft => "Left stick left",
            Action::LeftStickRight => "Left stick right",
            Action::RightStickUp => "Right stick up",
            Action::RightStickDown => "Right stick down",
            Action::RightStickLeft => "Right stick left",
            Action::RightStickRight => "Right stick right",
        }
    }

    /// Launcher section the action is listed under.
    pub fn group(self) -> &'static str {
        match self {
            Action::LeftStickUp
            | Action::LeftStickDown
            | Action::LeftStickLeft
            | Action::LeftStickRight
            | Action::LeftStickClick => "Left stick",
            Action::RightStickUp
            | Action::RightStickDown
            | Action::RightStickLeft
            | Action::RightStickRight
            | Action::RightStickClick => "Right stick",
            Action::A | Action::B | Action::X | Action::Y => "Face buttons",
            Action::LeftShoulder
            | Action::RightShoulder
            | Action::LeftTrigger
            | Action::RightTrigger => "Bumpers and triggers",
            Action::DpadUp | Action::DpadDown | Action::DpadLeft | Action::DpadRight => "D-pad",
            Action::Menu | Action::View => "System",
        }
    }

    /// Index in [`Action::ALL`]; also the bit an action holds in
    /// `controller::PadOutput::actions` (`#284`).
    pub fn index(self) -> usize {
        Action::ALL
            .iter()
            .position(|&a| a == self)
            .expect("every action is in ALL")
    }

    /// The default keys (QWERTY positions; the same positions on every layout).
    pub fn default_keys(self) -> &'static [Scancode] {
        match self {
            Action::Menu => &[sc::ESC],
            Action::View => &[sc::TAB],
            Action::A => &[sc::ENTER],
            Action::B => &[sc::BACKSPACE, sc::O],
            Action::X => &[sc::X],
            Action::Y => &[sc::Y],
            Action::DpadUp => &[sc::UP],
            Action::DpadDown => &[sc::DOWN],
            Action::DpadLeft => &[sc::LEFT],
            Action::DpadRight => &[sc::RIGHT],
            Action::LeftShoulder => &[sc::Q],
            Action::RightShoulder => &[sc::E],
            Action::LeftStickClick => &[sc::F],
            Action::RightStickClick => &[sc::H],
            Action::LeftTrigger => &[sc::Z],
            Action::RightTrigger => &[sc::C],
            Action::LeftStickUp => &[sc::W],
            Action::LeftStickDown => &[sc::S],
            Action::LeftStickLeft => &[sc::A],
            Action::LeftStickRight => &[sc::D],
            Action::RightStickUp => &[sc::I],
            Action::RightStickDown => &[sc::K],
            Action::RightStickLeft => &[sc::J],
            Action::RightStickRight => &[sc::L],
        }
    }
}

/// Named scancodes used by the defaults.
pub mod sc {
    use super::Scancode;
    pub const ESC: Scancode = 0x01;
    pub const BACKSPACE: Scancode = 0x0E;
    pub const TAB: Scancode = 0x0F;
    pub const Q: Scancode = 0x10;
    pub const W: Scancode = 0x11;
    pub const E: Scancode = 0x12;
    pub const Y: Scancode = 0x15;
    pub const I: Scancode = 0x17;
    pub const O: Scancode = 0x18;
    pub const ENTER: Scancode = 0x1C;
    pub const A: Scancode = 0x1E;
    pub const S: Scancode = 0x1F;
    pub const D: Scancode = 0x20;
    pub const F: Scancode = 0x21;
    pub const H: Scancode = 0x23;
    pub const J: Scancode = 0x24;
    pub const K: Scancode = 0x25;
    pub const L: Scancode = 0x26;
    pub const Z: Scancode = 0x2C;
    pub const X: Scancode = 0x2D;
    pub const C: Scancode = 0x2E;
    pub const SPACE: Scancode = 0x39;
    pub const UP: Scancode = 0xE048;
    pub const LEFT: Scancode = 0xE04B;
    pub const RIGHT: Scancode = 0xE04D;
    pub const DOWN: Scancode = 0xE050;
}

/// Keys the launcher can capture: scancode, `KeyboardEvent.code`, QWERTY label.
const KEYS: &[(Scancode, &str, &str)] = &[
    (0x01, "Escape", "Esc"),
    (0x02, "Digit1", "1"),
    (0x03, "Digit2", "2"),
    (0x04, "Digit3", "3"),
    (0x05, "Digit4", "4"),
    (0x06, "Digit5", "5"),
    (0x07, "Digit6", "6"),
    (0x08, "Digit7", "7"),
    (0x09, "Digit8", "8"),
    (0x0A, "Digit9", "9"),
    (0x0B, "Digit0", "0"),
    (0x0C, "Minus", "-"),
    (0x0D, "Equal", "="),
    (0x0E, "Backspace", "Backspace"),
    (0x0F, "Tab", "Tab"),
    (0x10, "KeyQ", "Q"),
    (0x11, "KeyW", "W"),
    (0x12, "KeyE", "E"),
    (0x13, "KeyR", "R"),
    (0x14, "KeyT", "T"),
    (0x15, "KeyY", "Y"),
    (0x16, "KeyU", "U"),
    (0x17, "KeyI", "I"),
    (0x18, "KeyO", "O"),
    (0x19, "KeyP", "P"),
    (0x1A, "BracketLeft", "["),
    (0x1B, "BracketRight", "]"),
    (0x1C, "Enter", "Enter"),
    (0x1D, "ControlLeft", "Left Ctrl"),
    (0x1E, "KeyA", "A"),
    (0x1F, "KeyS", "S"),
    (0x20, "KeyD", "D"),
    (0x21, "KeyF", "F"),
    (0x22, "KeyG", "G"),
    (0x23, "KeyH", "H"),
    (0x24, "KeyJ", "J"),
    (0x25, "KeyK", "K"),
    (0x26, "KeyL", "L"),
    (0x27, "Semicolon", ";"),
    (0x28, "Quote", "'"),
    (0x29, "Backquote", "`"),
    (0x2A, "ShiftLeft", "Left Shift"),
    (0x2B, "Backslash", "\\"),
    (0x2C, "KeyZ", "Z"),
    (0x2D, "KeyX", "X"),
    (0x2E, "KeyC", "C"),
    (0x2F, "KeyV", "V"),
    (0x30, "KeyB", "B"),
    (0x31, "KeyN", "N"),
    (0x32, "KeyM", "M"),
    (0x33, "Comma", ","),
    (0x34, "Period", "."),
    (0x35, "Slash", "/"),
    (0x36, "ShiftRight", "Right Shift"),
    (0x37, "NumpadMultiply", "Num *"),
    (0x38, "AltLeft", "Left Alt"),
    (0x39, "Space", "Space"),
    (0x3A, "CapsLock", "Caps Lock"),
    (0x3B, "F1", "F1"),
    (0x3C, "F2", "F2"),
    (0x3D, "F3", "F3"),
    (0x3E, "F4", "F4"),
    (0x3F, "F5", "F5"),
    (0x40, "F6", "F6"),
    (0x41, "F7", "F7"),
    (0x42, "F8", "F8"),
    (0x43, "F9", "F9"),
    (0x44, "F10", "F10"),
    (0x45, "NumLock", "Num Lock"),
    (0x46, "ScrollLock", "Scroll Lock"),
    (0x47, "Numpad7", "Num 7"),
    (0x48, "Numpad8", "Num 8"),
    (0x49, "Numpad9", "Num 9"),
    (0x4A, "NumpadSubtract", "Num -"),
    (0x4B, "Numpad4", "Num 4"),
    (0x4C, "Numpad5", "Num 5"),
    (0x4D, "Numpad6", "Num 6"),
    (0x4E, "NumpadAdd", "Num +"),
    (0x4F, "Numpad1", "Num 1"),
    (0x50, "Numpad2", "Num 2"),
    (0x51, "Numpad3", "Num 3"),
    (0x52, "Numpad0", "Num 0"),
    (0x53, "NumpadDecimal", "Num ."),
    (0x56, "IntlBackslash", "<"),
    (0x57, "F11", "F11"),
    (0x58, "F12", "F12"),
    (0xE01C, "NumpadEnter", "Num Enter"),
    (0xE01D, "ControlRight", "Right Ctrl"),
    (0xE035, "NumpadDivide", "Num /"),
    (0xE038, "AltRight", "Right Alt"),
    (0xE047, "Home", "Home"),
    (0xE048, "ArrowUp", "Up"),
    (0xE049, "PageUp", "Page Up"),
    (0xE04B, "ArrowLeft", "Left"),
    (0xE04D, "ArrowRight", "Right"),
    (0xE04F, "End", "End"),
    (0xE050, "ArrowDown", "Down"),
    (0xE051, "PageDown", "Page Down"),
    (0xE052, "Insert", "Insert"),
    (0xE053, "Delete", "Delete"),
];

/// The scancode of a browser `KeyboardEvent.code` (a physical position).
///
/// Numpad Enter captures as Enter: the host cannot tell the two apart (see
/// [`host_position`]), so a numpad Enter binding would never fire.
pub fn from_dom_code(code: &str) -> Option<Scancode> {
    KEYS.iter().find(|k| k.1 == code).map(|k| canonical(k.0))
}

/// The `KeyboardEvent.code` of a scancode, for looking up the host's label.
pub fn to_dom_code(scancode: Scancode) -> Option<&'static str> {
    KEYS.iter().find(|k| k.0 == scancode).map(|k| k.1)
}

/// F1-F12 drive the in-game overlay hotkeys, so no action may claim them.
pub fn is_reserved(scancode: Scancode) -> bool {
    matches!(scancode, 0x3B..=0x44 | 0x57 | 0x58)
}

const QWERTY_ROWS: [(Scancode, &str); 3] =
    [(0x10, "QWERTYUIOP"), (0x1E, "ASDFGHJKL"), (0x2C, "ZXCVBNM")];

/// The letter (or punctuation) printed on the key at `scancode` on `layout`.
///
/// Only the keys that differ between the layouts are special-cased; `None`
/// means "not a letter key" (use [`label`]).
fn letter(scancode: Scancode, layout: Layout) -> Option<char> {
    let qwerty = QWERTY_ROWS.iter().find_map(|&(first, row)| {
        let at = usize::from(scancode.checked_sub(first)?);
        row.chars().nth(at)
    });
    match (layout, scancode) {
        (Layout::Azerty, 0x10) => Some('A'),
        (Layout::Azerty, 0x11) => Some('Z'),
        (Layout::Azerty, 0x1E) => Some('Q'),
        (Layout::Azerty, 0x2C) => Some('W'),
        (Layout::Azerty, 0x27) => Some('M'),
        (Layout::Azerty, 0x32) => Some(','),
        (Layout::Qwertz, 0x15) => Some('Z'),
        (Layout::Qwertz, 0x2C) => Some('Y'),
        _ => qwerty,
    }
}

/// The keycap label of `scancode` on `layout` (`Auto` shows QWERTY).
///
/// The launcher prefers the host's own label when the browser engine offers
/// one; this is the fallback and what an explicit layout shows.
pub fn label(scancode: Scancode, layout: Layout) -> String {
    if let Some(c) = letter(scancode, layout) {
        return c.to_string();
    }
    KEYS.iter()
        .find(|k| k.0 == scancode)
        .map_or_else(|| format!("Key 0x{scancode:X}"), |k| k.2.to_owned())
}

/// The key a letter label names on `layout` (`W` on AZERTY is the key QWERTY
/// calls `Z`).
pub fn scancode_for_letter(ch: char, layout: Layout) -> Option<Scancode> {
    let ch = ch.to_ascii_uppercase();
    (0x10..=0x32).find(|&sc| letter(sc, layout) == Some(ch))
}

/// Resolves a legacy virtual-key binding to a position on `layout`.
///
/// Virtual keys follow the label, so a letter resolves through `layout`
/// (`Auto` = QWERTY, the only layout the old defaults were right for); the
/// non-letter keys the old table used are layout-independent.
pub fn legacy_vk_scancode(vk: u8, layout: Layout) -> Option<Scancode> {
    Some(match vk {
        b'A'..=b'Z' => return scancode_for_letter(char::from(vk), layout),
        b'1'..=b'9' => 0x02 + u16::from(vk - b'1'),
        b'0' => 0x0B,
        0x1B => sc::ESC,
        0x09 => sc::TAB,
        0x0D => sc::ENTER,
        0x08 => sc::BACKSPACE,
        0x20 => sc::SPACE,
        0x25 => sc::LEFT,
        0x26 => sc::UP,
        0x27 => sc::RIGHT,
        0x28 => sc::DOWN,
        _ => return None,
    })
}

/// The position a debug-script key (`BOXON_KEYS`) names: always QWERTY, so a
/// script behaves the same on every layout.
pub fn default_scancode_for_vk(vk: u8) -> Option<Scancode> {
    legacy_vk_scancode(vk, Layout::Qwerty)
}

/// Virtual keys that only an extended (`0xE0`-prefixed) key produces: the
/// navigation cluster, the arrows, numpad `/`, right Ctrl / Alt, the Windows
/// and menu keys.
const EXTENDED_VKS: [u8; 16] = [
    0x21, 0x22, 0x23, 0x24, // Page Up, Page Down, End, Home
    0x25, 0x26, 0x27, 0x28, // arrows
    0x2D, 0x2E, // Insert, Delete
    0x5B, 0x5C, 0x5D, // Windows keys, menu
    0x6F, // numpad /
    0xA3, 0xA5, // right Ctrl, right Alt
];

/// Virtual keys whose position is never extended, whatever a host adds:
/// Enter (the host's virtual key cannot tell numpad Enter apart), Num Lock,
/// numpad digits / `.` / Clear.
fn never_extended_vk(vk: u8) -> bool {
    matches!(vk, 0x0C | 0x0D | 0x60..=0x69 | 0x6E | 0x90)
}

/// The position of a held key a host reports as virtual key `vk` and scan code
/// `scan` (`MapVirtualKeyW(vk, MAPVK_VK_TO_VSC_EX)`), in this module's form.
///
/// Precondition: `scan` came from the virtual key (not from a raw keyboard
/// event). Postcondition: `Some` position comparable with [`Bindings`] keys.
///
/// INVARIANT (#274): Wine's `MapVirtualKeyEx` (winex11 and the win32u
/// default) drops the `0xE0` prefix except for right Ctrl / Alt, so the up
/// arrow comes back as `0x48`, the numpad 8 position. The virtual key says
/// which of the two it was, so the prefix is put back (or removed) here;
/// without this the default arrow-key D-pad never fires under Wine. A host that
/// reports no scan code (`0`) falls back to the QWERTY position of the virtual
/// key, the pre-`#274` match, rather than dropping the key.
pub fn host_position(vk: u8, scan: u32) -> Option<Scancode> {
    if scan == 0 {
        return default_scancode_for_vk(vk);
    }
    let scan = Scancode::try_from(scan).ok()?;
    let low = scan & 0xFF;
    Some(if EXTENDED_VKS.contains(&vk) {
        0xE000 | low
    } else if never_extended_vk(vk) {
        low
    } else {
        scan
    })
}

/// The one position the host can report for `scancode`: numpad Enter shares
/// Enter's virtual key, so the host only ever reports Enter for it.
fn canonical(scancode: Scancode) -> Scancode {
    match scancode {
        0xE01C => sc::ENTER,
        0xE045 => 0x45, // Num Lock, which some hosts mark extended
        other => other,
    }
}

/// One persisted key: a scancode, or a legacy label-based spelling to migrate.
///
/// Legacy spellings (`"vk:0x57"`, `"vk:87"`, `"W"`) come from configs written
/// before scancodes; [`Bindings::resolve`] turns them into scancodes and the
/// launcher writes plain scancodes back.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KeyEntry {
    Scancode(Scancode),
    Legacy(String),
}

/// Persisted differences from the defaults: action id -> its keys (an empty
/// list means "unbound"). An action that is absent has its default keys.
pub type Overrides = BTreeMap<String, Vec<KeyEntry>>;

/// Why a binding could not be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindError {
    /// F1-F12 belong to the overlay.
    Reserved(Scancode),
    /// Already used by `action`; call again with `replace` to take it over.
    Conflict { action: Action },
    /// More than [`MAX_KEYS_PER_ACTION`].
    BadSlot,
}

/// A key held by more than one action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conflict {
    pub scancode: Scancode,
    pub actions: Vec<Action>,
}

/// What reading overrides found worth telling the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Note {
    UnknownAction(String),
    UnresolvedKey {
        action: Action,
        entry: String,
    },
    ReservedKey {
        action: Action,
        scancode: Scancode,
    },
    TooManyKeys(Action),
    /// A hand-edited file bound one key twice; both actions still fire.
    Conflict(Conflict),
}

/// Resolved bindings plus anything the input needed repaired.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub bindings: Bindings,
    pub notes: Vec<Note>,
}

/// The keys of every action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bindings {
    keys: Vec<Vec<Scancode>>,
}

impl Default for Bindings {
    fn default() -> Self {
        Bindings {
            keys: Action::ALL
                .iter()
                .map(|a| a.default_keys().to_vec())
                .collect(),
        }
    }
}

impl Bindings {
    /// The keys bound to `action`, in slot order.
    pub fn keys(&self, action: Action) -> &[Scancode] {
        &self.keys[action.index()]
    }

    /// Whether `action` is held given the held scancodes.
    pub fn is_down(&self, action: Action, held: impl Fn(Scancode) -> bool) -> bool {
        self.keys(action).iter().any(|&k| held(k))
    }

    /// Every action `scancode` is bound to.
    pub fn actions_for(&self, scancode: Scancode) -> Vec<Action> {
        Action::ALL
            .into_iter()
            .filter(|&a| self.keys(a).contains(&scancode))
            .collect()
    }

    /// Whether every action still has its default keys.
    pub fn is_default(&self) -> bool {
        *self == Bindings::default()
    }

    /// Keys held by more than one action.
    pub fn conflicts(&self) -> Vec<Conflict> {
        let mut seen: BTreeMap<Scancode, Vec<Action>> = BTreeMap::new();
        for a in Action::ALL {
            for &k in self.keys(a) {
                seen.entry(k).or_default().push(a);
            }
        }
        seen.into_iter()
            .filter(|(_, actions)| actions.len() > 1)
            .map(|(scancode, actions)| Conflict { scancode, actions })
            .collect()
    }

    /// Binds `scancode` as key number `slot` of `action` (`slot` equal to the
    /// current count appends). A key another action uses is refused unless
    /// `replace`, which takes it away from that action and returns it.
    pub fn bind(
        &mut self,
        action: Action,
        slot: usize,
        scancode: Scancode,
        replace: bool,
    ) -> Result<Option<Action>, BindError> {
        if is_reserved(scancode) {
            return Err(BindError::Reserved(scancode));
        }
        if slot >= MAX_KEYS_PER_ACTION || slot > self.keys(action).len() {
            return Err(BindError::BadSlot);
        }
        let other = Action::ALL
            .into_iter()
            .find(|&a| a != action && self.keys(a).contains(&scancode));
        let mut displaced = None;
        if let Some(other) = other {
            if !replace {
                return Err(BindError::Conflict { action: other });
            }
            self.keys[other.index()].retain(|&k| k != scancode);
            displaced = Some(other);
        }
        let list = &mut self.keys[action.index()];
        if slot < list.len() {
            list[slot] = scancode;
        } else {
            list.push(scancode);
        }
        // The same key twice on one action is one key.
        let mut first = true;
        list.retain(|&k| k != scancode || std::mem::take(&mut first));
        Ok(displaced)
    }

    /// Removes key number `slot` of `action` (a no-op past the end).
    pub fn unbind(&mut self, action: Action, slot: usize) {
        let list = &mut self.keys[action.index()];
        if slot < list.len() {
            list.remove(slot);
        }
    }

    /// Gives `action` its default keys back, taking any of them from other
    /// actions that hold them now (a default can never be in conflict).
    pub fn reset_action(&mut self, action: Action) {
        let defaults = action.default_keys();
        for other in Action::ALL {
            if other != action {
                self.keys[other.index()].retain(|k| !defaults.contains(k));
            }
        }
        self.keys[action.index()] = defaults.to_vec();
    }

    /// Back to the defaults for everything.
    pub fn reset_all(&mut self) {
        *self = Bindings::default();
    }

    /// The differences from the defaults, as persisted (scancodes only).
    pub fn to_overrides(&self) -> Overrides {
        Action::ALL
            .into_iter()
            .filter(|&a| self.keys(a) != a.default_keys())
            .map(|a| {
                (
                    a.id().to_owned(),
                    self.keys(a)
                        .iter()
                        .map(|&k| KeyEntry::Scancode(k))
                        .collect(),
                )
            })
            .collect()
    }

    /// Applies persisted `overrides` over the defaults. `layout` resolves the
    /// legacy label-based spellings. Never fails: what cannot be used is
    /// dropped and reported in [`Resolved::notes`], and an action left with no
    /// usable key keeps its defaults (only an empty list means unbound).
    pub fn resolve(overrides: &Overrides, layout: Layout) -> Resolved {
        let mut bindings = Bindings::default();
        let mut notes = Vec::new();
        for (id, entries) in overrides {
            let Some(action) = Action::from_id(id) else {
                notes.push(Note::UnknownAction(id.clone()));
                continue;
            };
            let mut list: Vec<Scancode> = Vec::new();
            for entry in entries {
                let resolved = match entry {
                    KeyEntry::Scancode(k) => Some(*k).filter(|&k| k != 0),
                    KeyEntry::Legacy(text) => parse_legacy(text, layout),
                }
                .map(canonical);
                match resolved {
                    None => notes.push(Note::UnresolvedKey {
                        action,
                        entry: match entry {
                            KeyEntry::Scancode(k) => format!("sc:0x{k:X}"),
                            KeyEntry::Legacy(t) => t.clone(),
                        },
                    }),
                    Some(k) if is_reserved(k) => notes.push(Note::ReservedKey {
                        action,
                        scancode: k,
                    }),
                    Some(k) if list.contains(&k) => {}
                    Some(_) if list.len() == MAX_KEYS_PER_ACTION => {
                        if !notes.contains(&Note::TooManyKeys(action)) {
                            notes.push(Note::TooManyKeys(action));
                        }
                    }
                    Some(k) => list.push(k),
                }
            }
            // INVARIANT (#274): only an explicitly empty list unbinds. A list
            // none of whose keys could be used (a typo in
            // `BOXON_KEY_BINDINGS`, an F-key, junk in a hand-edited file)
            // keeps the defaults, so bad input never silently disables a
            // button; the notes above say what was dropped.
            if list.is_empty() && !entries.is_empty() {
                continue;
            }
            bindings.keys[action.index()] = list;
        }
        notes.extend(bindings.conflicts().into_iter().map(Note::Conflict));
        Resolved { bindings, notes }
    }

    /// Compact form for `BOXON_KEY_BINDINGS`: `action=11,e048;other=` listing
    /// only actions that differ from the defaults (hex scancodes). Empty for
    /// the defaults.
    pub fn to_env_spec(&self) -> String {
        Action::ALL
            .into_iter()
            .filter(|&a| self.keys(a) != a.default_keys())
            .map(|a| {
                let keys: Vec<String> = self.keys(a).iter().map(|k| format!("{k:x}")).collect();
                format!("{}={}", a.id(), keys.join(","))
            })
            .collect::<Vec<_>>()
            .join(";")
    }

    /// Reads [`Bindings::to_env_spec`] (empty or blank = defaults). Unreadable
    /// parts are dropped and reported, so a bad variable never hides the rest.
    pub fn from_env_spec(spec: &str) -> Resolved {
        let mut overrides = Overrides::new();
        let mut notes = Vec::new();
        for part in spec.split(';').map(str::trim).filter(|p| !p.is_empty()) {
            let Some((id, keys)) = part.split_once('=') else {
                notes.push(Note::UnknownAction(part.to_owned()));
                continue;
            };
            let entries = keys
                .split(',')
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .map(|k| match u16::from_str_radix(k, 16) {
                    Ok(v) => KeyEntry::Scancode(v),
                    Err(_) => KeyEntry::Legacy(k.to_owned()),
                })
                .collect();
            overrides.insert(id.trim().to_owned(), entries);
        }
        let mut resolved = Bindings::resolve(&overrides, Layout::Qwerty);
        notes.append(&mut resolved.notes);
        resolved.notes = notes;
        resolved
    }
}

/// Reads one legacy spelling: `vk:0x57`, `vk:87`, `sc:0x11`, or a single
/// letter / digit (a label).
fn parse_legacy(text: &str, layout: Layout) -> Option<Scancode> {
    let text = text.trim();
    let number = |s: &str| {
        let s = s.trim();
        match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => s.parse().ok(),
        }
    };
    if let Some(rest) = text.strip_prefix("vk:") {
        return legacy_vk_scancode(u8::try_from(number(rest)?).ok()?, layout);
    }
    if let Some(rest) = text.strip_prefix("sc:") {
        return Scancode::try_from(number(rest)?).ok().filter(|&k| k != 0);
    }
    let mut chars = text.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
        return None;
    };
    if c.is_ascii_alphabetic() {
        scancode_for_letter(c, layout)
    } else if c.is_ascii_digit() {
        legacy_vk_scancode(c as u8, layout)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pre-`#274` table: (virtual key, action). Defaults must keep it.
    const LEGACY: [(u8, Action); 22] = [
        (0x1B, Action::Menu),
        (0x09, Action::View),
        (0x0D, Action::A),
        (0x08, Action::B),
        (b'O', Action::B),
        (b'X', Action::X),
        (b'Y', Action::Y),
        (0x26, Action::DpadUp),
        (0x28, Action::DpadDown),
        (0x25, Action::DpadLeft),
        (0x27, Action::DpadRight),
        (b'Q', Action::LeftShoulder),
        (b'E', Action::RightShoulder),
        (b'F', Action::LeftStickClick),
        (b'H', Action::RightStickClick),
        (b'Z', Action::LeftTrigger),
        (b'C', Action::RightTrigger),
        (b'W', Action::LeftStickUp),
        (b'S', Action::LeftStickDown),
        (b'A', Action::LeftStickLeft),
        (b'D', Action::LeftStickRight),
        (b'L', Action::RightStickRight),
    ];

    #[test]
    fn defaults_keep_the_old_qwerty_table() {
        let defaults = Bindings::default();
        for (vk, action) in LEGACY {
            let sc = default_scancode_for_vk(vk).unwrap();
            assert!(
                defaults.keys(action).contains(&sc),
                "{action:?} lost {vk:#x}"
            );
        }
        assert_eq!(defaults.keys(Action::RightStickUp), &[sc::I]);
        assert_eq!(defaults.keys(Action::RightStickDown), &[sc::K]);
        assert_eq!(defaults.keys(Action::RightStickLeft), &[sc::J]);
        assert!(defaults.conflicts().is_empty());
        assert!(defaults.is_default());
        for a in Action::ALL {
            assert!(defaults.keys(a).iter().all(|&k| !is_reserved(k)));
        }
    }

    #[test]
    fn ids_are_unique_and_round_trip() {
        for a in Action::ALL {
            assert_eq!(Action::from_id(a.id()), Some(a));
            assert_eq!(Action::ALL.iter().filter(|b| b.id() == a.id()).count(), 1);
        }
        assert_eq!(Action::from_id("nope"), None);
        assert_eq!(Layout::parse(" AZERTY "), Layout::Azerty);
        assert_eq!(Layout::parse("dvorak"), Layout::Auto);
    }

    /// The same physical key reads differently on each layout, and the
    /// position never moves.
    #[test]
    fn labels_follow_the_layout_and_positions_do_not() {
        assert_eq!(label(sc::W, Layout::Qwerty), "W");
        assert_eq!(label(sc::W, Layout::Azerty), "Z");
        assert_eq!(label(sc::A, Layout::Azerty), "Q");
        assert_eq!(label(0x10, Layout::Azerty), "A");
        assert_eq!(label(0x2C, Layout::Azerty), "W");
        assert_eq!(label(sc::Z, Layout::Qwertz), "Y");
        assert_eq!(label(sc::Y, Layout::Qwertz), "Z");
        assert_eq!(label(sc::W, Layout::Qwertz), "W");
        assert_eq!(label(sc::W, Layout::Auto), "W");
        assert_eq!(label(sc::UP, Layout::Azerty), "Up");
        assert_eq!(label(0xFFFF, Layout::Qwerty), "Key 0xFFFF");
        // Round trip: the label of every letter position names that position.
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            for pos in (0x10..=0x32).filter(|&p| letter(p, layout).is_some()) {
                let ch = letter(pos, layout).unwrap();
                assert_eq!(
                    scancode_for_letter(ch, layout),
                    Some(pos),
                    "{layout:?} {ch}"
                );
            }
        }
    }

    #[test]
    fn dom_codes_are_unique_and_map_both_ways() {
        for &(code, dom, _) in KEYS {
            assert_eq!(from_dom_code(dom), Some(canonical(code)));
            assert_eq!(to_dom_code(code), Some(dom));
        }
        for (i, a) in KEYS.iter().enumerate() {
            assert!(KEYS[i + 1..].iter().all(|b| b.0 != a.0 && b.1 != a.1));
        }
        assert_eq!(from_dom_code("KeyW"), Some(sc::W));
        assert_eq!(from_dom_code("ArrowUp"), Some(sc::UP));
        assert_eq!(from_dom_code("Unidentified"), None);
    }

    /// What Wine's `MapVirtualKeyEx(vk, MAPVK_VK_TO_VSC_EX)` returns (winex11
    /// and the win32u default table): no `0xE0` except right Ctrl / Alt.
    fn wine_scan(vk: u8) -> u32 {
        match vk {
            0x26 | 0x68 => 0x48, // up arrow and numpad 8 share 0x48
            0x25 | 0x64 => 0x4B,
            0x27 | 0x66 => 0x4D,
            0x28 | 0x62 => 0x50,
            0x24 | 0x67 => 0x47,
            0x2D | 0x60 => 0x52,
            0x2E | 0x6E => 0x53,
            0x6F | 0xBF => 0x35, // numpad / and the / key
            0x0D => 0x1C,
            0xA3 => 0xE01D,
            0xA5 => 0xE038,
            b'W' => 0x11,
            _ => unreachable!("{vk:#x}"),
        }
    }

    /// INVARIANT (#274): under Wine the arrows come back without `0xE0`; the
    /// virtual key restores it, so the default D-pad fires and the numpad /
    /// navigation positions stay distinct.
    #[test]
    fn host_positions_restore_the_extended_prefix_wine_drops() {
        let pos = |vk: u8| host_position(vk, wine_scan(vk));
        assert_eq!(pos(0x26), Some(sc::UP));
        assert_eq!(pos(0x25), Some(sc::LEFT));
        assert_eq!(pos(0x27), Some(sc::RIGHT));
        assert_eq!(pos(0x28), Some(sc::DOWN));
        assert_eq!(pos(0x68), Some(0x48), "numpad 8 is not the up arrow");
        assert_eq!(pos(0x24), Some(0xE047));
        assert_eq!(pos(0x67), Some(0x47));
        assert_eq!(pos(0x2D), Some(0xE052));
        assert_eq!(pos(0x60), Some(0x52));
        assert_eq!(pos(0x2E), Some(0xE053));
        assert_eq!(pos(0x6E), Some(0x53));
        assert_eq!(pos(0x6F), Some(0xE035), "numpad / is not the / key");
        assert_eq!(pos(0xBF), Some(0x35));
        assert_eq!(pos(0xA3), Some(0xE01D));
        assert_eq!(pos(0xA5), Some(0xE038));
        assert_eq!(pos(0x0D), Some(sc::ENTER));
        assert_eq!(pos(b'W'), Some(sc::W));
        // A host that already reports the prefix keeps it; Enter never has one.
        assert_eq!(host_position(0x26, 0xE048), Some(sc::UP));
        assert_eq!(host_position(0x0D, 0xE01C), Some(sc::ENTER));
        assert_eq!(host_position(0x90, 0xE045), Some(0x45));
        // No scan code: the QWERTY position of the virtual key, not nothing.
        assert_eq!(host_position(b'W', 0), Some(sc::W));
        assert_eq!(host_position(0x26, 0), Some(sc::UP));
        assert_eq!(host_position(0x70, 0), None);
        // Every default key is reachable from its virtual key under Wine.
        let defaults = Bindings::default();
        for vk in [0x26, 0x25, 0x27, 0x28, 0x0D] {
            assert!(
                !defaults.actions_for(pos(vk).unwrap()).is_empty(),
                "{vk:#x}"
            );
        }
    }

    /// Numpad Enter cannot be told from Enter by the host, so it is Enter.
    #[test]
    fn numpad_enter_is_stored_as_enter() {
        assert_eq!(from_dom_code("NumpadEnter"), Some(sc::ENTER));
        let mut o = Overrides::new();
        o.insert("x".into(), vec![KeyEntry::Scancode(0xE01C)]);
        o.insert("a".into(), vec![]);
        let r = Bindings::resolve(&o, Layout::Qwerty);
        assert_eq!(r.bindings.keys(Action::X), &[sc::ENTER]);
        assert_eq!(
            Bindings::from_env_spec("y=e01c").bindings.keys(Action::Y),
            &[sc::ENTER]
        );
    }

    /// Old configs followed the label: `W` meant the key labelled W.
    #[test]
    fn legacy_virtual_keys_migrate_to_positions_by_layout() {
        assert_eq!(legacy_vk_scancode(b'W', Layout::Qwerty), Some(sc::W));
        assert_eq!(legacy_vk_scancode(b'W', Layout::Auto), Some(sc::W));
        // On AZERTY the key labelled W is where QWERTY has Z.
        assert_eq!(legacy_vk_scancode(b'W', Layout::Azerty), Some(sc::Z));
        assert_eq!(legacy_vk_scancode(b'Z', Layout::Azerty), Some(sc::W));
        assert_eq!(legacy_vk_scancode(b'Y', Layout::Qwertz), Some(sc::Z));
        assert_eq!(legacy_vk_scancode(0x26, Layout::Azerty), Some(sc::UP));
        assert_eq!(legacy_vk_scancode(b'5', Layout::Azerty), Some(0x06));
        assert_eq!(legacy_vk_scancode(0x70, Layout::Qwerty), None);

        let mut old = Overrides::new();
        old.insert(
            "left_stick_up".into(),
            vec![KeyEntry::Legacy("vk:0x5A".into())],
        );
        old.insert("a".into(), vec![KeyEntry::Legacy("Q".into())]);
        let qwerty = Bindings::resolve(&old, Layout::Qwerty);
        assert_eq!(qwerty.bindings.keys(Action::LeftStickUp), &[sc::Z]);
        assert_eq!(qwerty.bindings.keys(Action::A), &[sc::Q]);
        let azerty = Bindings::resolve(&old, Layout::Azerty);
        assert_eq!(azerty.bindings.keys(Action::LeftStickUp), &[sc::W]);
        assert_eq!(azerty.bindings.keys(Action::A), &[0x1E]);
        // Both now persist as plain scancodes.
        let written = azerty.bindings.to_overrides();
        assert!(
            written
                .values()
                .flatten()
                .all(|e| matches!(e, KeyEntry::Scancode(_)))
        );
        assert_eq!(
            Bindings::resolve(&written, Layout::Qwertz).bindings,
            azerty.bindings
        );
    }

    #[test]
    fn overrides_round_trip_through_toml_with_legacy_spellings() {
        let mut b = Bindings::default();
        b.bind(Action::LeftStickUp, 0, 0x48, false).unwrap();
        b.unbind(Action::B, 1);
        b.unbind(Action::Menu, 0);
        let overrides = b.to_overrides();
        assert_eq!(overrides.len(), 3);
        let text = toml::to_string(&overrides).unwrap();
        let back: Overrides = toml::from_str(&text).unwrap();
        let r = Bindings::resolve(&back, Layout::Auto);
        assert_eq!(r.bindings, b);
        assert!(r.notes.is_empty(), "{:?}", r.notes);
        assert!(
            r.bindings.keys(Action::Menu).is_empty(),
            "unbound stays unbound"
        );

        // A hand-written or old file mixes spellings.
        let mixed: Overrides = toml::from_str(
            "left_stick_up = [\"vk:0x57\", 72]\nright_trigger = [\"M\"]\nbogus = [1]\n",
        )
        .unwrap();
        let r = Bindings::resolve(&mixed, Layout::Qwerty);
        assert_eq!(r.bindings.keys(Action::LeftStickUp), &[sc::W, 0x48]);
        assert_eq!(r.bindings.keys(Action::RightTrigger), &[0x32]);
        assert_eq!(r.notes, vec![Note::UnknownAction("bogus".into())]);
    }

    #[test]
    fn resolve_repairs_bad_input_and_reports_conflicts() {
        let mut o = Overrides::new();
        o.insert(
            "x".into(),
            vec![
                KeyEntry::Scancode(0x43), // F9: overlay hotkey
                KeyEntry::Scancode(0),
                KeyEntry::Legacy("vk:0xFF".into()),
                KeyEntry::Scancode(0x2D),
                KeyEntry::Scancode(0x2D),
                KeyEntry::Scancode(0x10),
                KeyEntry::Scancode(0x11),
            ],
        );
        let r = Bindings::resolve(&o, Layout::Qwerty);
        assert_eq!(r.bindings.keys(Action::X), &[0x2D, 0x10]);
        assert!(r.notes.contains(&Note::ReservedKey {
            action: Action::X,
            scancode: 0x43
        }));
        assert!(r.notes.contains(&Note::TooManyKeys(Action::X)));
        assert_eq!(
            r.notes
                .iter()
                .filter(|n| matches!(n, Note::UnresolvedKey { .. }))
                .count(),
            2
        );
        // X took Q from the left bumper's default: both fire, and it is said.
        assert!(r.notes.contains(&Note::Conflict(Conflict {
            scancode: 0x10,
            actions: vec![Action::X, Action::LeftShoulder],
        })));
        assert_eq!(
            r.bindings.actions_for(0x10),
            vec![Action::X, Action::LeftShoulder]
        );
    }

    #[test]
    fn bind_detects_conflicts_and_can_replace() {
        let mut b = Bindings::default();
        // W is the left stick's up; the right stick may not silently take it.
        assert_eq!(
            b.bind(Action::RightStickUp, 0, sc::W, false),
            Err(BindError::Conflict {
                action: Action::LeftStickUp
            })
        );
        assert_eq!(b, Bindings::default(), "a refused bind changes nothing");
        assert_eq!(
            b.bind(Action::RightStickUp, 0, sc::W, true),
            Ok(Some(Action::LeftStickUp))
        );
        assert_eq!(b.keys(Action::RightStickUp), &[sc::W]);
        assert!(b.keys(Action::LeftStickUp).is_empty());
        assert!(b.conflicts().is_empty());
        // Rebinding the same key to its own action is fine and not a duplicate.
        assert_eq!(b.bind(Action::RightStickUp, 0, sc::W, false), Ok(None));
        assert_eq!(b.bind(Action::B, 1, sc::BACKSPACE, false), Ok(None));
        assert_eq!(b.keys(Action::B), &[sc::BACKSPACE]);
        // F-keys, a third key, and a gap in the slots are refused.
        assert_eq!(
            b.bind(Action::X, 0, 0x57, true),
            Err(BindError::Reserved(0x57))
        );
        assert_eq!(b.bind(Action::X, 2, 0x30, false), Err(BindError::BadSlot));
        b.unbind(Action::Menu, 0);
        assert_eq!(
            b.bind(Action::Menu, 1, 0x30, false),
            Err(BindError::BadSlot)
        );
        // A second key appends; the first can be replaced in place.
        assert_eq!(b.bind(Action::X, 1, 0x30, false), Ok(None));
        assert_eq!(b.bind(Action::X, 0, 0x31, false), Ok(None));
        assert_eq!(b.keys(Action::X), &[0x31, 0x30]);
    }

    #[test]
    fn reset_restores_defaults_even_over_a_taken_key() {
        let mut b = Bindings::default();
        b.bind(Action::RightStickUp, 0, sc::W, true).unwrap();
        b.bind(Action::Y, 0, 0x30, false).unwrap();
        b.unbind(Action::Menu, 0);
        assert!(!b.is_default());

        // The left stick gets W back from the right stick.
        b.reset_action(Action::LeftStickUp);
        assert_eq!(b.keys(Action::LeftStickUp), &[sc::W]);
        assert!(b.keys(Action::RightStickUp).is_empty());
        assert!(b.conflicts().is_empty());

        b.reset_action(Action::Menu);
        assert_eq!(b.keys(Action::Menu), &[sc::ESC]);
        b.reset_all();
        assert!(b.is_default());
        assert!(b.to_overrides().is_empty());
        assert_eq!(b.to_env_spec(), "");
    }

    #[test]
    fn env_spec_round_trips_and_defaults_are_empty() {
        assert!(Bindings::from_env_spec("").bindings.is_default());
        assert!(Bindings::from_env_spec("  ;; ").bindings.is_default());
        let mut b = Bindings::default();
        b.bind(Action::LeftStickUp, 0, sc::UP, true).unwrap();
        b.bind(Action::DpadUp, 0, sc::W, false).unwrap();
        b.unbind(Action::View, 0);
        let spec = b.to_env_spec();
        assert_eq!(spec, "left_stick_up=e048;dpad_up=11;view=");
        let r = Bindings::from_env_spec(&spec);
        assert_eq!(r.bindings, b);
        assert!(r.notes.is_empty(), "{:?}", r.notes);
        // Order is fixed by `Action::ALL`, so the spec is stable.
        assert_eq!(spec, r.bindings.to_env_spec());
        // Garbage is reported, the rest still applies.
        let r = Bindings::from_env_spec("nonsense;a=zz;x=2d");
        assert_eq!(r.bindings.keys(Action::X), &[0x2D]);
        assert_eq!(r.notes.len(), 2);
        // INVARIANT (#274): a typo never unbinds; only `a=` does.
        assert_eq!(r.bindings.keys(Action::A), Action::A.default_keys());
        for bad in ["a=zz", "a=3b", "a=0", "a=ffffff", "a=zz,3b"] {
            let r = Bindings::from_env_spec(bad);
            assert_eq!(r.bindings.keys(Action::A), &[sc::ENTER], "{bad}");
            assert!(!r.notes.is_empty(), "{bad}");
        }
        assert!(
            Bindings::from_env_spec("a=")
                .bindings
                .keys(Action::A)
                .is_empty()
        );
        assert_eq!(
            Bindings::from_env_spec("a=zz,39").bindings.keys(Action::A),
            &[sc::SPACE]
        );
    }
}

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
//! # Layout-aware defaults
//!
//! The default of each action is either **positional** (chosen for where the
//! key sits, so it is the same physical key on every layout: on AZERTY the
//! movement cluster is the keys labelled ZQSD) or **mnemonic** (chosen for the
//! letter it carries, so it follows the label to the selected [`Layout`]).
//! Only defaults follow a layout; what the user rebinds is a scancode and never
//! moves. [`Action::default_kind`] is the one classification table:
//!
//! | Action(s) | QWERTY default | Kind | Why |
//! |---|---|---|---|
//! | Left stick up/left/down/right | `W A S D` | positional | the WASD hand shape |
//! | Right stick up/left/down/right | `I J K L` | positional | the right hand's mirror of it |
//! | Left / right bumper | `Q` / `E` | positional | flank the movement keys |
//! | Left / right stick click | `F` / `H` | positional | beside `D` / `J` |
//! | Right trigger | `C` | positional | beside `X` in the bottom row |
//! | B | `Backspace` and `O` | positional | `O` sits above the IJKL cluster; no letter names B |
//! | D-pad, Menu, View, A | arrows, `Esc`, `Tab`, `Enter` | positional | not letter keys |
//! | X | `X` | **mnemonic** | the key is named like the button |
//! | Y | `Y` | **mnemonic** | the key is named like the button |
//! | Left trigger | `Z` | **mnemonic** | the Z trigger of console pads; needed so the QWERTZ Y/Z swap has no collision |
//!
//! Per layout (labels in brackets are what the key at that position shows):
//!
//! * `qwerty`: the table above.
//! * `azerty`: every default stays at its QWERTY *position*. X and Y are on the
//!   same positions; the Z label sits on the left-stick-up position, which a
//!   positional default owns, so the left trigger keeps its bottom-row key
//!   (labelled `W`). The labels change, the keys do not.
//! * `qwertz`: Y moves to the position labelled `Y` (QWERTY's `Z` position) and
//!   the left trigger to the position labelled `Z` (QWERTY's `Y` position).
//!
//! A mnemonic default whose label position is held by a positional default (or
//! by a key the user rebound) stays at its QWERTY position instead of moving, so
//! the default table never has two actions on one key; see [`Bindings::defaults`].
//!
//! `auto` is resolved before bindings are made: the launcher asks the browser
//! engine's layout map, the runtime asks the host keyboard layout
//! (`MapVirtualKeyW` per position), both through [`Layout::detect`]; when the
//! host reports nothing recognizable (Dvorak, Colemak, no probe) `auto` is
//! QWERTY. An explicit layout forces the mapping. The setting travels in
//! `BOXON_KEY_BINDINGS` as `layout=<id>`; no token means `auto`, which is what
//! a CLI run without the variable does, so it matches the launcher on `auto`.
//!
//! Ownership and dataflow:
//!
//! * This module is pure (no OS calls) and shared: the launcher
//!   (`apps/boxon-gui`) edits and persists [`Overrides`], exports them as
//!   [`Bindings::to_env_spec`] in `BOXON_KEY_BINDINGS`, and the HLE reads the
//!   same variable with [`Bindings::from_env_spec`]. Empty means the defaults
//!   on the host's layout, so a CLI run and a launcher run start from
//!   identical bindings.
//! * [`Layout`] (`auto`, `qwerty`, `azerty`, `qwertz`) picks the mnemonic
//!   defaults, the keycap labels and how a legacy label-based binding
//!   (`vk:0x57`, `"W"`) is resolved to a position when an old config is
//!   migrated.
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

/// Keyboard layout the mnemonic defaults, keycap labels and legacy label
/// migration follow (`#274`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Layout {
    /// The host's own layout ([`Layout::detect`]), QWERTY when it reports
    /// nothing recognizable. Never the layout of a [`Bindings`]: resolve it
    /// with [`Layout::resolve`] first.
    #[default]
    Auto,
    Qwerty,
    Azerty,
    Qwertz,
}

/// Default binding preset (`#515`): Universal PC KB+M (default) or pre-`#515`
/// Legacy stand-in pad.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BindingPreset {
    /// Universal PC KB+M defaults (`WASD`, `LMB`/`RMB` triggers, `Space` A,
    /// `C`/`Left Ctrl` B, `R`/`X` X, `F`/`Y` Y, `Left Shift` L3, `V`/`MMB` R3,
    /// `Q`/`Mouse4` LB, `E`/`Mouse5` RB, `Arrows`/`1..4` D-Pad, `Esc`/`Tab`/`M`).
    #[default]
    Universal,
    /// Legacy pre-`#515` keyboard-only stand-in defaults (`IJKL`, `Enter`,
    /// `Backspace`/`O`, `X`, `Y`, `Z`/`C`, `F`/`H`, `Q`/`E`).
    Legacy,
}

impl BindingPreset {
    /// All presets in display order.
    pub const ALL: [BindingPreset; 2] = [BindingPreset::Universal, BindingPreset::Legacy];

    /// The persisted / env id (`universal` or `legacy`).
    pub fn as_str(self) -> &'static str {
        match self {
            BindingPreset::Universal => "universal",
            BindingPreset::Legacy => "legacy",
        }
    }

    /// Parses a preset id, ignoring case and surrounding whitespace.
    pub fn try_parse(raw: &str) -> Option<BindingPreset> {
        BindingPreset::ALL
            .into_iter()
            .find(|p| p.as_str().eq_ignore_ascii_case(raw.trim()))
    }

    /// Parses a preset id; anything unknown falls back to [`BindingPreset::Universal`].
    pub fn parse(raw: &str) -> BindingPreset {
        Self::try_parse(raw).unwrap_or(BindingPreset::Universal)
    }
}

/// The positions whose label tells the layouts apart (QWERTY `Q W Y A Z`).
const DETECT_POSITIONS: [Scancode; 5] = [0x10, 0x11, 0x15, 0x1E, 0x2C];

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

    /// Parses an id, ignoring case and surrounding blanks.
    pub fn try_parse(raw: &str) -> Option<Layout> {
        Layout::ALL
            .into_iter()
            .find(|l| l.as_str().eq_ignore_ascii_case(raw.trim()))
    }

    /// Parses an id, ignoring case; anything unknown is [`Layout::Auto`].
    pub fn parse(raw: &str) -> Layout {
        Layout::try_parse(raw).unwrap_or(Layout::Auto)
    }

    /// The layout to build bindings for: an explicit one as is, `Auto` the one
    /// `detect` reports (not asked for an explicit layout), QWERTY when it
    /// reports nothing.
    pub fn resolve_with(self, detect: impl FnOnce() -> Option<Layout>) -> Layout {
        match self {
            Layout::Auto => detect()
                .filter(|&l| l != Layout::Auto)
                .unwrap_or(Layout::Qwerty),
            explicit => explicit,
        }
    }

    /// [`Layout::resolve_with`] with no host to ask: `Auto` is QWERTY.
    pub fn resolve(self) -> Layout {
        self.resolve_with(|| None)
    }

    /// The layout of a host that reports the letter on a key by position:
    /// `label_at(scancode)` is the letter that key types (the launcher's
    /// `KeyboardEvent.code` layout map, or `MapVirtualKeyW(scancode,
    /// MAPVK_VSC_TO_VK)` on the HLE side), `None` for a key that is no letter.
    ///
    /// Only the five positions that differ between QWERTY, AZERTY and QWERTZ
    /// are asked, and all must agree with one layout; anything else (Dvorak,
    /// Colemak, a host that cannot say) is `None`, which [`Layout::resolve`]
    /// turns into QWERTY.
    pub fn detect(label_at: impl Fn(Scancode) -> Option<char>) -> Option<Layout> {
        [Layout::Qwerty, Layout::Azerty, Layout::Qwertz]
            .into_iter()
            .find(|&layout| {
                DETECT_POSITIONS
                    .iter()
                    .all(|&sc| label_at(sc).map(|c| c.to_ascii_uppercase()) == letter(sc, layout))
            })
    }
}

/// How an action's default key is chosen (`#274`); see [`Action::default_kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultKind {
    /// The same physical key on every layout.
    Positional,
    /// The key carrying the action's letter on the selected layout.
    Mnemonic,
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

    /// Whether the default follows the position or the label of its key.
    ///
    /// INVARIANT (#274): the classification table in the module docs. A
    /// positional default is the same physical key on every layout; a
    /// mnemonic default is the key *labelled* [`Action::mnemonic_letter`] on
    /// the selected layout. Changing a row changes every user's default keys.
    pub fn default_kind(self) -> DefaultKind {
        match self {
            // The letter names the button, or (left trigger) is the console
            // pad's Z trigger; see the module docs for why Z is in this set.
            Action::X | Action::Y | Action::LeftTrigger => DefaultKind::Mnemonic,
            // WASD / IJKL clusters, the keys flanking them, the stick clicks,
            // the right trigger beside X, and every non-letter key.
            Action::LeftStickUp
            | Action::LeftStickDown
            | Action::LeftStickLeft
            | Action::LeftStickRight
            | Action::RightStickUp
            | Action::RightStickDown
            | Action::RightStickLeft
            | Action::RightStickRight
            | Action::LeftShoulder
            | Action::RightShoulder
            | Action::LeftStickClick
            | Action::RightStickClick
            | Action::RightTrigger
            | Action::B
            | Action::A
            | Action::Menu
            | Action::View
            | Action::DpadUp
            | Action::DpadDown
            | Action::DpadLeft
            | Action::DpadRight => DefaultKind::Positional,
        }
    }

    /// The letter a [mnemonic](DefaultKind::Mnemonic) default is named for:
    /// the QWERTY label of its legacy default key. `None` for positional actions.
    pub fn mnemonic_letter(self) -> Option<char> {
        (self.default_kind() == DefaultKind::Mnemonic)
            .then(|| {
                letter(
                    *self.default_keys_for(BindingPreset::Legacy).first()?,
                    Layout::Qwerty,
                )
            })
            .flatten()
    }

    /// The default keys on QWERTY positions for [`BindingPreset::Universal`] (`#515`):
    /// where every positional default sits on every layout. [`Bindings::defaults`]
    /// has the resolved keys of a layout.
    pub fn default_keys(self) -> &'static [Scancode] {
        self.default_keys_for(BindingPreset::Universal)
    }

    /// The default keys on QWERTY positions for `preset` (`#515`).
    pub fn default_keys_for(self, preset: BindingPreset) -> &'static [Scancode] {
        match preset {
            BindingPreset::Universal => match self {
                Action::Menu => &[sc::ESC],
                Action::View => &[sc::TAB, sc::M],
                Action::A => &[sc::SPACE, sc::ENTER],
                Action::B => &[sc::C, sc::LCTRL],
                Action::X => &[sc::R, sc::X],
                Action::Y => &[sc::F, sc::Y],
                Action::DpadUp => &[sc::UP, sc::DIGIT1],
                Action::DpadDown => &[sc::DOWN, sc::DIGIT2],
                Action::DpadLeft => &[sc::LEFT, sc::DIGIT3],
                Action::DpadRight => &[sc::RIGHT, sc::DIGIT4],
                Action::LeftShoulder => &[sc::Q, sc::MOUSE4],
                Action::RightShoulder => &[sc::E, sc::MOUSE5],
                Action::LeftStickClick => &[sc::LSHIFT],
                Action::RightStickClick => &[sc::V, sc::MOUSE3],
                Action::LeftTrigger => &[sc::MOUSE2],
                Action::RightTrigger => &[sc::MOUSE1],
                Action::LeftStickUp => &[sc::W],
                Action::LeftStickDown => &[sc::S],
                Action::LeftStickLeft => &[sc::A],
                Action::LeftStickRight => &[sc::D],
                Action::RightStickUp => &[sc::I],
                Action::RightStickDown => &[sc::K],
                Action::RightStickLeft => &[sc::J],
                Action::RightStickRight => &[sc::L],
            },
            BindingPreset::Legacy => match self {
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
            },
        }
    }
}

/// Returns `true` when `scancode` is one of the synthetic mouse button/wheel
/// tokens (`0xF001..=0xF007`, `#515`).
pub const fn is_mouse_code(scancode: Scancode) -> bool {
    matches!(scancode, sc::MOUSE1..=sc::WHEEL_DOWN)
}

/// Named scancodes used by the defaults (plus synthetic mouse tokens `#515`).
pub mod sc {
    use super::Scancode;
    pub const ESC: Scancode = 0x01;
    pub const DIGIT1: Scancode = 0x02;
    pub const DIGIT2: Scancode = 0x03;
    pub const DIGIT3: Scancode = 0x04;
    pub const DIGIT4: Scancode = 0x05;
    pub const BACKSPACE: Scancode = 0x0E;
    pub const TAB: Scancode = 0x0F;
    pub const Q: Scancode = 0x10;
    pub const W: Scancode = 0x11;
    pub const E: Scancode = 0x12;
    pub const R: Scancode = 0x13;
    pub const Y: Scancode = 0x15;
    pub const I: Scancode = 0x17;
    pub const O: Scancode = 0x18;
    pub const ENTER: Scancode = 0x1C;
    pub const LCTRL: Scancode = 0x1D;
    pub const A: Scancode = 0x1E;
    pub const S: Scancode = 0x1F;
    pub const D: Scancode = 0x20;
    pub const F: Scancode = 0x21;
    pub const H: Scancode = 0x23;
    pub const J: Scancode = 0x24;
    pub const K: Scancode = 0x25;
    pub const L: Scancode = 0x26;
    pub const LSHIFT: Scancode = 0x2A;
    pub const Z: Scancode = 0x2C;
    pub const X: Scancode = 0x2D;
    pub const C: Scancode = 0x2E;
    pub const V: Scancode = 0x2F;
    pub const M: Scancode = 0x32;
    pub const SPACE: Scancode = 0x39;
    pub const UP: Scancode = 0xE048;
    pub const LEFT: Scancode = 0xE04B;
    pub const RIGHT: Scancode = 0xE04D;
    pub const DOWN: Scancode = 0xE050;
    /// Synthetic mouse input tokens (`#515`), disjoint from Windows set-1 scancodes.
    pub const MOUSE1: Scancode = 0xF001;
    pub const MOUSE2: Scancode = 0xF002;
    pub const MOUSE3: Scancode = 0xF003;
    pub const MOUSE4: Scancode = 0xF004;
    pub const MOUSE5: Scancode = 0xF005;
    pub const WHEEL_UP: Scancode = 0xF006;
    pub const WHEEL_DOWN: Scancode = 0xF007;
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
    (sc::MOUSE1, "Mouse1", "LMB"),
    (sc::MOUSE2, "Mouse2", "RMB"),
    (sc::MOUSE3, "Mouse3", "MMB"),
    (sc::MOUSE4, "Mouse4", "Mouse4"),
    (sc::MOUSE5, "Mouse5", "Mouse5"),
    (sc::WHEEL_UP, "WheelUp", "Wheel Up"),
    (sc::WHEEL_DOWN, "WheelDown", "Wheel Down"),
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
    /// `layout=<id>` in `BOXON_KEY_BINDINGS` named no layout; `auto` is used.
    UnknownLayout(String),
    /// `preset=<id>` in `BOXON_KEY_BINDINGS` named no preset; `universal` is used.
    UnknownPreset(String),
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

/// The default keys of every action on `layout` (`Auto` is QWERTY) for `preset`,
/// given the `claimed` keys the user bound explicitly.
///
/// Positional defaults are the QWERTY positions. On [`BindingPreset::Legacy`],
/// a mnemonic default moves to the position labelled with its letter on `layout`,
/// unless that position is a positional default's, a `claimed` key, or a position
/// another mnemonic default stays on; then it keeps its QWERTY position.
/// On [`BindingPreset::Universal`], `Action::Y`'s secondary `Y` key follows the
/// `Y` label on QWERTZ (`0x2C`) unless `0x2C` is claimed.
fn default_table(layout: Layout, preset: BindingPreset, claimed: &[Scancode]) -> Vec<Vec<Scancode>> {
    let mut table: Vec<Vec<Scancode>> = Action::ALL
        .iter()
        .map(|a| a.default_keys_for(preset).to_vec())
        .collect();
    let layout = layout.resolve();
    if layout == Layout::Qwerty {
        return table;
    }
    if preset == BindingPreset::Universal {
        // On QWERTZ, the `Y` key sits at `0x2C` (unused by any Universal default).
        if layout == Layout::Qwertz && !claimed.contains(&sc::Z) {
            table[Action::Y.index()] = vec![sc::F, sc::Z];
        }
        return table;
    }
    let mnemonic: Vec<Action> = Action::ALL
        .into_iter()
        .filter(|a| a.default_kind() == DefaultKind::Mnemonic)
        .collect();
    let blocked: Vec<Scancode> = Action::ALL
        .into_iter()
        .filter(|a| a.default_kind() == DefaultKind::Positional)
        .flat_map(|a| a.default_keys_for(preset).iter().copied())
        .chain(claimed.iter().copied())
        .collect();
    // (action, label position on `layout`) for every mnemonic default whose
    // label is somewhere else than its QWERTY position.
    let mut moving: Vec<(Action, Scancode)> = mnemonic
        .iter()
        .filter_map(|&a| {
            let target = scancode_for_letter(a.mnemonic_letter()?, layout)?;
            (a.default_keys_for(preset) != [target] && !blocked.contains(&target))
                .then_some((a, target))
        })
        .collect();
    loop {
        let before = moving.len();
        let staying: Vec<Scancode> = mnemonic
            .iter()
            .filter(|a| !moving.iter().any(|(m, _)| m == *a))
            .flat_map(|a| a.default_keys_for(preset).iter().copied())
            .collect();
        let mut seen: Vec<Scancode> = Vec::new();
        moving.retain(|&(_, target)| {
            let keep = !staying.contains(&target) && !seen.contains(&target);
            seen.push(target);
            keep
        });
        if moving.len() == before {
            break;
        }
    }
    for (action, target) in moving {
        table[action.index()] = vec![target];
    }
    table
}

/// The keys of every action, on one layout and preset.
///
/// An action is either at its layout default (it follows the layout) or
/// *explicit*: the user bound, unbound or cleared it, and it keeps exactly
/// those scancodes whatever the layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bindings {
    keys: Vec<Vec<Scancode>>,
    /// Per action: the user's choice, not the layout's default.
    explicit: Vec<bool>,
    /// The layout the defaults were made for; never [`Layout::Auto`].
    layout: Layout,
    /// The binding preset the defaults follow (`#515`).
    preset: BindingPreset,
}

impl Default for Bindings {
    /// The QWERTY Universal PC defaults.
    fn default() -> Self {
        Bindings::defaults(Layout::Qwerty)
    }
}

impl Bindings {
    /// The Universal PC defaults of `layout` (`Auto` is QWERTY), nothing explicit.
    pub fn defaults(layout: Layout) -> Bindings {
        Bindings::defaults_with_preset(layout, BindingPreset::Universal)
    }

    /// The defaults of `layout` (`Auto` is QWERTY) for `preset`, nothing explicit.
    pub fn defaults_with_preset(layout: Layout, preset: BindingPreset) -> Bindings {
        let layout = layout.resolve();
        Bindings {
            keys: default_table(layout, preset, &[]),
            explicit: vec![false; Action::ALL.len()],
            layout,
            preset,
        }
    }

    /// The layout the defaults follow.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// The binding preset the defaults follow (`#515`).
    pub fn preset(&self) -> BindingPreset {
        self.preset
    }

    /// The keys bound to `action`, in slot order.
    pub fn keys(&self, action: Action) -> &[Scancode] {
        &self.keys[action.index()]
    }

    /// Whether the user chose `action`'s keys (they then never move with the
    /// layout). Rebinding a key to the one it already has still counts.
    pub fn is_explicit(&self, action: Action) -> bool {
        self.explicit[action.index()]
    }

    /// The default keys of `action` on this layout and preset (what a reset restores).
    pub fn default_keys_of(&self, action: Action) -> Vec<Scancode> {
        Bindings::defaults_with_preset(self.layout, self.preset).keys[action.index()].clone()
    }

    /// Whether `action` is at its default keys on this layout and preset.
    pub fn is_default_action(&self, action: Action) -> bool {
        self.keys(action) == self.default_keys_of(action)
    }

    /// Whether `action`'s layout default is another key than on QWERTY.
    pub fn default_moved(&self, action: Action) -> bool {
        self.default_keys_of(action) != action.default_keys_for(self.preset)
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

    /// Whether every action has the default keys of this layout and preset.
    pub fn is_default(&self) -> bool {
        self.keys == Bindings::defaults_with_preset(self.layout, self.preset).keys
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

    /// Re-derives every action that follows the layout from the keys the user
    /// holds explicitly. Run after anything that changes who is explicit.
    ///
    /// INVARIANT (#274): explicit keys are only ever changed by the user's own
    /// edit; a layout default that would land on one stays off it.
    fn refresh(&mut self) {
        let claimed: Vec<Scancode> = Action::ALL
            .into_iter()
            .filter(|&a| self.explicit[a.index()])
            .flat_map(|a| self.keys[a.index()].iter().copied())
            .collect();
        let table = default_table(self.layout, self.preset, &claimed);
        for a in Action::ALL {
            if !self.explicit[a.index()] {
                self.keys[a.index()] = table[a.index()].clone();
            }
        }
    }

    /// Binds `scancode` as key number `slot` of `action` (`slot` equal to the
    /// current count appends); the action is then explicit. A key another
    /// action uses is refused unless `replace`, which takes it away from that
    /// action (also explicit then) and returns it.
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
            self.explicit[other.index()] = true;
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
        self.explicit[action.index()] = true;
        self.refresh();
        Ok(displaced)
    }

    /// Removes key number `slot` of `action` (a no-op past the end); the
    /// action is then explicit.
    pub fn unbind(&mut self, action: Action, slot: usize) {
        let list = &mut self.keys[action.index()];
        if slot < list.len() {
            list.remove(slot);
            self.explicit[action.index()] = true;
            self.refresh();
        }
    }

    /// Gives `action` its default keys on this layout back (it follows the
    /// layout again), taking any of them from actions the user bound to them
    /// (a default can never be in conflict).
    pub fn reset_action(&mut self, action: Action) {
        let defaults = self.default_keys_of(action);
        for other in Action::ALL {
            if other != action && self.explicit[other.index()] {
                self.keys[other.index()].retain(|k| !defaults.contains(k));
            }
        }
        self.explicit[action.index()] = false;
        self.refresh();
    }

    /// Back to the defaults of this layout and preset for everything.
    pub fn reset_all(&mut self) {
        *self = Bindings::defaults_with_preset(self.layout, self.preset);
    }

    /// What the user chose, as persisted (scancodes only): the explicit
    /// actions. An action at its layout default is absent and follows the
    /// layout.
    pub fn to_overrides(&self) -> Overrides {
        Action::ALL
            .into_iter()
            .filter(|&a| self.is_explicit(a))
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

    /// Applies persisted `overrides` over the Universal PC defaults of `layout`.
    pub fn resolve(overrides: &Overrides, layout: Layout) -> Resolved {
        Bindings::resolve_with_preset(overrides, layout, BindingPreset::Universal)
    }

    /// Applies persisted `overrides` over the defaults of `layout` and `preset`
    /// (`Auto` is QWERTY; resolve it first to use the host's).
    pub fn resolve_with_preset(
        overrides: &Overrides,
        layout: Layout,
        preset: BindingPreset,
    ) -> Resolved {
        let mut bindings = Bindings::defaults_with_preset(layout, preset);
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
                    KeyEntry::Legacy(text) => parse_legacy(text, bindings.layout),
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
            bindings.explicit[action.index()] = true;
        }
        bindings.refresh();
        notes.extend(bindings.conflicts().into_iter().map(Note::Conflict));
        Resolved { bindings, notes }
    }

    /// Compact form for `BOXON_KEY_BINDINGS`: `preset=legacy;layout=azerty;action=11,e048;
    /// other=` (hex scancodes), omitting `preset` when `universal` and `layout`
    /// when `auto`.
    pub fn to_env_spec(&self, setting: Layout) -> String {
        let preset = (self.preset != BindingPreset::Universal)
            .then(|| format!("preset={}", self.preset.as_str()));
        let layout = (setting != Layout::Auto).then(|| format!("layout={}", setting.as_str()));
        let actions = Action::ALL
            .into_iter()
            .filter(|&a| self.is_explicit(a))
            .map(|a| {
                let keys: Vec<String> = self.keys(a).iter().map(|k| format!("{k:x}")).collect();
                format!("{}={}", a.id(), keys.join(","))
            });
        preset
            .into_iter()
            .chain(layout)
            .chain(actions)
            .collect::<Vec<_>>()
            .join(";")
    }

    /// Reads [`Bindings::to_env_spec`] (empty or blank = `universal` + `auto`
    /// defaults). `detect` is asked only for `auto`.
    pub fn from_env_spec(spec: &str, detect: impl FnOnce() -> Option<Layout>) -> Resolved {
        let mut overrides = Overrides::new();
        let mut notes = Vec::new();
        let mut setting = Layout::Auto;
        let mut preset = BindingPreset::Universal;
        for part in spec.split(';').map(str::trim).filter(|p| !p.is_empty()) {
            let Some((id, keys)) = part.split_once('=') else {
                notes.push(Note::UnknownAction(part.to_owned()));
                continue;
            };
            if id.trim() == "layout" {
                match Layout::try_parse(keys) {
                    Some(l) => setting = l,
                    None => notes.push(Note::UnknownLayout(keys.trim().to_owned())),
                }
                continue;
            }
            if id.trim() == "preset" {
                match BindingPreset::try_parse(keys) {
                    Some(p) => preset = p,
                    None => notes.push(Note::UnknownPreset(keys.trim().to_owned())),
                }
                continue;
            }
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
        let mut resolved =
            Bindings::resolve_with_preset(&overrides, setting.resolve_with(detect), preset);
        notes.append(&mut resolved.notes);
        resolved.notes = notes;
        resolved
    }
}

/// Reads one legacy or named token spelling: `vk:0x57`, `vk:87`, `sc:0x11`,
/// mouse token (`LMB`/`RMB`/`MMB`/`Mouse1..5`/`WheelUp`/`WheelDown`), or a
/// single letter / digit (a label).
fn parse_legacy(text: &str, layout: Layout) -> Option<Scancode> {
    let text = text.trim();
    match text.to_ascii_lowercase().as_str() {
        "lmb" | "mouse1" => return Some(sc::MOUSE1),
        "rmb" | "mouse2" => return Some(sc::MOUSE2),
        "mmb" | "mouse3" => return Some(sc::MOUSE3),
        "mouse4" => return Some(sc::MOUSE4),
        "mouse5" => return Some(sc::MOUSE5),
        "wheelup" | "wheel_up" => return Some(sc::WHEEL_UP),
        "wheeldown" | "wheel_down" => return Some(sc::WHEEL_DOWN),
        _ => {}
    }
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
        let defaults = Bindings::defaults_with_preset(Layout::Qwerty, BindingPreset::Legacy);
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
    fn universal_pc_defaults_and_mouse_tokens_515() {
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let b = Bindings::defaults(layout);
            assert_eq!(b.preset(), BindingPreset::Universal);
            assert!(b.conflicts().is_empty(), "{layout:?}");
            assert!(b.is_default());
            assert_eq!(b.keys(Action::RightTrigger), &[sc::MOUSE1]);
            assert_eq!(b.keys(Action::LeftTrigger), &[sc::MOUSE2]);
            assert_eq!(b.keys(Action::A), &[sc::SPACE, sc::ENTER]);
            assert_eq!(b.keys(Action::B), &[sc::C, sc::LCTRL]);
            assert_eq!(b.keys(Action::X), &[sc::R, sc::X]);
            assert_eq!(b.keys(Action::LeftStickClick), &[sc::LSHIFT]);
            assert_eq!(b.keys(Action::RightStickClick), &[sc::V, sc::MOUSE3]);
            assert_eq!(b.keys(Action::LeftShoulder), &[sc::Q, sc::MOUSE4]);
            assert_eq!(b.keys(Action::RightShoulder), &[sc::E, sc::MOUSE5]);
            assert_eq!(b.keys(Action::Menu), &[sc::ESC]);
            assert_eq!(b.keys(Action::View), &[sc::TAB, sc::M]);
            if layout == Layout::Qwertz {
                assert_eq!(b.keys(Action::Y), &[sc::F, sc::Z]);
            } else {
                assert_eq!(b.keys(Action::Y), &[sc::F, sc::Y]);
            }
        }
        assert!(is_mouse_code(sc::MOUSE1));
        assert!(is_mouse_code(sc::WHEEL_DOWN));
        assert!(!is_mouse_code(sc::SPACE));
        assert_eq!(label(sc::MOUSE1, Layout::Qwerty), "LMB");
        assert_eq!(label(sc::MOUSE2, Layout::Qwerty), "RMB");
        assert_eq!(label(sc::MOUSE3, Layout::Qwerty), "MMB");
        assert_eq!(from_dom_code("Mouse1"), Some(sc::MOUSE1));
        assert_eq!(from_dom_code("WheelUp"), Some(sc::WHEEL_UP));
        // Env spec round-trip with preset=legacy and mouse aliases.
        let legacy = Bindings::defaults_with_preset(Layout::Qwerty, BindingPreset::Legacy);
        assert_eq!(legacy.to_env_spec(Layout::Auto), "preset=legacy");
        let parsed = Bindings::from_env_spec("preset=legacy;right_trigger=LMB;left_trigger=RMB", || None);
        assert_eq!(parsed.bindings.preset(), BindingPreset::Legacy);
        assert_eq!(parsed.bindings.keys(Action::RightTrigger), &[sc::MOUSE1]);
        assert_eq!(parsed.bindings.keys(Action::LeftTrigger), &[sc::MOUSE2]);
        assert!(parsed.notes.is_empty(), "{:?}", parsed.notes);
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
            Bindings::from_env_spec("y=e01c", || None)
                .bindings
                .keys(Action::Y),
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
            Bindings::resolve(&written, Layout::Qwertz)
                .bindings
                .to_overrides(),
            written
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
            "left_stick_up = [\"vk:0x57\", 72]\nright_trigger = [\"P\"]\nbogus = [1]\n",
        )
        .unwrap();
        let r = Bindings::resolve(&mixed, Layout::Qwerty);
        assert_eq!(r.bindings.keys(Action::LeftStickUp), &[sc::W, 0x48]);
        assert_eq!(r.bindings.keys(Action::RightTrigger), &[0x19]);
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
        assert_eq!(b.bind(Action::B, 1, sc::C, false), Ok(None));
        assert_eq!(b.keys(Action::B), &[sc::C]);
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
        assert_eq!(b.to_env_spec(Layout::Auto), "");
    }

    #[test]
    fn env_spec_round_trips_and_defaults_are_empty() {
        let spec = |s: &str| Bindings::from_env_spec(s, || None);
        assert!(spec("").bindings.is_default());
        assert!(spec("  ;; ").bindings.is_default());
        let mut b = Bindings::default();
        b.bind(Action::LeftStickUp, 0, sc::UP, true).unwrap();
        b.bind(Action::DpadUp, 0, sc::W, false).unwrap();
        b.unbind(Action::Menu, 0);
        let text = b.to_env_spec(Layout::Auto);
        assert_eq!(text, "left_stick_up=e048;dpad_up=11;menu=");
        let r = spec(&text);
        assert_eq!(r.bindings, b);
        assert!(r.notes.is_empty(), "{:?}", r.notes);
        // Order is fixed by `Action::ALL`, so the spec is stable.
        assert_eq!(text, r.bindings.to_env_spec(Layout::Auto));
        // Garbage is reported, the rest still applies.
        let r = spec("nonsense;a=zz;x=2d");
        assert_eq!(r.bindings.keys(Action::X), &[0x2D]);
        assert_eq!(r.notes.len(), 2);
        // INVARIANT (#274): a typo never unbinds; only `a=` does.
        assert_eq!(r.bindings.keys(Action::A), Action::A.default_keys());
        for bad in ["a=zz", "a=3b", "a=0", "a=ffffff", "a=zz,3b"] {
            let r = spec(bad);
            assert_eq!(r.bindings.keys(Action::A), Action::A.default_keys(), "{bad}");
            assert!(!r.notes.is_empty(), "{bad}");
        }
        assert!(spec("a=").bindings.keys(Action::A).is_empty());
        assert_eq!(spec("a=zz,39").bindings.keys(Action::A), &[sc::SPACE]);
    }

    /// The setting travels in the spec: `auto` as nothing (a CLI run), an
    /// explicit layout as `layout=<id>`, and the host is asked only for `auto`.
    #[test]
    fn env_spec_carries_the_layout_setting() {
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let b = Bindings::defaults(layout);
            assert_eq!(b.to_env_spec(layout), format!("layout={}", layout.as_str()));
            let r = Bindings::from_env_spec(&b.to_env_spec(layout), || {
                panic!("an explicit layout never asks the host")
            });
            assert_eq!(r.bindings, b);
            assert_eq!(r.bindings.layout(), layout);
            assert!(r.notes.is_empty());
        }
        // `auto` is absent from the spec, so a run with and one without agree.
        let mut b = Bindings::defaults(Layout::Azerty);
        b.bind(Action::Menu, 0, 0x19, false).unwrap();
        assert_eq!(b.to_env_spec(Layout::Auto), "menu=19");
        assert_eq!(b.to_env_spec(Layout::Azerty), "layout=azerty;menu=19");
        let from_cli = Bindings::from_env_spec("", || Some(Layout::Qwertz));
        let from_launcher = Bindings::from_env_spec(
            &Bindings::defaults(Layout::Auto).to_env_spec(Layout::Auto),
            || Some(Layout::Qwertz),
        );
        assert_eq!(from_cli, from_launcher, "launcher on auto == CLI");
        assert_eq!(from_cli.bindings.layout(), Layout::Qwertz);
        // Not recognized, or `auto` written out: QWERTY / the host's.
        assert_eq!(
            Bindings::from_env_spec("", || None).bindings.layout(),
            Layout::Qwerty
        );
        assert_eq!(
            Bindings::from_env_spec("layout=auto", || Some(Layout::Azerty))
                .bindings
                .layout(),
            Layout::Azerty
        );
        let bad = Bindings::from_env_spec("layout=dvorak;a=39", || Some(Layout::Qwertz));
        assert_eq!(bad.notes, vec![Note::UnknownLayout("dvorak".into())]);
        assert_eq!(bad.bindings.layout(), Layout::Qwertz, "a bad id is auto");
        assert_eq!(
            Bindings::from_env_spec(" LAYOUT = AZERTY ", || None)
                .bindings
                .layout(),
            Layout::Qwerty,
            "the key is exact; only the value ignores case",
        );
        assert_eq!(
            Bindings::from_env_spec("layout= AZERTY ", || None)
                .bindings
                .layout(),
            Layout::Azerty
        );
        // An explicit Auto setting with a host that names Auto is still QWERTY.
        assert_eq!(
            Layout::Auto.resolve_with(|| Some(Layout::Auto)),
            Layout::Qwerty
        );
    }

    /// Every layout's default table is conflict-free and keeps the same
    /// physical keys for the positional actions (Legacy preset `#274`).
    #[test]
    fn default_tables_per_layout() {
        let qwerty = Bindings::defaults_with_preset(Layout::Qwerty, BindingPreset::Legacy);
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let b = Bindings::defaults_with_preset(layout, BindingPreset::Legacy);
            assert_eq!(b.layout(), layout);
            assert!(b.conflicts().is_empty(), "{layout:?}");
            assert!(b.is_default() && b.to_overrides().is_empty());
            for a in Action::ALL {
                assert!(b.keys(a).iter().all(|&k| !is_reserved(k)));
                assert!(!b.keys(a).is_empty(), "{a:?} {layout:?}");
                assert_eq!(
                    b.keys(a).len(),
                    a.default_keys_for(BindingPreset::Legacy).len()
                );
                if a.default_kind() == DefaultKind::Positional {
                    assert_eq!(b.keys(a), qwerty.keys(a), "{a:?} on {layout:?}");
                    assert!(!b.default_moved(a));
                }
                // The label on a default key is what the layout prints there.
                let _ = label(b.keys(a)[0], layout);
            }
        }
        // Auto is QWERTY until resolved.
        assert_eq!(
            Bindings::defaults_with_preset(Layout::Auto, BindingPreset::Legacy),
            qwerty
        );

        // AZERTY: positions as QWERTY (the Z label sits on the stick-up
        // position, which is positional), only the labels differ.
        let azerty = Bindings::defaults_with_preset(Layout::Azerty, BindingPreset::Legacy);
        for a in Action::ALL {
            assert_eq!(azerty.keys(a), qwerty.keys(a), "{a:?}");
        }
        assert_eq!(
            label(azerty.keys(Action::LeftStickUp)[0], Layout::Azerty),
            "Z"
        );
        assert_eq!(
            label(azerty.keys(Action::LeftStickLeft)[0], Layout::Azerty),
            "Q"
        );
        assert_eq!(
            label(azerty.keys(Action::LeftShoulder)[0], Layout::Azerty),
            "A"
        );
        assert_eq!(
            label(azerty.keys(Action::LeftTrigger)[0], Layout::Azerty),
            "W"
        );
        assert_eq!(label(azerty.keys(Action::Y)[0], Layout::Azerty), "Y");
        assert_eq!(label(azerty.keys(Action::X)[0], Layout::Azerty), "X");

        // QWERTZ: Y and Z swap positions with their labels; nothing else moves.
        let qwertz = Bindings::defaults_with_preset(Layout::Qwertz, BindingPreset::Legacy);
        assert_eq!(qwertz.keys(Action::Y), &[0x2C]);
        assert_eq!(qwertz.keys(Action::LeftTrigger), &[0x15]);
        assert_eq!(label(0x2C, Layout::Qwertz), "Y");
        assert_eq!(label(0x15, Layout::Qwertz), "Z");
        let moved: Vec<Action> = Action::ALL
            .into_iter()
            .filter(|&a| qwertz.keys(a) != qwerty.keys(a))
            .collect();
        assert_eq!(moved, [Action::Y, Action::LeftTrigger]);
        assert!(moved.iter().all(|&a| qwertz.default_moved(a)));
        assert!(!qwerty.default_moved(Action::Y));
        assert!(!azerty.default_moved(Action::LeftTrigger));
        // The mnemonic defaults carry their letter's label on every layout
        // where they could move; the left trigger stays put where it could not.
        for (action, ch) in [
            (Action::X, 'X'),
            (Action::Y, 'Y'),
            (Action::LeftTrigger, 'Z'),
        ] {
            assert_eq!(action.mnemonic_letter(), Some(ch));
            assert_eq!(
                label(qwertz.keys(action)[0], Layout::Qwertz),
                ch.to_string()
            );
            assert_eq!(
                label(qwerty.keys(action)[0], Layout::Qwerty),
                ch.to_string()
            );
        }
        assert_eq!(Action::LeftStickUp.mnemonic_letter(), None);
    }

    /// The classification is deliberate: pin it so a table edit is a decision.
    #[test]
    fn the_classification_table() {
        let mnemonic: Vec<Action> = Action::ALL
            .into_iter()
            .filter(|a| a.default_kind() == DefaultKind::Mnemonic)
            .collect();
        assert_eq!(mnemonic, [Action::X, Action::Y, Action::LeftTrigger]);
        assert_eq!(
            Action::ALL
                .into_iter()
                .filter(|a| a.default_kind() == DefaultKind::Positional)
                .count(),
            21
        );
        // Every mnemonic action in Legacy is a single letter key with a QWERTY label.
        for a in mnemonic {
            assert_eq!(a.default_keys_for(BindingPreset::Legacy).len(), 1);
            assert!(a.mnemonic_letter().is_some_and(|c| c.is_ascii_uppercase()));
        }
    }

    /// A user's rebind is a scancode: no layout change moves it, and a default
    /// never lands on it.
    #[test]
    fn rebinds_win_over_every_layout() {
        for from in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let mut b = Bindings::defaults_with_preset(from, BindingPreset::Legacy);
            b.bind(Action::LeftTrigger, 0, sc::SPACE, false).unwrap();
            b.bind(Action::Y, 0, 0x30, false).unwrap();
            b.bind(Action::LeftStickUp, 0, sc::UP, true).unwrap();
            let saved = b.to_overrides();
            assert_eq!(saved.len(), 4, "{from:?}: three rebinds and the taken key");
            for to in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
                let r = Bindings::resolve_with_preset(&saved, to, BindingPreset::Legacy);
                assert!(r.notes.is_empty(), "{from:?}->{to:?} {:?}", r.notes);
                for a in [
                    Action::LeftTrigger,
                    Action::Y,
                    Action::LeftStickUp,
                    Action::DpadUp,
                ] {
                    assert_eq!(r.bindings.keys(a), b.keys(a), "{a:?} {from:?}->{to:?}");
                    assert!(r.bindings.is_explicit(a));
                }
                assert_eq!(r.bindings.to_overrides(), saved);
                assert!(r.bindings.conflicts().is_empty());
            }
        }
    }

    /// Binding a key an action already has still pins it: the choice is the
    /// user's, so a later layout change does not move it.
    #[test]
    fn rebinding_to_the_default_key_pins_it() {
        let mut b = Bindings::defaults_with_preset(Layout::Qwerty, BindingPreset::Legacy);
        assert!(!b.is_explicit(Action::Y));
        b.bind(Action::Y, 0, sc::Y, false).unwrap();
        assert!(b.is_explicit(Action::Y) && b.is_default());
        assert_eq!(b.to_overrides().len(), 1);
        let on_qwertz =
            Bindings::resolve_with_preset(&b.to_overrides(), Layout::Qwertz, BindingPreset::Legacy)
                .bindings;
        assert_eq!(
            on_qwertz.keys(Action::Y),
            &[sc::Y],
            "pinned to the position"
        );
        assert!(!on_qwertz.is_default_action(Action::Y), "shown as modified");
        // LT still follows the label, and does not collide with the pinned Y.
        assert_eq!(
            on_qwertz.keys(Action::LeftTrigger),
            &[sc::Z],
            "Y holds 0x15"
        );
        assert!(on_qwertz.conflicts().is_empty());
        // An unpinned default follows.
        let free =
            Bindings::resolve_with_preset(&Overrides::new(), Layout::Qwertz, BindingPreset::Legacy)
                .bindings;
        assert_eq!(free.keys(Action::Y), &[sc::Z]);
    }

    /// Reset gives the layout's defaults, per action and for everything.
    #[test]
    fn reset_yields_the_layouts_defaults() {
        let mut b = Bindings::defaults_with_preset(Layout::Qwertz, BindingPreset::Legacy);
        b.bind(Action::Y, 0, sc::SPACE, false).unwrap();
        b.bind(Action::RightStickUp, 0, 0x2C, true).unwrap(); // takes Y's old key? it is free now
        b.unbind(Action::LeftTrigger, 0);
        assert!(!b.is_default());
        b.reset_action(Action::Y);
        assert_eq!(b.keys(Action::Y), &[0x2C], "the QWERTZ default, not 0x15");
        assert!(!b.is_explicit(Action::Y));
        assert!(
            b.keys(Action::RightStickUp).is_empty(),
            "the explicit holder lost the key the default needs"
        );
        b.reset_action(Action::LeftTrigger);
        assert_eq!(b.keys(Action::LeftTrigger), &[0x15]);
        b.reset_action(Action::RightStickUp);
        assert_eq!(b.keys(Action::RightStickUp), &[sc::I]);
        assert!(b.conflicts().is_empty());
        let mut all = Bindings::defaults(Layout::Azerty);
        all.bind(Action::Menu, 0, 0x19, false).unwrap();
        all.reset_all();
        assert!(all.is_default() && all.to_env_spec(Layout::Azerty) == "layout=azerty");
        assert_eq!(all.layout(), Layout::Azerty);
        assert_eq!(all, Bindings::defaults(Layout::Azerty));
    }

    /// A user key on a mnemonic default's label position keeps it from moving.
    #[test]
    fn a_default_never_lands_on_a_rebound_key() {
        // On QWERTY the user frees 0x2C... and parks the right stick on 0x15.
        let mut b = Bindings::defaults_with_preset(Layout::Qwerty, BindingPreset::Legacy);
        b.bind(Action::Y, 0, 0x30, false).unwrap(); // Y leaves 0x15
        b.bind(Action::RightStickUp, 0, sc::Y, false).unwrap(); // takes 0x15
        let saved = b.to_overrides();
        let r = Bindings::resolve_with_preset(&saved, Layout::Qwertz, BindingPreset::Legacy);
        // LT's label (Z) is 0x15, now the right stick's: LT keeps 0x2C.
        assert_eq!(r.bindings.keys(Action::LeftTrigger), &[sc::Z]);
        assert_eq!(r.bindings.keys(Action::RightStickUp), &[sc::Y]);
        assert!(r.bindings.conflicts().is_empty());
        assert!(r.notes.is_empty(), "{:?}", r.notes);
    }

    /// `auto` finds the layout from the five positions that tell them apart.
    #[test]
    fn auto_detection() {
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let probe = |sc: Scancode| letter(sc, layout);
            assert_eq!(Layout::detect(probe), Some(layout));
            // Case does not matter (a layout map reports lowercase).
            let lower = |sc: Scancode| letter(sc, layout).map(|c| c.to_ascii_lowercase());
            assert_eq!(Layout::detect(lower), Some(layout));
        }
        // No probe, or a host that reports nothing or something else.
        assert_eq!(Layout::detect(|_| None), None);
        assert_eq!(Layout::detect(|_| Some('x')), None);
        // Dvorak / Colemak-like: Q and W at home but Y position is not Y.
        let colemak = |sc: Scancode| match sc {
            0x10 => Some('Q'),
            0x11 => Some('W'),
            0x15 => Some('J'),
            0x1E => Some('A'),
            0x2C => Some('Z'),
            _ => None,
        };
        assert_eq!(Layout::detect(colemak), None);
        // Fallbacks: auto is the host's, QWERTY otherwise; explicit is itself.
        assert_eq!(Layout::Auto.resolve(), Layout::Qwerty);
        assert_eq!(
            Layout::Auto.resolve_with(|| Layout::detect(colemak)),
            Layout::Qwerty
        );
        assert_eq!(
            Layout::Auto.resolve_with(|| Layout::detect(|s| letter(s, Layout::Azerty))),
            Layout::Azerty
        );
        assert_eq!(
            Layout::Qwertz.resolve_with(|| Some(Layout::Azerty)),
            Layout::Qwertz
        );
        // Auto on an AZERTY host moves nothing but the labels; on QWERTZ the Y key.
        let host = Layout::detect(|s| letter(s, Layout::Qwertz));
        let auto = Bindings::defaults(Layout::Auto.resolve_with(|| host));
        assert_eq!(auto.keys(Action::Y), &[sc::F, 0x2C]);
    }

    /// Configs written before the layout moved defaults keep their meaning:
    /// the explicit scancodes stay, the unbound actions follow the layout.
    #[test]
    fn older_configs_keep_working() {
        let old: Overrides =
            toml::from_str("left_stick_up = [72]\nmenu = []\nright_trigger = [\"M\"]\n").unwrap();
        for (layout, m, y) in [
            (Layout::Qwerty, 0x32, 0x15),
            (Layout::Azerty, 0x27, 0x15),
            (Layout::Qwertz, 0x32, 0x2C),
        ] {
            let r = Bindings::resolve_with_preset(&old, layout, BindingPreset::Legacy);
            assert!(r.notes.is_empty(), "{layout:?}: {:?}", r.notes);
            assert_eq!(r.bindings.keys(Action::LeftStickUp), &[0x48]);
            assert!(r.bindings.keys(Action::Menu).is_empty());
            // A legacy label resolves by the layout; the rest follows it.
            assert_eq!(r.bindings.keys(Action::RightTrigger), &[m], "{layout:?}");
            assert_eq!(r.bindings.keys(Action::Y), &[y], "{layout:?}");
        }
    }
}

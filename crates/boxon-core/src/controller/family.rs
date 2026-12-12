//! Controller families (`#284`): which device a pad is, what its hardware
//! has, what Boxon drives of it, and its default layout.
//!
//! A family is resolved from the USB/Bluetooth vendor and product ids a pad
//! reports ([`Family::from_ids`]), else from its product name
//! ([`Family::from_name`], for user mapping lines and devices with ids not in
//! the table), else it is [`Family::Generic`]. The ids are the public
//! interoperability constants HID matching needs (device and vendor ids,
//! not title assets; see `docs/asset-policy.md`).
//!
//! A family names the *reported* identity: an 8BitDo pad in XInput mode
//! reports a Microsoft id and is read as an XInput pad, in Switch mode it
//! reports Nintendo's Pro Controller id and is read as one. A family with an
//! 8BitDo id is therefore one in D-input / Bluetooth mode.
//!
//! [`Family::hardware`] is what the device has; [`Family::support`] is what
//! Boxon does with each [`Feature`] on a [`Platform`] (the input backend a
//! run uses, `super::backend`), and why not when it does not (Rule 15: the
//! launcher shows the reason instead of a control that would do nothing).
//! Between native Windows and Wine's HID / XInput path one feature differs:
//! Xbox impulse triggers are driven through `Windows.Gaming.Input` on native
//! Windows and disabled where it is not used. Boxon's SDL3 unix library
//! (`#296`, [`Platform::Unixlib`]) reads pads natively on Linux and drives
//! what SDL3 reports and drives (see [`Family::support`]). Default layouts
//! are SDL mapping lines Boxon authors ([`BUILT_IN_MAPPINGS`]); XInput pads
//! need none.
//!
//! Threading: values only.

use super::sdl::{Database, Loaded};

/// A controller model, as far as Boxon tells them apart. Ids are persisted
/// (profile keys); never rename one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Family {
    XboxSeries,
    XboxOne,
    XboxElite,
    Xbox360,
    /// An XInput pad whose model is not known.
    XInput,
    DualSense,
    DualSenseEdge,
    DualShock4,
    DualShock3,
    SteamController,
    SteamDeck,
    EightBitDoUltimate,
    EightBitDoPro2,
    EightBitDoSn30Pro,
    SwitchPro,
    JoyConLeft,
    JoyConRight,
    RogAlly,
    LegionGo,
    /// Anything else; usable through a mapping line.
    Generic,
}

/// Which face-button labels a pad carries (prompt style and the Nintendo
/// A/B, X/Y swap follow it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaceLayout {
    Xbox,
    PlayStation,
    Nintendo,
}

/// How the HLE reads a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputPath {
    /// XInput slots (`XInputGetState`).
    XInput,
    /// Steam Input presents it as an XInput pad; Steam owns the device.
    SteamInput,
    /// Boxon's HID reader with a per-model report parser.
    Hid(HidDriver),
    /// Boxon's HID reader through a mapping line (built-in or the user's).
    Mapped,
}

/// Per-model HID report handling in the HLE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HidDriver {
    DualSense,
    DualShock4,
    DualShock3,
    /// Generic HID values plus subcommand output (player LEDs).
    Switch,
}

/// What a device has, regardless of what Boxon drives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hardware {
    pub rumble: bool,
    /// Motors in the triggers (Xbox One / Series impulse triggers).
    pub trigger_motors: bool,
    /// Adaptive trigger resistance (DualSense).
    pub adaptive_triggers: bool,
    pub lightbar: bool,
    pub player_leds: bool,
    pub touchpad: bool,
    pub trackpads: u8,
    pub paddles: u8,
    pub gyro: bool,
    pub capture: bool,
}

/// A per-device feature the launcher shows a state for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Feature {
    Input,
    Rumble,
    TriggerEffects,
    Lightbar,
    PlayerLeds,
    Touchpad,
    Paddles,
    Trackpads,
    Capture,
    Gyro,
    /// Stick calibration stored in the pad (`#297`, Switch pads' SPI flash).
    FactoryCalibration,
}

impl Feature {
    pub const ALL: [Feature; 11] = [
        Feature::Input,
        Feature::Rumble,
        Feature::TriggerEffects,
        Feature::Lightbar,
        Feature::PlayerLeds,
        Feature::Touchpad,
        Feature::Paddles,
        Feature::Trackpads,
        Feature::Capture,
        Feature::Gyro,
        Feature::FactoryCalibration,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Feature::Input => "input",
            Feature::Rumble => "rumble",
            Feature::TriggerEffects => "trigger_effects",
            Feature::Lightbar => "lightbar",
            Feature::PlayerLeds => "player_leds",
            Feature::Touchpad => "touchpad",
            Feature::Paddles => "paddles",
            Feature::Trackpads => "trackpads",
            Feature::Capture => "capture",
            Feature::Gyro => "gyro",
            Feature::FactoryCalibration => "factory_calibration",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Feature::Input => "Input",
            Feature::Rumble => "Rumble",
            Feature::TriggerEffects => "Trigger effects",
            Feature::Lightbar => "Lightbar",
            Feature::PlayerLeds => "Player LEDs",
            Feature::Touchpad => "Touchpad click",
            Feature::Paddles => "Back paddles",
            Feature::Trackpads => "Trackpads",
            Feature::Capture => "Capture / mic button",
            Feature::Gyro => "Motion sensors",
            Feature::FactoryCalibration => "Factory stick calibration",
        }
    }
}

/// The input path a run reads and drives pads with: the HLE is a Windows
/// process, native or under Wine / Proton (the launcher on Linux always runs
/// it under Wine). `super::backend::InputBackend::platform` maps the run's
/// backend to one; `boxon-hle` `sdl_pads::platform` is the run's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    /// Native Windows: XInput, HID and `Windows.Gaming.Input` (`native`).
    NativeWindows,
    /// XInput and HID through Windows APIs without `Windows.Gaming.Input`:
    /// Wine's translation under Wine / Proton, or `BOXON_INPUT_BACKEND=hid`.
    Wine,
    /// Under Wine with Boxon's native SDL3 library (`unixlib`, `#296`).
    Unixlib,
}

/// What Boxon does with a feature of a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    /// Boxon drives it (`note` qualifies, e.g. a transport).
    Driven { note: &'static str },
    /// The device has it; Boxon does not drive it, for `reason`.
    Disabled { reason: &'static str },
    /// The device does not have it.
    Absent,
}

const WGI_TRIGGER_MOTORS: &str =
    "impulse trigger motors through Windows.Gaming.Input, at the Trigger haptics strength";
const WINE_TRIGGER_MOTORS: &str = "on Wine's HID / XInput path (Wine has no Windows.Gaming.Input; BOXON_INPUT_BACKEND=hid does not use it) XInput has no trigger motors (Trigger haptics Off folds the trigger cues into the grip rumble)";
const SDL_TRIGGER_MOTORS: &str = "impulse trigger motors through SDL3 (SDL_RumbleGamepadTriggers) at the Trigger haptics strength where the connection has them (Bluetooth; over USB Linux's xpad driver gives SDL none): there the run logs \"trigger motors unavailable on this connection\" and the trigger cues fold into the grip rumble";
const SDL_INPUT: &str = "SDL3, natively on Linux (Wine's HID / XInput view is not read)";
const XINPUT_NO_EXTRAS: &str = "XInput does not report this control";
const STEAM_OWNS: &str =
    "Steam Input owns the device; configure it in Steam (the title sees Steam's XInput pad)";
const VENDOR_REMAPS: &str =
    "the pad or its vendor software maps these itself; they are not reported separately";
const NO_GYRO: &str = "the title's gamepad has no motion sensors";
const JOYCON_SIMPLE_STICK: &str = "over HID the Joy-Con stick is read in simple mode, where it is an 8-way hat with nothing to calibrate; the SDL3 backend reads it analog and calibrated";
const SWITCH_RUMBLE: &str =
    "HD rumble encoding is not implemented (cannot be verified byte-for-byte offline)";
const EDGE_PADDLES: &str =
    "the Edge's back-button report bits are not verified offline; remap them on the pad";
const DS_MIC_USB: &str = "the microphone button has no HID usage Boxon reads";
const XBOX360_LEDS: &str = "the XInput driver lights the ring quadrant for the slot itself";

impl Family {
    /// Every family, in display order.
    pub const ALL: [Family; 20] = [
        Family::XboxSeries,
        Family::XboxOne,
        Family::XboxElite,
        Family::Xbox360,
        Family::XInput,
        Family::DualSense,
        Family::DualSenseEdge,
        Family::DualShock4,
        Family::DualShock3,
        Family::SteamController,
        Family::SteamDeck,
        Family::EightBitDoUltimate,
        Family::EightBitDoPro2,
        Family::EightBitDoSn30Pro,
        Family::SwitchPro,
        Family::JoyConLeft,
        Family::JoyConRight,
        Family::RogAlly,
        Family::LegionGo,
        Family::Generic,
    ];

    /// The persisted id.
    pub fn id(self) -> &'static str {
        match self {
            Family::XboxSeries => "xbox_series",
            Family::XboxOne => "xbox_one",
            Family::XboxElite => "xbox_elite",
            Family::Xbox360 => "xbox_360",
            Family::XInput => "xinput",
            Family::DualSense => "dualsense",
            Family::DualSenseEdge => "dualsense_edge",
            Family::DualShock4 => "dualshock4",
            Family::DualShock3 => "dualshock3",
            Family::SteamController => "steam_controller",
            Family::SteamDeck => "steam_deck",
            Family::EightBitDoUltimate => "8bitdo_ultimate",
            Family::EightBitDoPro2 => "8bitdo_pro2",
            Family::EightBitDoSn30Pro => "8bitdo_sn30pro",
            Family::SwitchPro => "switch_pro",
            Family::JoyConLeft => "joycon_left",
            Family::JoyConRight => "joycon_right",
            Family::RogAlly => "rog_ally",
            Family::LegionGo => "legion_go",
            Family::Generic => "generic",
        }
    }

    pub fn from_id(id: &str) -> Option<Family> {
        Family::ALL.into_iter().find(|f| f.id() == id)
    }

    /// Human label for the launcher.
    pub fn label(self) -> &'static str {
        match self {
            Family::XboxSeries => "Xbox Series X|S controller",
            Family::XboxOne => "Xbox One controller",
            Family::XboxElite => "Xbox Elite controller",
            Family::Xbox360 => "Xbox 360 controller",
            Family::XInput => "XInput controller",
            Family::DualSense => "DualSense",
            Family::DualSenseEdge => "DualSense Edge",
            Family::DualShock4 => "DualShock 4",
            Family::DualShock3 => "DualShock 3",
            Family::SteamController => "Steam Controller",
            Family::SteamDeck => "Steam Deck controls",
            Family::EightBitDoUltimate => "8BitDo Ultimate",
            Family::EightBitDoPro2 => "8BitDo Pro 2",
            Family::EightBitDoSn30Pro => "8BitDo SN30 Pro / SF30 Pro",
            Family::SwitchPro => "Switch Pro Controller",
            Family::JoyConLeft => "Joy-Con (L)",
            Family::JoyConRight => "Joy-Con (R)",
            Family::RogAlly => "ROG Ally controls",
            Family::LegionGo => "Legion Go controls",
            Family::Generic => "Other controller",
        }
    }

    /// Launcher grouping.
    pub fn group(self) -> &'static str {
        match self {
            Family::XboxSeries
            | Family::XboxOne
            | Family::XboxElite
            | Family::Xbox360
            | Family::XInput => "Xbox",
            Family::DualSense | Family::DualSenseEdge | Family::DualShock4 | Family::DualShock3 => {
                "PlayStation"
            }
            Family::SteamController | Family::SteamDeck => "Valve",
            Family::EightBitDoUltimate | Family::EightBitDoPro2 | Family::EightBitDoSn30Pro => {
                "8BitDo"
            }
            Family::SwitchPro | Family::JoyConLeft | Family::JoyConRight => "Nintendo",
            Family::RogAlly | Family::LegionGo => "PC handheld",
            Family::Generic => "Generic",
        }
    }

    pub fn face_layout(self) -> FaceLayout {
        match self {
            Family::DualSense | Family::DualSenseEdge | Family::DualShock4 | Family::DualShock3 => {
                FaceLayout::PlayStation
            }
            Family::SwitchPro
            | Family::JoyConLeft
            | Family::JoyConRight
            | Family::EightBitDoPro2
            | Family::EightBitDoSn30Pro => FaceLayout::Nintendo,
            _ => FaceLayout::Xbox,
        }
    }

    /// How the HLE reads this family.
    pub fn input_path(self) -> InputPath {
        match self {
            Family::XboxSeries
            | Family::XboxOne
            | Family::XboxElite
            | Family::Xbox360
            | Family::XInput
            | Family::RogAlly
            | Family::LegionGo => InputPath::XInput,
            Family::SteamController | Family::SteamDeck => InputPath::SteamInput,
            Family::DualSense | Family::DualSenseEdge => InputPath::Hid(HidDriver::DualSense),
            Family::DualShock4 => InputPath::Hid(HidDriver::DualShock4),
            Family::DualShock3 => InputPath::Hid(HidDriver::DualShock3),
            Family::SwitchPro | Family::JoyConLeft | Family::JoyConRight => {
                InputPath::Hid(HidDriver::Switch)
            }
            Family::EightBitDoUltimate
            | Family::EightBitDoPro2
            | Family::EightBitDoSn30Pro
            | Family::Generic => InputPath::Mapped,
        }
    }

    /// Whether the HLE's HID reader takes this family (XInput and Steam
    /// Input families are left to XInput).
    pub fn read_over_hid(self) -> bool {
        matches!(self.input_path(), InputPath::Hid(_) | InputPath::Mapped)
    }

    /// What the device has.
    pub fn hardware(self) -> Hardware {
        let none = Hardware::default();
        let rumble = Hardware {
            rumble: true,
            ..none
        };
        match self {
            Family::XboxSeries => Hardware {
                trigger_motors: true,
                capture: true,
                ..rumble
            },
            Family::XboxOne => Hardware {
                trigger_motors: true,
                ..rumble
            },
            Family::XboxElite => Hardware {
                trigger_motors: true,
                paddles: 4,
                ..rumble
            },
            Family::Xbox360 => Hardware {
                player_leds: true,
                ..rumble
            },
            Family::XInput => rumble,
            Family::DualSense => Hardware {
                adaptive_triggers: true,
                lightbar: true,
                player_leds: true,
                touchpad: true,
                gyro: true,
                capture: true,
                ..rumble
            },
            Family::DualSenseEdge => Hardware {
                paddles: 2,
                ..Family::DualSense.hardware()
            },
            Family::DualShock4 => Hardware {
                lightbar: true,
                touchpad: true,
                gyro: true,
                ..rumble
            },
            Family::DualShock3 => Hardware {
                player_leds: true,
                gyro: true,
                ..rumble
            },
            Family::SteamController => Hardware {
                trackpads: 2,
                paddles: 2,
                gyro: true,
                ..rumble
            },
            Family::SteamDeck => Hardware {
                trackpads: 2,
                paddles: 4,
                gyro: true,
                ..rumble
            },
            Family::EightBitDoUltimate | Family::EightBitDoPro2 => Hardware {
                paddles: 2,
                ..rumble
            },
            Family::EightBitDoSn30Pro => rumble,
            Family::SwitchPro => Hardware {
                player_leds: true,
                gyro: true,
                capture: true,
                ..rumble
            },
            Family::JoyConLeft => Hardware {
                player_leds: true,
                gyro: true,
                capture: true,
                ..rumble
            },
            Family::JoyConRight => Hardware {
                player_leds: true,
                gyro: true,
                ..rumble
            },
            Family::RogAlly => Hardware {
                paddles: 2,
                ..rumble
            },
            Family::LegionGo => Hardware {
                paddles: 2,
                touchpad: true,
                gyro: true,
                ..rumble
            },
            Family::Generic => none,
        }
    }

    /// What Boxon does with `feature` on this family when the runtime runs on
    /// `platform`, and why not.
    ///
    /// INVARIANT (#284): every [`Support::Driven`] here has a runtime path in
    /// the HLE (XInput, `dualsense_output`, `hid_reports`, `wgi_triggers`, or
    /// the mapping engine) and a test; the launcher greys out everything else
    /// with the reason. Never mark a feature driven without its HLE path, and
    /// never drive impulse triggers under Wine (`wgi_triggers` never calls
    /// `Windows.Gaming.Input` there).
    ///
    /// INVARIANT (#296): under [`Platform::Unixlib`] every [`Support::Driven`]
    /// is an SDL3 path of `input-unix` wired through `boxon-hle` `sdl_pads`
    /// (a button bit into the remap, `OP_OUTPUT` / `OP_EFFECT` for output);
    /// gyro stays disabled because the title's gamepad reading has no motion
    /// fields, even though SDL3 reports the sensors.
    pub fn support(self, feature: Feature, platform: Platform) -> Support {
        if platform == Platform::Unixlib {
            return self.sdl_support(feature);
        }
        let hw = self.hardware();
        let driven = Support::Driven { note: "" };
        let disabled = |reason| Support::Disabled { reason };
        let path = self.input_path();
        match feature {
            Feature::Input => match path {
                InputPath::XInput => Support::Driven { note: "XInput" },
                InputPath::SteamInput => Support::Driven {
                    note: "through Steam Input's XInput pad",
                },
                InputPath::Hid(_) if matches!(self, Family::JoyConLeft | Family::JoyConRight) => {
                    Support::Driven {
                        note: "over HID with a mapping line from your database file",
                    }
                }
                InputPath::Hid(HidDriver::Switch) => Support::Driven {
                    note: "over HID; Bluetooth (USB needs a handshake Boxon does not send)",
                },
                InputPath::Hid(_) => Support::Driven { note: "over HID" },
                InputPath::Mapped if self == Family::Generic => Support::Driven {
                    note: "over HID with a mapping line from your database file",
                },
                InputPath::Mapped => Support::Driven {
                    note: "over HID (D-input mode) with a mapping line from your database file; XInput mode reads as an Xbox pad",
                },
            },
            Feature::Rumble if !hw.rumble => Support::Absent,
            Feature::Rumble => match path {
                InputPath::XInput => Support::Driven {
                    note: "two grip motors",
                },
                InputPath::SteamInput => Support::Driven {
                    note: "Steam plays XInput rumble",
                },
                InputPath::Hid(HidDriver::DualSense) => Support::Driven {
                    note: "grip motors",
                },
                InputPath::Hid(HidDriver::DualShock4 | HidDriver::DualShock3) => Support::Driven {
                    note: "two grip motors",
                },
                InputPath::Hid(HidDriver::Switch) => disabled(SWITCH_RUMBLE),
                InputPath::Mapped => disabled(
                    "in D-input mode the pad takes no rumble Boxon can send; use XInput mode",
                ),
            },
            Feature::TriggerEffects if hw.adaptive_triggers => Support::Driven {
                note: "adaptive trigger resistance",
            },
            Feature::TriggerEffects if hw.trigger_motors => match platform {
                Platform::NativeWindows => Support::Driven {
                    note: WGI_TRIGGER_MOTORS,
                },
                // `Unixlib` returned through `sdl_support` above.
                Platform::Wine | Platform::Unixlib => disabled(WINE_TRIGGER_MOTORS),
            },
            Feature::TriggerEffects => Support::Absent,
            Feature::Lightbar if hw.lightbar => driven,
            Feature::Lightbar => Support::Absent,
            Feature::PlayerLeds if !hw.player_leds => Support::Absent,
            Feature::PlayerLeds => match self {
                Family::Xbox360 => disabled(XBOX360_LEDS),
                Family::SwitchPro | Family::JoyConLeft | Family::JoyConRight => {
                    Support::Driven { note: "Bluetooth" }
                }
                _ => driven,
            },
            Feature::Touchpad if !hw.touchpad => Support::Absent,
            Feature::Touchpad => match path {
                InputPath::Hid(_) => Support::Driven {
                    note: "click, remappable",
                },
                _ => disabled(XINPUT_NO_EXTRAS),
            },
            Feature::Trackpads if hw.trackpads == 0 => Support::Absent,
            Feature::Trackpads => disabled(STEAM_OWNS),
            Feature::Paddles => match self {
                Family::Generic => Support::Driven {
                    note: "when the mapping line binds paddle1-4",
                },
                _ if hw.paddles == 0 => Support::Absent,
                Family::DualSenseEdge => disabled(EDGE_PADDLES),
                Family::SteamController | Family::SteamDeck => disabled(STEAM_OWNS),
                Family::XboxElite => disabled(
                    "XInput does not report paddles; the Elite applies its own paddle profile",
                ),
                _ => disabled(VENDOR_REMAPS),
            },
            Feature::Capture if !hw.capture => Support::Absent,
            Feature::Capture => match self {
                Family::SwitchPro | Family::JoyConLeft => Support::Driven { note: "remappable" },
                Family::DualSense | Family::DualSenseEdge => disabled(DS_MIC_USB),
                _ => disabled(XINPUT_NO_EXTRAS),
            },
            Feature::Gyro if hw.gyro => disabled(NO_GYRO),
            Feature::Gyro => Support::Absent,
            // INVARIANT (#297): read from SPI flash and applied by the HID
            // reader (`boxon-hle` `switch_hid`) only for the Switch Pro.
            Feature::FactoryCalibration => match self {
                Family::SwitchPro => Support::Driven {
                    note: "read from the pad's flash; Bluetooth",
                },
                Family::JoyConLeft | Family::JoyConRight => disabled(JOYCON_SIMPLE_STICK),
                _ => Support::Absent,
            },
        }
    }

    /// [`Family::support`] under Boxon's SDL3 unix library (`#296`): SDL3
    /// reports every pad as an Xbox-layout gamepad with paddles, the
    /// microphone / share / capture button (`misc1`) and the touchpad click,
    /// which reach the title through the remap; output is what SDL drives.
    fn sdl_support(self, feature: Feature) -> Support {
        let hw = self.hardware();
        let disabled = |reason| Support::Disabled { reason };
        let steam = self.input_path() == InputPath::SteamInput;
        match feature {
            Feature::Input if steam => Support::Driven {
                note: "through Steam Input's virtual pad, read by SDL3",
            },
            Feature::Input if self == Family::Generic => Support::Driven {
                note: "SDL3 with its own controller database and the Linux lines of your mapping file",
            },
            Feature::Input => Support::Driven { note: SDL_INPUT },
            Feature::Rumble if !hw.rumble => Support::Absent,
            Feature::Rumble if steam => Support::Driven {
                note: "Steam plays its virtual pad's rumble",
            },
            Feature::Rumble => Support::Driven {
                note: "through SDL3, where its driver for the pad takes rumble",
            },
            Feature::TriggerEffects if hw.adaptive_triggers => Support::Driven {
                note: "adaptive trigger resistance (DualSense effect packets through SDL3)",
            },
            Feature::TriggerEffects if hw.trigger_motors => Support::Driven {
                note: SDL_TRIGGER_MOTORS,
            },
            Feature::TriggerEffects => Support::Absent,
            Feature::Lightbar if hw.lightbar => Support::Driven {
                note: "through SDL3",
            },
            Feature::Lightbar => Support::Absent,
            Feature::PlayerLeds if !hw.player_leds => Support::Absent,
            Feature::PlayerLeds if self == Family::Xbox360 => disabled(XBOX360_LEDS),
            Feature::PlayerLeds if hw.adaptive_triggers => Support::Driven {
                note: "in the DualSense effect packet",
            },
            Feature::PlayerLeds => Support::Driven {
                note: "SDL3 player index",
            },
            Feature::Touchpad if !hw.touchpad => Support::Absent,
            Feature::Touchpad => Support::Driven {
                note: "click, remappable",
            },
            Feature::Trackpads if hw.trackpads == 0 => Support::Absent,
            Feature::Trackpads => disabled(STEAM_OWNS),
            Feature::Paddles => match self {
                Family::Generic => Support::Driven {
                    note: "when the mapping line binds paddle1-4",
                },
                _ if hw.paddles == 0 => Support::Absent,
                Family::SteamController | Family::SteamDeck => disabled(STEAM_OWNS),
                Family::XboxElite | Family::DualSenseEdge => Support::Driven {
                    note: "remappable, as SDL3 reports them",
                },
                _ => disabled(VENDOR_REMAPS),
            },
            Feature::Capture if !hw.capture => Support::Absent,
            Feature::Capture => Support::Driven {
                note: match self {
                    Family::DualSense | Family::DualSenseEdge => "microphone button, remappable",
                    Family::XboxSeries => "share button, remappable",
                    _ => "remappable",
                },
            },
            Feature::Gyro if hw.gyro => disabled(NO_GYRO),
            Feature::Gyro => Support::Absent,
            // INVARIANT (#297): SDL3 applies it; Boxon never applies it again.
            Feature::FactoryCalibration => match self {
                Family::SwitchPro | Family::JoyConLeft | Family::JoyConRight => Support::Driven {
                    note: "applied by SDL3 (not applied again)",
                },
                _ => Support::Absent,
            },
        }
    }

    /// The family for reported vendor and product ids.
    pub fn from_ids(vendor: u16, product: u16) -> Option<Family> {
        IDS.iter()
            .find(|&&(v, p, _)| v == vendor && p == product)
            .map(|&(_, _, family)| family)
    }

    /// The family a product name suggests (case ignored); for mapping lines
    /// and devices whose ids are not in the table.
    pub fn from_name(name: &str) -> Option<Family> {
        let name = name.to_ascii_lowercase();
        NAMES
            .iter()
            .find(|(needles, _)| needles.iter().all(|n| name.contains(n)))
            .map(|&(_, family)| family)
    }

    /// Ids first, then the name, else [`Family::Generic`].
    pub fn resolve(vendor: u16, product: u16, name: &str) -> Family {
        Family::from_ids(vendor, product)
            .or_else(|| Family::from_name(name))
            .unwrap_or(Family::Generic)
    }
}

/// Vendor ids.
pub mod vendor {
    pub const MICROSOFT: u16 = 0x045e;
    pub const SONY: u16 = 0x054c;
    pub const NINTENDO: u16 = 0x057e;
    pub const VALVE: u16 = 0x28de;
    pub const EIGHTBITDO: u16 = 0x2dc8;
    pub const ASUS: u16 = 0x0b05;
    pub const LENOVO: u16 = 0x17ef;
}

/// Reported (vendor, product) -> family.
const IDS: &[(u16, u16, Family)] = {
    use vendor::*;
    &[
        (MICROSOFT, 0x028e, Family::Xbox360),
        (MICROSOFT, 0x028f, Family::Xbox360),
        (MICROSOFT, 0x0719, Family::Xbox360),
        (MICROSOFT, 0x02d1, Family::XboxOne),
        (MICROSOFT, 0x02dd, Family::XboxOne),
        (MICROSOFT, 0x02e0, Family::XboxOne),
        (MICROSOFT, 0x02ea, Family::XboxOne),
        (MICROSOFT, 0x0b20, Family::XboxOne),
        (MICROSOFT, 0x02e3, Family::XboxElite),
        (MICROSOFT, 0x0b00, Family::XboxElite),
        (MICROSOFT, 0x0b05, Family::XboxElite),
        (MICROSOFT, 0x0b22, Family::XboxElite),
        (MICROSOFT, 0x0b12, Family::XboxSeries),
        (MICROSOFT, 0x0b13, Family::XboxSeries),
        (SONY, 0x0268, Family::DualShock3),
        (SONY, 0x05c4, Family::DualShock4),
        (SONY, 0x09cc, Family::DualShock4),
        (SONY, 0x0ba0, Family::DualShock4),
        (SONY, 0x0ce6, Family::DualSense),
        (SONY, 0x0df2, Family::DualSenseEdge),
        (VALVE, 0x1102, Family::SteamController),
        (VALVE, 0x1106, Family::SteamController),
        (VALVE, 0x1142, Family::SteamController),
        (VALVE, 0x1205, Family::SteamDeck),
        // Steam Input's virtual pad: an XInput pad standing for a physical
        // one Steam reads (`host::STEAM_VIRTUAL_PAD`).
        (VALVE, 0x11ff, Family::XInput),
        (NINTENDO, 0x2006, Family::JoyConLeft),
        (NINTENDO, 0x2007, Family::JoyConRight),
        (NINTENDO, 0x2009, Family::SwitchPro),
        (EIGHTBITDO, 0x6000, Family::EightBitDoSn30Pro),
        (EIGHTBITDO, 0x6001, Family::EightBitDoSn30Pro),
        (EIGHTBITDO, 0x6100, Family::EightBitDoSn30Pro),
        (EIGHTBITDO, 0x6101, Family::EightBitDoSn30Pro),
        (EIGHTBITDO, 0x6003, Family::EightBitDoPro2),
        (EIGHTBITDO, 0x6006, Family::EightBitDoPro2),
        (EIGHTBITDO, 0x6012, Family::EightBitDoUltimate),
        (ASUS, 0x1abe, Family::RogAlly),
        (ASUS, 0x1b4c, Family::RogAlly),
        (LENOVO, 0x6182, Family::LegionGo),
    ]
};

/// Product-name keywords (all must appear) -> family, most specific first.
const NAMES: &[(&[&str], Family)] = &[
    (&["dualsense", "edge"], Family::DualSenseEdge),
    (&["dualsense"], Family::DualSense),
    (&["ps5"], Family::DualSense),
    (&["dualshock 4"], Family::DualShock4),
    (&["ps4"], Family::DualShock4),
    (&["dualshock 3"], Family::DualShock3),
    (&["ps3"], Family::DualShock3),
    (&["sixaxis"], Family::DualShock3),
    (&["xbox", "elite"], Family::XboxElite),
    (&["xbox", "series"], Family::XboxSeries),
    (&["xbox one"], Family::XboxOne),
    (&["xbox 360"], Family::Xbox360),
    (&["steam deck"], Family::SteamDeck),
    (&["steam controller"], Family::SteamController),
    (&["8bitdo", "ultimate"], Family::EightBitDoUltimate),
    (&["8bitdo", "pro 2"], Family::EightBitDoPro2),
    (&["sn30 pro"], Family::EightBitDoSn30Pro),
    (&["sf30 pro"], Family::EightBitDoSn30Pro),
    (&["joy-con (l)"], Family::JoyConLeft),
    (&["joy-con (r)"], Family::JoyConRight),
    (&["switch", "pro controller"], Family::SwitchPro),
    (&["rog ally"], Family::RogAlly),
    (&["legion go"], Family::LegionGo),
];

/// The default layouts Boxon reads HID pads with, in SDL's format and
/// written for this project (not copied from any database). Each maps the
/// raw state the HLE builds for that model to Xbox positions: the bottom
/// face button is `a` on every pad (Nintendo labels follow
/// `ControllerSettings::nintendo_labels`).
///
/// * DualSense / Edge / DualShock 4: button usages 1-14 (square, cross,
///   circle, triangle, L1, R1, L2, R2, create, options, L3, R3, PS,
///   touchpad), axes X, Y, Z, Rx (L2), Ry (R2), Rz, hat 0. `hidpad.rs`
///   reads DualSense usages; `hid_reports::ds4_input` builds the same state.
/// * DualShock 3: `hid_reports::ds3_input`'s order: bits of bytes 2-4
///   (select, L3, R3, start, up, right, down, left, L2, R2, L1, R1,
///   triangle, circle, cross, square, PS), axes LX, LY, RX, RY, L2, R2.
/// * Switch Pro (Bluetooth simple HID): button usages 1-14 (B, A, Y, X, L,
///   R, ZL, ZR, minus, plus, L-stick, R-stick, home, capture), axes X, Y,
///   Rx, Ry, hat 0.
pub const BUILT_IN_MAPPINGS: &str = "\
# Boxon's own default layouts (#284). A user file (BOXON_PAD_DB) overrides any line.
030000004c050000e60c000000000000,DualSense (Boxon),a:b1,b:b2,x:b0,y:b3,leftshoulder:b4,rightshoulder:b5,lefttrigger:a3,righttrigger:a4,back:b8,start:b9,leftstick:b10,rightstick:b11,guide:b12,touchpad:b13,leftx:a0,lefty:a1,rightx:a2,righty:a5,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,
030000004c050000f20d000000000000,DualSense Edge (Boxon),a:b1,b:b2,x:b0,y:b3,leftshoulder:b4,rightshoulder:b5,lefttrigger:a3,righttrigger:a4,back:b8,start:b9,leftstick:b10,rightstick:b11,guide:b12,touchpad:b13,leftx:a0,lefty:a1,rightx:a2,righty:a5,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,
030000004c050000c405000000000000,DualShock 4 (Boxon),a:b1,b:b2,x:b0,y:b3,leftshoulder:b4,rightshoulder:b5,lefttrigger:a3,righttrigger:a4,back:b8,start:b9,leftstick:b10,rightstick:b11,guide:b12,touchpad:b13,leftx:a0,lefty:a1,rightx:a2,righty:a5,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,
030000004c050000cc09000000000000,DualShock 4 v2 (Boxon),a:b1,b:b2,x:b0,y:b3,leftshoulder:b4,rightshoulder:b5,lefttrigger:a3,righttrigger:a4,back:b8,start:b9,leftstick:b10,rightstick:b11,guide:b12,touchpad:b13,leftx:a0,lefty:a1,rightx:a2,righty:a5,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,
030000004c050000a00b000000000000,DualShock 4 adapter (Boxon),a:b1,b:b2,x:b0,y:b3,leftshoulder:b4,rightshoulder:b5,lefttrigger:a3,righttrigger:a4,back:b8,start:b9,leftstick:b10,rightstick:b11,guide:b12,touchpad:b13,leftx:a0,lefty:a1,rightx:a2,righty:a5,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,
030000004c0500006802000000000000,DualShock 3 (Boxon),a:b14,b:b13,x:b15,y:b12,back:b0,leftstick:b1,rightstick:b2,start:b3,dpup:b4,dpright:b5,dpdown:b6,dpleft:b7,leftshoulder:b10,rightshoulder:b11,guide:b16,lefttrigger:a4,righttrigger:a5,leftx:a0,lefty:a1,rightx:a2,righty:a3,platform:Windows,
030000007e0500000920000000000000,Switch Pro Controller (Boxon),a:b0,b:b1,x:b2,y:b3,leftshoulder:b4,rightshoulder:b5,lefttrigger:b6,righttrigger:b7,back:b8,start:b9,leftstick:b10,rightstick:b11,guide:b12,misc1:b13,leftx:a0,lefty:a1,rightx:a2,righty:a3,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,platform:Windows,
";

/// [`BUILT_IN_MAPPINGS`] as a database (Windows lines: the HLE runs as a
/// Windows process).
pub fn built_in() -> Database {
    let Loaded {
        database, errors, ..
    } = Database::parse(BUILT_IN_MAPPINGS, Some("Windows"));
    debug_assert!(errors.is_empty(), "{errors:?}");
    database
}

#[cfg(test)]
mod tests {
    use super::super::sdl::{Bus, Guid, Ids, RawState, hat_bits};
    use super::super::{Axis, Control};
    use super::*;

    #[test]
    fn ids_resolve_every_target_family() {
        use vendor::*;
        let cases = [
            (MICROSOFT, 0x0b12, Family::XboxSeries),
            (MICROSOFT, 0x0b13, Family::XboxSeries),
            (MICROSOFT, 0x02ea, Family::XboxOne),
            (MICROSOFT, 0x0b00, Family::XboxElite),
            (MICROSOFT, 0x028e, Family::Xbox360),
            (SONY, 0x0ce6, Family::DualSense),
            (SONY, 0x0df2, Family::DualSenseEdge),
            (SONY, 0x09cc, Family::DualShock4),
            (SONY, 0x0268, Family::DualShock3),
            (VALVE, 0x1102, Family::SteamController),
            (VALVE, 0x1205, Family::SteamDeck),
            (EIGHTBITDO, 0x6012, Family::EightBitDoUltimate),
            (EIGHTBITDO, 0x6003, Family::EightBitDoPro2),
            (EIGHTBITDO, 0x6001, Family::EightBitDoSn30Pro),
            (NINTENDO, 0x2009, Family::SwitchPro),
            (NINTENDO, 0x2006, Family::JoyConLeft),
            (NINTENDO, 0x2007, Family::JoyConRight),
            (ASUS, 0x1abe, Family::RogAlly),
            (LENOVO, 0x6182, Family::LegionGo),
        ];
        for (v, p, family) in cases {
            assert_eq!(Family::from_ids(v, p), Some(family), "{v:04x}:{p:04x}");
            assert_eq!(Family::resolve(v, p, ""), family);
        }
        assert_eq!(Family::from_ids(SONY, 0x0001), None);
        // No two table rows claim the same ids.
        for (i, a) in IDS.iter().enumerate() {
            assert!(
                IDS[i + 1..].iter().all(|b| (a.0, a.1) != (b.0, b.1)),
                "{a:?}"
            );
        }
    }

    #[test]
    fn names_resolve_when_ids_are_unknown() {
        for (name, family) in [
            ("DualSense Edge Wireless Controller", Family::DualSenseEdge),
            ("Sony DualSense", Family::DualSense),
            ("PS4 Controller", Family::DualShock4),
            ("PS3 Controller", Family::DualShock3),
            ("Xbox Series X Controller", Family::XboxSeries),
            ("Xbox Elite Wireless Controller Series 2", Family::XboxElite),
            ("Steam Deck", Family::SteamDeck),
            ("8BitDo Ultimate Wireless", Family::EightBitDoUltimate),
            ("8BitDo Pro 2", Family::EightBitDoPro2),
            ("8BitDo SN30 Pro", Family::EightBitDoSn30Pro),
            ("Nintendo Switch Pro Controller", Family::SwitchPro),
            ("Joy-Con (L)", Family::JoyConLeft),
            ("ROG Ally", Family::RogAlly),
        ] {
            assert_eq!(Family::from_name(name), Some(family), "{name}");
        }
        assert_eq!(Family::resolve(1, 2, "Some Arcade Stick"), Family::Generic);
        // Ids win over the name.
        assert_eq!(
            Family::resolve(vendor::SONY, 0x0ce6, "Xbox 360"),
            Family::DualSense
        );
    }

    #[test]
    fn ids_and_labels_round_trip() {
        for f in Family::ALL {
            assert_eq!(Family::from_id(f.id()), Some(f));
            assert!(!f.label().is_empty() && !f.group().is_empty());
        }
    }

    #[test]
    fn capability_flags_per_family() {
        let ds = Family::DualSense.hardware();
        assert!(ds.adaptive_triggers && ds.lightbar && ds.player_leds && ds.touchpad);
        assert_eq!(Family::DualSenseEdge.hardware().paddles, 2);
        let ds4 = Family::DualShock4.hardware();
        assert!(ds4.lightbar && ds4.touchpad && !ds4.player_leds && !ds4.adaptive_triggers);
        let ds3 = Family::DualShock3.hardware();
        assert!(ds3.player_leds && ds3.rumble && !ds3.lightbar);
        assert!(Family::XboxSeries.hardware().trigger_motors);
        assert_eq!(Family::XboxElite.hardware().paddles, 4);
        assert_eq!(Family::SteamDeck.hardware().trackpads, 2);
        assert!(Family::SwitchPro.hardware().player_leds);
        assert_eq!(Family::Generic.hardware(), Hardware::default());
    }

    /// Rule 15: what the device has is either driven or disabled with a
    /// reason, never silently nothing; what it lacks is `Absent`.
    #[test]
    fn every_feature_is_driven_disabled_with_a_reason_or_absent() {
        for (f, platform) in Family::ALL.into_iter().flat_map(|f| {
            [Platform::NativeWindows, Platform::Wine, Platform::Unixlib].map(|p| (f, p))
        }) {
            assert!(
                matches!(f.support(Feature::Input, platform), Support::Driven { .. }),
                "{f:?} input"
            );
            for feature in Feature::ALL {
                match f.support(feature, platform) {
                    Support::Disabled { reason } => assert!(reason.len() > 10, "{f:?} {feature:?}"),
                    Support::Absent => {
                        let hw = f.hardware();
                        let has = match feature {
                            Feature::Rumble => hw.rumble,
                            Feature::Lightbar => hw.lightbar,
                            Feature::PlayerLeds => hw.player_leds,
                            Feature::Touchpad => hw.touchpad,
                            Feature::Trackpads => hw.trackpads > 0,
                            Feature::Capture => hw.capture,
                            Feature::Gyro => hw.gyro,
                            Feature::TriggerEffects => hw.trigger_motors || hw.adaptive_triggers,
                            Feature::Paddles => hw.paddles > 0,
                            Feature::Input => true,
                            Feature::FactoryCalibration => matches!(
                                f,
                                Family::SwitchPro | Family::JoyConLeft | Family::JoyConRight
                            ),
                        };
                        assert!(!has, "{f:?} has {feature:?} but calls it absent");
                    }
                    Support::Driven { .. } => {}
                }
            }
        }
        // The specific promises the HLE keeps.
        let wine = Platform::Wine;
        assert!(matches!(
            Family::DualShock4.support(Feature::Lightbar, wine),
            Support::Driven { .. }
        ));
        assert!(matches!(
            Family::DualShock3.support(Feature::PlayerLeds, wine),
            Support::Driven { .. }
        ));
        assert!(matches!(
            Family::SwitchPro.support(Feature::Rumble, wine),
            Support::Disabled { .. }
        ));
        assert!(matches!(
            Family::SteamDeck.support(Feature::Trackpads, wine),
            Support::Disabled { .. }
        ));
    }

    /// Impulse triggers: driven through `Windows.Gaming.Input` on native
    /// Windows for every pad with trigger motors, disabled with the reason
    /// under Wine; the platform changes nothing else.
    #[test]
    fn impulse_triggers_follow_the_platform() {
        for f in Family::ALL {
            for feature in Feature::ALL {
                let (native, wine) = (
                    f.support(feature, Platform::NativeWindows),
                    f.support(feature, Platform::Wine),
                );
                if feature == Feature::TriggerEffects && f.hardware().trigger_motors {
                    assert!(
                        matches!(native, Support::Driven { note } if note.contains("Windows.Gaming.Input")),
                        "{f:?}"
                    );
                    assert!(
                        matches!(wine, Support::Disabled { reason } if reason.contains("Wine")),
                        "{f:?}"
                    );
                } else {
                    assert_eq!(native, wine, "{f:?} {feature:?}");
                }
            }
        }
        let with_motors: Vec<Family> = Family::ALL
            .into_iter()
            .filter(|f| f.hardware().trigger_motors)
            .collect();
        assert_eq!(
            with_motors,
            [Family::XboxSeries, Family::XboxOne, Family::XboxElite]
        );
        // The DualSense keeps its adaptive triggers on both.
        assert!(matches!(
            Family::DualSense.support(Feature::TriggerEffects, Platform::Wine),
            Support::Driven { .. }
        ));
    }

    /// `#296`: what the SDL3 unix library drives that Wine's HID / XInput
    /// path does not, and what stays disabled (gyro: no field in the title's
    /// gamepad reading).
    #[test]
    fn the_sdl3_library_drives_what_wine_hid_cannot() {
        let (sdl, wine) = (Platform::Unixlib, Platform::Wine);
        let driven = |f: Family, feature| matches!(f.support(feature, sdl), Support::Driven { .. });
        for f in [Family::XboxSeries, Family::XboxOne, Family::XboxElite] {
            assert!(matches!(
                f.support(Feature::TriggerEffects, sdl),
                Support::Driven { note } if note.contains("SDL_RumbleGamepadTriggers")
                    && note.contains("trigger motors unavailable on this connection")
                    && note.contains("fold into the grip rumble")
            ));
            assert!(matches!(
                f.support(Feature::TriggerEffects, wine),
                Support::Disabled { .. }
            ));
        }
        assert!(driven(Family::DualSense, Feature::Capture), "mic button");
        assert!(matches!(
            Family::DualSense.support(Feature::Capture, wine),
            Support::Disabled { .. }
        ));
        assert!(driven(Family::XboxSeries, Feature::Capture), "share button");
        assert!(driven(Family::XboxElite, Feature::Paddles));
        assert!(driven(Family::DualSenseEdge, Feature::Paddles));
        assert!(
            driven(Family::SwitchPro, Feature::Rumble),
            "SDL encodes HD rumble"
        );
        assert!(driven(Family::DualSense, Feature::TriggerEffects));
        for f in Family::ALL {
            assert!(driven(f, Feature::Input), "{f:?}");
            if f.hardware().gyro {
                assert!(matches!(
                    f.support(Feature::Gyro, sdl),
                    Support::Disabled { reason } if reason == NO_GYRO
                ));
            }
        }
        assert!(matches!(
            Family::SteamDeck.support(Feature::Paddles, sdl),
            Support::Disabled { reason } if reason == STEAM_OWNS
        ));
        assert!(matches!(
            Family::Xbox360.support(Feature::PlayerLeds, sdl),
            Support::Disabled { .. }
        ));
    }

    fn mapped(family_ids: (u16, u16), raw: &RawState) -> super::super::LogicalPad {
        let guid = Guid::from_ids(Ids {
            bus: Bus::Bluetooth,
            vendor: family_ids.0,
            product: family_ids.1,
            version: 0x0100,
        });
        built_in()
            .lookup(guid)
            .unwrap_or_else(|| panic!("{family_ids:x?} has a built-in line"))
            .apply(raw)
    }

    /// Per-family default layouts: the bottom face button is `a`, sticks and
    /// triggers land on the right axes, the extras on their controls.
    #[test]
    fn built_in_layouts_put_each_family_in_xbox_positions() {
        let built = built_in();
        assert_eq!(built.len(), 7);
        let press = |indices: &[u8]| {
            let mut raw = RawState {
                axes: vec![0.0, 0.0, 0.0, -1.0, -1.0, 0.0],
                hats: vec![0],
                ..RawState::default()
            };
            for &i in indices {
                raw.press(i);
            }
            raw
        };
        for ids in [
            (0x054c, 0x0ce6),
            (0x054c, 0x0df2),
            (0x054c, 0x05c4),
            (0x054c, 0x09cc),
            (0x054c, 0x0ba0),
        ] {
            let pad = mapped(ids, &press(&[1, 12, 13]));
            assert!(pad.is_pressed(Control::A), "cross is the bottom button");
            assert!(pad.is_pressed(Control::Guide) && pad.is_pressed(Control::Touchpad));
            assert_eq!(pad.axis(Axis::LeftTrigger), 0.0);
            let mut raw = press(&[0]);
            raw.axes = vec![0.0, 1.0, 0.0, 1.0, -1.0, -1.0];
            raw.hats = vec![hat_bits(4)];
            let pad = mapped(ids, &raw);
            assert!(pad.is_pressed(Control::X) && pad.is_pressed(Control::DpDown));
            assert_eq!(pad.axis(Axis::LeftY), -1.0);
            assert_eq!(pad.axis(Axis::RightY), 1.0, "Rz is the right stick's Y");
            assert_eq!(pad.axis(Axis::LeftTrigger), 1.0, "Rx is L2");
        }
        // DualShock 3: cross is bit 14, PS bit 16, d-pad bits 4-7.
        let mut raw = press(&[14, 16, 5]);
        raw.axes = vec![0.0, 0.0, 0.0, 0.0, 1.0, -1.0];
        let pad = mapped((0x054c, 0x0268), &raw);
        assert!(pad.is_pressed(Control::A) && pad.is_pressed(Control::Guide));
        assert!(pad.is_pressed(Control::DpRight));
        assert_eq!(
            (pad.axis(Axis::LeftTrigger), pad.axis(Axis::RightTrigger)),
            (1.0, 0.0)
        );
        // Switch Pro: B (bottom) is usage 1 -> `a`; capture is misc1; ZL is digital.
        let pad = mapped((0x057e, 0x2009), &press(&[0, 13, 6]));
        assert!(pad.is_pressed(Control::A) && pad.is_pressed(Control::Misc1));
        assert_eq!(pad.axis(Axis::LeftTrigger), 1.0);
    }

    /// `#297`: the Switch Pro's factory stick calibration is the HID
    /// reader's on Windows and Wine HID, SDL3's under the SDL3 backend
    /// (never both); Joy-Con say why not over HID.
    #[test]
    fn factory_calibration_has_one_owner_per_backend() {
        let f = Feature::FactoryCalibration;
        for platform in [Platform::Wine, Platform::NativeWindows] {
            assert!(matches!(
                Family::SwitchPro.support(f, platform),
                Support::Driven { .. }
            ));
            assert!(matches!(
                Family::JoyConLeft.support(f, platform),
                Support::Disabled { reason } if reason == JOYCON_SIMPLE_STICK
            ));
            assert_eq!(Family::DualSense.support(f, platform), Support::Absent);
        }
        assert!(matches!(
            Family::SwitchPro.support(f, Platform::Unixlib),
            Support::Driven { note } if note.contains("not applied again")
        ));
        assert_eq!(
            Family::XboxSeries.support(f, Platform::Unixlib),
            Support::Absent
        );
    }
}

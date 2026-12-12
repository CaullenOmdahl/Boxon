//! Physical controllers (`#284`): which device a pad is, how its controls
//! reach the title's Xbox-layout pad, and what the user changed about that.
//!
//! The keyboard's stand-in pad (`#274`, [`crate::key_bindings`]) and real
//! controllers share one target vocabulary, [`crate::key_bindings::Action`]:
//! a key and a controller button are both remapped *to* an action of the
//! title's pad, with the same ids, labels and launcher patterns.
//!
//! Layers, in the order a reading passes through them:
//!
//! 1. **Device** ([`sdl`]): a HID pad's raw buttons, axes and hats become a
//!    [`LogicalPad`] through an `SDL_GameControllerDB`-format mapping line
//!    (built-in lines per [`family::Family`], or the user's file). XInput pads
//!    are already Xbox-layout and skip this layer.
//! 2. **Calibration** ([`calibrate`], `#297`): the user's per-device centre,
//!    range, dead zone, anti-dead zone, outer range, gate shape and trigger
//!    range, on the physical sticks and triggers, for every backend alike.
//!    Below this layer a device path applies only what the device needs
//!    (SDL3 its own factory calibration; the HID reader the Switch Pro's).
//! 3. **Remap** ([`remap`]): the user's per-family profile (Nintendo label
//!    swap, axis sources and inversion, button targets including back
//!    paddles, touchpad click and capture).
//! 4. The result is a [`remap::PadOutput`] the HLE (`boxon-hle` `gameinput`)
//!    turns into the title's reading.
//!
//! Pads as a Windows host reports them (HID interfaces, XInput slots) are
//! resolved to families and de-duplicated by [`host`], for the HLE and the
//! launcher alike. Under Wine a run may read pads with Boxon's native SDL3
//! library instead (`#296`, [`backend`]); SDL3 reports Xbox-layout gamepads,
//! so those skip layer 1 and enter at the remap, unchanged above it.
//!
//! Ownership: everything here is pure and shared. The launcher edits and
//! persists [`remap::ControllerSettings`] and exports
//! [`remap::ControllerSettings::to_env`]; the HLE reads the same variables
//! with [`remap::ControllerSettings::from_vars`], so a CLI run and a launcher
//! run with the same settings behave the same (Rule 10).
//!
//! Threading: values only; nothing here is shared or locked.

pub mod backend;
pub mod calibrate;
pub mod family;
pub mod host;
pub mod remap;
pub mod sdl;

use serde::{Deserialize, Serialize};

pub use backend::{BackendRequest, InputBackend};
pub use calibrate::PadCal;
pub use family::{FaceLayout, Family};
pub use remap::{ControllerSettings, PadOutput};

/// A digital control of an Xbox-layout pad, plus the extra controls other
/// pads have. Ids are SDL's field names and are persisted; never rename one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Control {
    /// Bottom face button (Xbox A, PlayStation cross, Nintendo B).
    A,
    /// Right face button.
    B,
    /// Left face button.
    X,
    /// Top face button.
    Y,
    /// View / Back / Share / Create / Minus.
    Back,
    /// Guide / PS / Home.
    Guide,
    /// Menu / Start / Options / Plus.
    Start,
    LeftStick,
    RightStick,
    LeftShoulder,
    RightShoulder,
    DpUp,
    DpDown,
    DpLeft,
    DpRight,
    /// Capture / Share (Series) / microphone button.
    Misc1,
    /// Back paddles (upper right, upper left, lower right, lower left in SDL).
    Paddle1,
    Paddle2,
    Paddle3,
    Paddle4,
    /// Touchpad click.
    Touchpad,
}

impl Control {
    /// Every control, in display order.
    pub const ALL: [Control; 21] = [
        Control::A,
        Control::B,
        Control::X,
        Control::Y,
        Control::LeftShoulder,
        Control::RightShoulder,
        Control::LeftStick,
        Control::RightStick,
        Control::DpUp,
        Control::DpDown,
        Control::DpLeft,
        Control::DpRight,
        Control::Start,
        Control::Back,
        Control::Guide,
        Control::Misc1,
        Control::Paddle1,
        Control::Paddle2,
        Control::Paddle3,
        Control::Paddle4,
        Control::Touchpad,
    ];

    /// The persisted id, which is SDL's field name.
    pub fn id(self) -> &'static str {
        match self {
            Control::A => "a",
            Control::B => "b",
            Control::X => "x",
            Control::Y => "y",
            Control::Back => "back",
            Control::Guide => "guide",
            Control::Start => "start",
            Control::LeftStick => "leftstick",
            Control::RightStick => "rightstick",
            Control::LeftShoulder => "leftshoulder",
            Control::RightShoulder => "rightshoulder",
            Control::DpUp => "dpup",
            Control::DpDown => "dpdown",
            Control::DpLeft => "dpleft",
            Control::DpRight => "dpright",
            Control::Misc1 => "misc1",
            Control::Paddle1 => "paddle1",
            Control::Paddle2 => "paddle2",
            Control::Paddle3 => "paddle3",
            Control::Paddle4 => "paddle4",
            Control::Touchpad => "touchpad",
        }
    }

    /// Looks a control up by id (SDL field name).
    pub fn from_sdl(id: &str) -> Option<Control> {
        Control::ALL.into_iter().find(|c| c.id() == id)
    }

    /// Human label for the launcher, by position so it reads right on every
    /// pad.
    pub fn label(self) -> &'static str {
        match self {
            Control::A => "Bottom face button",
            Control::B => "Right face button",
            Control::X => "Left face button",
            Control::Y => "Top face button",
            Control::Back => "View / Share / Minus",
            Control::Guide => "Guide / PS / Home",
            Control::Start => "Menu / Options / Plus",
            Control::LeftStick => "Left stick click",
            Control::RightStick => "Right stick click",
            Control::LeftShoulder => "Left bumper",
            Control::RightShoulder => "Right bumper",
            Control::DpUp => "D-pad up",
            Control::DpDown => "D-pad down",
            Control::DpLeft => "D-pad left",
            Control::DpRight => "D-pad right",
            Control::Misc1 => "Capture / Mic",
            Control::Paddle1 => "Back paddle 1",
            Control::Paddle2 => "Back paddle 2",
            Control::Paddle3 => "Back paddle 3",
            Control::Paddle4 => "Back paddle 4",
            Control::Touchpad => "Touchpad click",
        }
    }

    /// Whether the title's pad has this control itself; the others (paddles,
    /// touchpad, capture, guide) reach it only through a remap.
    pub fn is_extra(self) -> bool {
        matches!(
            self,
            Control::Guide
                | Control::Misc1
                | Control::Paddle1
                | Control::Paddle2
                | Control::Paddle3
                | Control::Paddle4
                | Control::Touchpad
        )
    }

    /// Index in [`Control::ALL`]; bit `1 << index` in [`LogicalPad::buttons`].
    pub fn index(self) -> usize {
        Control::ALL
            .iter()
            .position(|&c| c == self)
            .expect("every control is in ALL")
    }
}

/// An analog axis of an Xbox-layout pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Axis {
    LeftX,
    LeftY,
    RightX,
    RightY,
    LeftTrigger,
    RightTrigger,
}

impl Axis {
    pub const ALL: [Axis; 6] = [
        Axis::LeftX,
        Axis::LeftY,
        Axis::RightX,
        Axis::RightY,
        Axis::LeftTrigger,
        Axis::RightTrigger,
    ];

    /// The persisted id, which is SDL's field name.
    pub fn id(self) -> &'static str {
        match self {
            Axis::LeftX => "leftx",
            Axis::LeftY => "lefty",
            Axis::RightX => "rightx",
            Axis::RightY => "righty",
            Axis::LeftTrigger => "lefttrigger",
            Axis::RightTrigger => "righttrigger",
        }
    }

    pub fn from_sdl(id: &str) -> Option<Axis> {
        Axis::ALL.into_iter().find(|a| a.id() == id)
    }

    pub fn label(self) -> &'static str {
        match self {
            Axis::LeftX => "Left stick X",
            Axis::LeftY => "Left stick Y",
            Axis::RightX => "Right stick X",
            Axis::RightY => "Right stick Y",
            Axis::LeftTrigger => "Left trigger",
            Axis::RightTrigger => "Right trigger",
        }
    }

    /// Index in [`Axis::ALL`] and [`LogicalPad::axes`].
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn is_trigger(self) -> bool {
        matches!(self, Axis::LeftTrigger | Axis::RightTrigger)
    }

    pub fn is_y(self) -> bool {
        matches!(self, Axis::LeftY | Axis::RightY)
    }
}

/// An Xbox-layout pad with extra controls, before the user's remap: sticks
/// -1..=1 with Y **up** positive (like the title's pad), triggers 0..=1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LogicalPad {
    /// Bit `1 << Control::index()` per held control.
    pub buttons: u32,
    /// Indexed by [`Axis::index`].
    pub axes: [f32; 6],
}

impl LogicalPad {
    pub fn press(&mut self, control: Control) {
        self.buttons |= 1 << control.index();
    }

    pub fn is_pressed(&self, control: Control) -> bool {
        self.buttons & (1 << control.index()) != 0
    }

    pub fn axis(&self, axis: Axis) -> f32 {
        self.axes[axis.index()]
    }
}

/// Which button glyphs an external title profile or clean-room mod hook
/// should show (`#284`). Boxon ships no glyphs: this is only the preference
/// and its resolution, published by the HLE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptStyle {
    /// From the pad playing slot 0; Xbox without one.
    #[default]
    Auto,
    Xbox,
    PlayStation,
    Nintendo,
}

impl PromptStyle {
    pub const ALL: [PromptStyle; 4] = [
        PromptStyle::Auto,
        PromptStyle::Xbox,
        PromptStyle::PlayStation,
        PromptStyle::Nintendo,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            PromptStyle::Auto => "auto",
            PromptStyle::Xbox => "xbox",
            PromptStyle::PlayStation => "playstation",
            PromptStyle::Nintendo => "nintendo",
        }
    }

    /// Parses an id, ignoring case; anything unknown is [`PromptStyle::Auto`].
    pub fn parse(raw: &str) -> PromptStyle {
        PromptStyle::ALL
            .into_iter()
            .find(|s| s.as_str().eq_ignore_ascii_case(raw.trim()))
            .unwrap_or_default()
    }

    /// The style to show: a manual choice as is, [`PromptStyle::Auto`] from
    /// the face layout of the pad in slot 0 (`None`: no pad, Xbox).
    pub fn resolve(self, slot0: Option<Family>) -> PromptStyle {
        match self {
            PromptStyle::Auto => match slot0.map(Family::face_layout) {
                Some(FaceLayout::PlayStation) => PromptStyle::PlayStation,
                Some(FaceLayout::Nintendo) => PromptStyle::Nintendo,
                Some(FaceLayout::Xbox) | None => PromptStyle::Xbox,
            },
            manual => manual,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_and_axis_ids_round_trip() {
        for c in Control::ALL {
            assert_eq!(Control::from_sdl(c.id()), Some(c));
            assert_eq!(Control::ALL[c.index()], c);
        }
        for a in Axis::ALL {
            assert_eq!(Axis::from_sdl(a.id()), Some(a));
            assert_eq!(Axis::ALL[a.index()], a);
        }
        assert_eq!(Control::from_sdl("misc6"), None);
        assert!(Control::Paddle1.is_extra() && !Control::A.is_extra());
    }

    #[test]
    fn prompt_style_resolves_auto_from_slot_zero() {
        assert_eq!(
            PromptStyle::parse(" PlayStation "),
            PromptStyle::PlayStation
        );
        assert_eq!(PromptStyle::parse("glyphs"), PromptStyle::Auto);
        let auto = PromptStyle::Auto;
        assert_eq!(auto.resolve(None), PromptStyle::Xbox);
        assert_eq!(
            auto.resolve(Some(Family::DualSense)),
            PromptStyle::PlayStation
        );
        assert_eq!(
            auto.resolve(Some(Family::DualShock3)),
            PromptStyle::PlayStation
        );
        assert_eq!(auto.resolve(Some(Family::SwitchPro)), PromptStyle::Nintendo);
        assert_eq!(
            auto.resolve(Some(Family::EightBitDoSn30Pro)),
            PromptStyle::Nintendo
        );
        assert_eq!(auto.resolve(Some(Family::SteamDeck)), PromptStyle::Xbox);
        assert_eq!(auto.resolve(Some(Family::Generic)), PromptStyle::Xbox);
        // A manual choice wins over the pad.
        assert_eq!(
            PromptStyle::Nintendo.resolve(Some(Family::XboxSeries)),
            PromptStyle::Nintendo
        );
    }
}

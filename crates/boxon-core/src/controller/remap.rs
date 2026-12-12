//! The user's controller remap and feel settings (`#284`), and how they reach
//! the HLE.
//!
//! [`ControllerSettings`] is what the launcher persists (`[controller]` in
//! `boxon-gui.toml`). Its profiles are keyed `all` (every pad) and by
//! [`Family::id`]; a family's profile overrides `all` control by control.
//! A profile maps a pad [`Control`] to a target [`Action`] of the title's pad
//! (the type the keyboard's stand-in pad binds to, `#274`): a face button to
//! another, a back paddle or the touchpad click to a face button, a button to
//! a trigger or a stick direction, or to nothing. Axes take a source axis,
//! optionally inverted.
//!
//! [`ControllerSettings::to_env`] / [`ControllerSettings::from_vars`] are the
//! one encoding of these settings in the run's environment:
//!
//! | variable | value |
//! | --- | --- |
//! | `BOXON_PAD_REMAP` | `all:a=b,paddle1=a,lefty=lefty~\|dualsense:touchpad=view` (only what differs) |
//! | `BOXON_PAD_DEADZONE` | `inner,outer` (radial, sticks), e.g. `0,1` |
//! | `BOXON_PAD_NINTENDO_LABELS` | `1` to read Nintendo pads by label (A right) instead of position |
//! | `BOXON_PAD_LEDS` | `slot` (player LEDs show the slot) or `off` |
//! | `BOXON_PROMPT_STYLE` | `auto`, `xbox`, `playstation`, `nintendo` |
//! | `BOXON_PAD_DB` | a user `SDL_GameControllerDB`-format file, or empty |
//! | `BOXON_INPUT_BACKEND` | `auto`, `unixlib`, `hid`, `native` (`super::backend`, `#296`) |
//!
//! Defaults are the console's behaviour: identity layout (guide, PS and Home
//! act as Menu, as `#222` did), no dead zone, outer threshold 1, so a run
//! with no variables set is unchanged.
//!
//! Threading: values only.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{Axis, BackendRequest, Control, FaceLayout, Family, LogicalPad, PromptStyle};
use crate::key_bindings::Action;

/// The key of the profile that applies to every pad.
pub const ALL_PADS: &str = "all";

/// A remap target meaning "this control does nothing".
pub const UNBOUND: &str = "none";

/// Largest inner dead zone; the outer threshold stays above it.
pub const MAX_DEADZONE: f32 = 0.5;

/// What player LEDs show.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlayerLeds {
    /// The pad's slot (player 1 to 4), as the console shows it.
    #[default]
    Slot,
    Off,
}

impl PlayerLeds {
    pub fn as_str(self) -> &'static str {
        match self {
            PlayerLeds::Slot => "slot",
            PlayerLeds::Off => "off",
        }
    }

    /// `off` (case ignored) is off; anything else shows the slot.
    pub fn parse(raw: &str) -> PlayerLeds {
        if raw.trim().eq_ignore_ascii_case("off") {
            PlayerLeds::Off
        } else {
            PlayerLeds::Slot
        }
    }
}

/// One profile as persisted: ids only, so a hand-edited file with an unknown
/// id loads and reports it instead of failing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Profile {
    /// Control id (`a`, `paddle1`, `touchpad`) -> action id (`b`, `view`,
    /// `left_trigger`) or `none`.
    pub buttons: BTreeMap<String, String>,
    /// Target axis id (`lefty`) -> source axis id, `~` suffix inverts
    /// (`lefty~`).
    pub axes: BTreeMap<String, String>,
}

impl Profile {
    pub fn is_empty(&self) -> bool {
        self.buttons.is_empty() && self.axes.is_empty()
    }
}

/// Everything the user set about controllers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ControllerSettings {
    /// Read Nintendo-layout pads by label (A is the right button) instead of
    /// by position (the bottom button is A, as on an Xbox pad).
    pub nintendo_labels: bool,
    /// Radial inner dead zone of both sticks, 0 to [`MAX_DEADZONE`].
    pub deadzone: f32,
    /// Stick deflection that already reads as full, above `deadzone`, to 1.
    pub outer_threshold: f32,
    pub prompt_style: PromptStyle,
    pub player_leds: PlayerLeds,
    /// A user mapping file (`SDL_GameControllerDB` format) whose lines
    /// override the built-in ones; empty for none.
    pub mapping_db: String,
    /// How a run reads pads (`#296`, [`super::backend`]).
    pub input_backend: BackendRequest,
    /// [`ALL_PADS`] and [`Family::id`] keys. Last: TOML writes tables after
    /// plain values.
    pub profiles: BTreeMap<String, Profile>,
}

impl Default for ControllerSettings {
    fn default() -> Self {
        ControllerSettings {
            profiles: BTreeMap::new(),
            nintendo_labels: false,
            deadzone: 0.0,
            outer_threshold: 1.0,
            prompt_style: PromptStyle::Auto,
            player_leds: PlayerLeds::Slot,
            mapping_db: String::new(),
            input_backend: BackendRequest::Auto,
        }
    }
}

/// Something in the settings that had to be dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Note {
    UnknownProfile(String),
    UnknownControl {
        profile: String,
        id: String,
    },
    UnknownTarget {
        profile: String,
        control: Control,
        target: String,
    },
    UnknownAxis {
        profile: String,
        entry: String,
    },
}

impl std::fmt::Display for Note {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Note::UnknownProfile(p) => write!(f, "unknown controller profile \"{p}\""),
            Note::UnknownControl { profile, id } => {
                write!(f, "{profile}: unknown control \"{id}\"")
            }
            Note::UnknownTarget {
                profile,
                control,
                target,
            } => write!(
                f,
                "{profile}: {} -> unknown action \"{target}\"",
                control.id()
            ),
            Note::UnknownAxis { profile, entry } => {
                write!(f, "{profile}: unusable axis entry \"{entry}\"")
            }
        }
    }
}

/// The default target of a control: the identity layout, guide to Menu
/// (what `#222` did with the PS button), extras unbound.
pub fn default_target(control: Control) -> Option<Action> {
    Some(match control {
        Control::A => Action::A,
        Control::B => Action::B,
        Control::X => Action::X,
        Control::Y => Action::Y,
        Control::Back => Action::View,
        Control::Start | Control::Guide => Action::Menu,
        Control::LeftStick => Action::LeftStickClick,
        Control::RightStick => Action::RightStickClick,
        Control::LeftShoulder => Action::LeftShoulder,
        Control::RightShoulder => Action::RightShoulder,
        Control::DpUp => Action::DpadUp,
        Control::DpDown => Action::DpadDown,
        Control::DpLeft => Action::DpadLeft,
        Control::DpRight => Action::DpadRight,
        Control::Misc1
        | Control::Paddle1
        | Control::Paddle2
        | Control::Paddle3
        | Control::Paddle4
        | Control::Touchpad => return None,
    })
}

/// An axis's source: which axis it reads, and whether inverted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisSource {
    pub axis: Axis,
    pub inverted: bool,
}

impl AxisSource {
    fn identity(axis: Axis) -> Self {
        AxisSource {
            axis,
            inverted: false,
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        let (id, inverted) = match raw.strip_suffix('~') {
            Some(id) => (id, true),
            None => (raw, false),
        };
        Axis::from_sdl(id).map(|axis| AxisSource { axis, inverted })
    }

    /// The persisted spelling.
    pub fn spec(self) -> String {
        format!("{}{}", self.axis.id(), if self.inverted { "~" } else { "" })
    }
}

/// A profile resolved for one family: every control's target and every
/// axis's source.
#[derive(Clone, Debug, PartialEq)]
pub struct Remap {
    targets: [Option<Action>; Control::ALL.len()],
    axes: [AxisSource; Axis::ALL.len()],
}

impl Default for Remap {
    fn default() -> Self {
        Remap {
            targets: Control::ALL.map(default_target),
            axes: Axis::ALL.map(AxisSource::identity),
        }
    }
}

impl Remap {
    pub fn target(&self, control: Control) -> Option<Action> {
        self.targets[control.index()]
    }

    pub fn source(&self, axis: Axis) -> AxisSource {
        self.axes[axis.index()]
    }

    /// Applies one persisted profile over this remap.
    fn overlay(&mut self, key: &str, profile: &Profile, notes: &mut Vec<Note>) {
        for (id, target) in &profile.buttons {
            let Some(control) = Control::from_sdl(id) else {
                notes.push(Note::UnknownControl {
                    profile: key.to_owned(),
                    id: id.clone(),
                });
                continue;
            };
            let target = target.trim();
            if target == UNBOUND {
                self.targets[control.index()] = None;
            } else if let Some(action) = Action::from_id(target) {
                self.targets[control.index()] = Some(action);
            } else {
                notes.push(Note::UnknownTarget {
                    profile: key.to_owned(),
                    control,
                    target: target.to_owned(),
                });
            }
        }
        for (id, source) in &profile.axes {
            match (Axis::from_sdl(id), AxisSource::parse(source)) {
                (Some(axis), Some(source)) => self.axes[axis.index()] = source,
                _ => notes.push(Note::UnknownAxis {
                    profile: key.to_owned(),
                    entry: format!("{id}={source}"),
                }),
            }
        }
    }

    /// The differences from `base` as a persisted profile.
    fn diff(&self, base: &Remap) -> Profile {
        let buttons = Control::ALL
            .into_iter()
            .filter(|&c| self.target(c) != base.target(c))
            .map(|c| {
                let target = self.target(c).map_or(UNBOUND, Action::id);
                (c.id().to_owned(), target.to_owned())
            })
            .collect();
        let axes = Axis::ALL
            .into_iter()
            .filter(|&a| self.source(a) != base.source(a))
            .map(|a| (a.id().to_owned(), self.source(a).spec()))
            .collect();
        Profile { buttons, axes }
    }
}

/// The title's pad after the remap: actions held (bit `1 <<
/// Action::index()`) and the axes, Y up, triggers 0..=1. Buttons remapped to
/// an analog action (a trigger or a stick direction) are already folded
/// into the axes at full deflection.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadOutput {
    pub actions: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

impl PadOutput {
    pub fn holds(&self, action: Action) -> bool {
        self.actions & (1 << action.index()) != 0
    }

    fn hold(&mut self, action: Action) {
        self.actions |= 1 << action.index();
        let full = |v: &mut f32, to: f32| {
            if to.abs() >= v.abs() {
                *v = to;
            }
        };
        match action {
            Action::LeftTrigger => self.left_trigger = 1.0,
            Action::RightTrigger => self.right_trigger = 1.0,
            Action::LeftStickUp => full(&mut self.left_y, 1.0),
            Action::LeftStickDown => full(&mut self.left_y, -1.0),
            Action::LeftStickLeft => full(&mut self.left_x, -1.0),
            Action::LeftStickRight => full(&mut self.left_x, 1.0),
            Action::RightStickUp => full(&mut self.right_y, 1.0),
            Action::RightStickDown => full(&mut self.right_y, -1.0),
            Action::RightStickLeft => full(&mut self.right_x, -1.0),
            Action::RightStickRight => full(&mut self.right_x, 1.0),
            _ => {}
        }
    }
}

/// Radial dead zone and outer threshold on one stick: the deflection is
/// rescaled from `inner..outer` to `0..1` along its direction, then each
/// axis is clamped to -1..=1.
///
/// INVARIANT (#284): `(0, 1)` (the default) is the identity for every
/// reading, the corners included: a full diagonal stays `(1, 1)`, as `#222`
/// and XInput hand it to the title. Never clamp the magnitude to the unit
/// circle here; that would shrink every diagonal past it (`(1, 1)` to
/// `(0.71, 0.71)`) for users who changed nothing.
pub fn shape_stick(x: f32, y: f32, inner: f32, outer: f32) -> (f32, f32) {
    let magnitude = x.hypot(y);
    if !magnitude.is_finite() || magnitude <= inner || magnitude == 0.0 {
        return (0.0, 0.0);
    }
    let span = (outer - inner).max(f32::EPSILON);
    let k = (magnitude - inner) / span / magnitude;
    ((x * k).clamp(-1.0, 1.0), (y * k).clamp(-1.0, 1.0))
}

/// One family's resolved settings: what the HLE applies to every reading of
/// a pad of that family.
#[derive(Clone, Debug, PartialEq)]
pub struct Mapper {
    pub remap: Remap,
    /// Swap A/B and X/Y before the remap (Nintendo pads, by label).
    pub swap_labels: bool,
    pub deadzone: f32,
    pub outer_threshold: f32,
}

impl Mapper {
    /// The title's pad for `pad`.
    ///
    /// Order: Nintendo label swap, axis sources, stick dead zones, button
    /// targets. A button that maps to a stick direction overrides that axis.
    pub fn apply(&self, pad: LogicalPad) -> PadOutput {
        let mut pad = pad;
        if self.swap_labels {
            let swap = |pad: &mut LogicalPad, a: Control, b: Control| {
                let (ha, hb) = (pad.is_pressed(a), pad.is_pressed(b));
                pad.buttons &= !((1 << a.index()) | (1 << b.index()));
                if ha {
                    pad.press(b);
                }
                if hb {
                    pad.press(a);
                }
            };
            swap(&mut pad, Control::A, Control::B);
            swap(&mut pad, Control::X, Control::Y);
        }
        let axis = |target: Axis| {
            let source = self.remap.source(target);
            let mut v = pad.axis(source.axis);
            if v.is_nan() {
                v = 0.0;
            }
            if source.inverted {
                v = if source.axis.is_trigger() {
                    1.0 - v
                } else {
                    -v
                };
            }
            if target.is_trigger() {
                v.clamp(0.0, 1.0)
            } else {
                v.clamp(-1.0, 1.0)
            }
        };
        let (left_x, left_y) = shape_stick(
            axis(Axis::LeftX),
            axis(Axis::LeftY),
            self.deadzone,
            self.outer_threshold,
        );
        let (right_x, right_y) = shape_stick(
            axis(Axis::RightX),
            axis(Axis::RightY),
            self.deadzone,
            self.outer_threshold,
        );
        let mut out = PadOutput {
            actions: 0,
            left_trigger: axis(Axis::LeftTrigger),
            right_trigger: axis(Axis::RightTrigger),
            left_x,
            left_y,
            right_x,
            right_y,
        };
        for control in Control::ALL {
            if pad.is_pressed(control)
                && let Some(action) = self.remap.target(control)
            {
                out.hold(action);
            }
        }
        out
    }
}

/// Where an edit applies.
fn profile_key_ok(key: &str) -> bool {
    key == ALL_PADS || Family::from_id(key).is_some()
}

/// Why an edit was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditError {
    UnknownProfile,
    UnknownControl,
    UnknownTarget,
    UnknownAxis,
}

impl ControllerSettings {
    /// The remap for `family`: defaults, then `all`, then the family's own
    /// profile. Unusable entries are skipped and reported.
    pub fn remap(&self, family: Family) -> (Remap, Vec<Note>) {
        let mut remap = Remap::default();
        let mut notes = Vec::new();
        if let Some(all) = self.profiles.get(ALL_PADS) {
            remap.overlay(ALL_PADS, all, &mut notes);
        }
        if let Some(own) = self.profiles.get(family.id()) {
            remap.overlay(family.id(), own, &mut notes);
        }
        (remap, notes)
    }

    /// The remap a profile key gives on its own (for the launcher's editor:
    /// `all` over the defaults, a family's over `all`).
    pub fn remap_for_key(&self, key: &str) -> Remap {
        match Family::from_id(key) {
            Some(family) => self.remap(family).0,
            None => self.base_remap(),
        }
    }

    fn base_remap(&self) -> Remap {
        let mut remap = Remap::default();
        if let Some(all) = self.profiles.get(ALL_PADS) {
            remap.overlay(ALL_PADS, all, &mut Vec::new());
        }
        remap
    }

    /// Dead zone and outer threshold, clamped to sane values.
    pub fn stick_shape(&self) -> (f32, f32) {
        let inner = if self.deadzone.is_finite() {
            self.deadzone.clamp(0.0, MAX_DEADZONE)
        } else {
            0.0
        };
        let outer = if self.outer_threshold.is_finite() {
            self.outer_threshold.clamp(inner + 0.05, 1.0)
        } else {
            1.0
        };
        (inner, outer)
    }

    /// What the HLE applies to pads of `family`.
    pub fn mapper(&self, family: Family) -> Mapper {
        let (deadzone, outer_threshold) = self.stick_shape();
        Mapper {
            remap: self.remap(family).0,
            swap_labels: self.nintendo_labels && family.face_layout() == FaceLayout::Nintendo,
            deadzone,
            outer_threshold,
        }
    }

    /// Everything wrong in the persisted profiles.
    pub fn notes(&self) -> Vec<Note> {
        let mut notes = Vec::new();
        for (key, profile) in &self.profiles {
            if !profile_key_ok(key) {
                notes.push(Note::UnknownProfile(key.clone()));
                continue;
            }
            Remap::default().overlay(key, profile, &mut notes);
        }
        notes
    }

    /// The canonical form: unknown profiles and entries dropped, every
    /// profile holding only what differs from what it overrides, empty
    /// profiles removed, dead zones clamped. Idempotent; the launcher runs it
    /// on load and save.
    pub fn normalized(&self) -> ControllerSettings {
        let base = self.base_remap();
        let mut profiles = BTreeMap::new();
        let all = base.diff(&Remap::default());
        if !all.is_empty() {
            profiles.insert(ALL_PADS.to_owned(), all);
        }
        for key in self.profiles.keys() {
            let Some(family) = Family::from_id(key) else {
                continue;
            };
            let own = self.remap(family).0.diff(&base);
            if !own.is_empty() {
                profiles.insert(key.clone(), own);
            }
        }
        let (deadzone, outer_threshold) = self.stick_shape();
        ControllerSettings {
            profiles,
            deadzone,
            outer_threshold,
            mapping_db: self.mapping_db.trim().to_owned(),
            ..self.clone()
        }
    }

    fn edit_remap(
        &mut self,
        key: &str,
        change: impl FnOnce(&mut Remap) -> Result<(), EditError>,
    ) -> Result<(), EditError> {
        if !profile_key_ok(key) {
            return Err(EditError::UnknownProfile);
        }
        let base = self.base_remap();
        let mut remap = self.remap_for_key(key);
        change(&mut remap)?;
        let reference = if key == ALL_PADS {
            Remap::default()
        } else {
            base
        };
        let profile = remap.diff(&reference);
        if profile.is_empty() {
            self.profiles.remove(key);
        } else {
            self.profiles.insert(key.to_owned(), profile);
        }
        // A change to `all` must not silently change a family profile's
        // meaning: family entries stay what they were.
        *self = self.normalized();
        Ok(())
    }

    /// Binds `control` to `target` (an action id or [`UNBOUND`]) in
    /// profile `key`.
    pub fn bind(&mut self, key: &str, control: &str, target: &str) -> Result<(), EditError> {
        let control = Control::from_sdl(control).ok_or(EditError::UnknownControl)?;
        let target = match target.trim() {
            UNBOUND => None,
            id => Some(Action::from_id(id).ok_or(EditError::UnknownTarget)?),
        };
        self.edit_remap(key, |remap| {
            remap.targets[control.index()] = target;
            Ok(())
        })
    }

    /// Sets axis `target`'s source in profile `key`.
    pub fn set_axis(
        &mut self,
        key: &str,
        target: &str,
        source: &str,
        inverted: bool,
    ) -> Result<(), EditError> {
        let target = Axis::from_sdl(target).ok_or(EditError::UnknownAxis)?;
        let axis = Axis::from_sdl(source).ok_or(EditError::UnknownAxis)?;
        self.edit_remap(key, |remap| {
            remap.axes[target.index()] = AxisSource { axis, inverted };
            Ok(())
        })
    }

    /// Profile `key` back to what it inherits.
    pub fn reset_profile(&mut self, key: &str) -> Result<(), EditError> {
        if !profile_key_ok(key) {
            return Err(EditError::UnknownProfile);
        }
        self.profiles.remove(key);
        *self = self.normalized();
        Ok(())
    }

    /// The `(variable, value)` pairs a run gets; see the module docs. Always
    /// every variable, so a value left in the user's shell cannot override
    /// the launcher (Rule 10).
    pub fn to_env(&self) -> Vec<(&'static str, String)> {
        let canonical = self.normalized();
        let remap = canonical
            .profiles
            .iter()
            .map(|(key, profile)| {
                let entries: Vec<String> = profile
                    .buttons
                    .iter()
                    .chain(&profile.axes)
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect();
                format!("{key}:{}", entries.join(","))
            })
            .collect::<Vec<_>>()
            .join("|");
        vec![
            ("BOXON_PAD_REMAP", remap),
            (
                "BOXON_PAD_DEADZONE",
                format!("{},{}", canonical.deadzone, canonical.outer_threshold),
            ),
            (
                "BOXON_PAD_NINTENDO_LABELS",
                u8::from(canonical.nintendo_labels).to_string(),
            ),
            ("BOXON_PAD_LEDS", canonical.player_leds.as_str().to_owned()),
            (
                "BOXON_PROMPT_STYLE",
                canonical.prompt_style.as_str().to_owned(),
            ),
            ("BOXON_PAD_DB", canonical.mapping_db.clone()),
            (
                super::backend::BACKEND_VAR,
                canonical.input_backend.as_str().to_owned(),
            ),
        ]
    }

    /// Reads what [`ControllerSettings::to_env`] wrote, through `var` (which
    /// is given full `BOXON_*` names). Unset variables keep their defaults;
    /// unusable parts are dropped and reported, never fatal.
    pub fn from_vars(var: impl Fn(&str) -> Option<String>) -> (ControllerSettings, Vec<Note>) {
        let mut settings = ControllerSettings::default();
        let mut notes = Vec::new();
        if let Some(spec) = var("BOXON_PAD_REMAP") {
            for part in spec.split('|').map(str::trim).filter(|p| !p.is_empty()) {
                let (key, entries) = part.split_once(':').unwrap_or((part, ""));
                let key = key.trim();
                if !profile_key_ok(key) {
                    notes.push(Note::UnknownProfile(key.to_owned()));
                    continue;
                }
                let profile = settings.profiles.entry(key.to_owned()).or_default();
                for entry in entries.split(',').map(str::trim).filter(|e| !e.is_empty()) {
                    let Some((k, v)) = entry.split_once('=') else {
                        notes.push(Note::UnknownControl {
                            profile: key.to_owned(),
                            id: entry.to_owned(),
                        });
                        continue;
                    };
                    let (k, v) = (k.trim().to_owned(), v.trim().to_owned());
                    if Axis::from_sdl(&k).is_some() {
                        profile.axes.insert(k, v);
                    } else {
                        profile.buttons.insert(k, v);
                    }
                }
            }
        }
        if let Some(raw) = var("BOXON_PAD_DEADZONE") {
            let mut parts = raw.split(',').map(|p| p.trim().parse::<f32>().ok());
            if let Some(Some(inner)) = parts.next() {
                settings.deadzone = inner;
            }
            if let Some(Some(outer)) = parts.next() {
                settings.outer_threshold = outer;
            }
        }
        if let Some(raw) = var("BOXON_PAD_NINTENDO_LABELS") {
            settings.nintendo_labels = raw.trim() == "1";
        }
        if let Some(raw) = var("BOXON_PAD_LEDS") {
            settings.player_leds = PlayerLeds::parse(&raw);
        }
        if let Some(raw) = var("BOXON_PROMPT_STYLE") {
            settings.prompt_style = PromptStyle::parse(&raw);
        }
        if let Some(raw) = var("BOXON_PAD_DB") {
            settings.mapping_db = raw.trim().to_owned();
        }
        if let Some(raw) = var(super::backend::BACKEND_VAR) {
            settings.input_backend = BackendRequest::parse(&raw);
        }
        notes.extend(settings.notes());
        (settings.normalized(), notes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pressed(controls: &[Control]) -> LogicalPad {
        let mut pad = LogicalPad::default();
        for &c in controls {
            pad.press(c);
        }
        pad
    }

    #[test]
    fn defaults_are_the_identity_with_guide_on_menu() {
        let mapper = ControllerSettings::default().mapper(Family::DualSense);
        let mut pad = pressed(&[Control::A, Control::Guide, Control::Touchpad, Control::Back]);
        pad.axes = [0.25, -0.5, 1.0, 0.0, 0.75, 0.0];
        let out = mapper.apply(pad);
        assert!(out.holds(Action::A) && out.holds(Action::Menu) && out.holds(Action::View));
        assert_eq!(
            out.actions.count_ones(),
            3,
            "the touchpad is unbound by default"
        );
        assert_eq!(
            (out.left_x, out.left_y, out.right_x, out.left_trigger),
            (0.25, -0.5, 1.0, 0.75)
        );
    }

    #[test]
    fn family_profiles_override_all_and_buttons_reach_analog_targets() {
        let mut s = ControllerSettings::default();
        s.bind(ALL_PADS, "a", "b").unwrap();
        s.bind(ALL_PADS, "paddle1", "a").unwrap();
        s.bind("dualsense", "touchpad", "view").unwrap();
        s.bind("dualsense", "a", "a").unwrap();
        s.bind("dualsense", "x", "left_trigger").unwrap();
        s.bind("dualsense", "y", "right_stick_up").unwrap();
        s.bind("dualsense", "guide", UNBOUND).unwrap();

        let out = s
            .mapper(Family::XboxSeries)
            .apply(pressed(&[Control::A, Control::Paddle1]));
        assert!(out.holds(Action::B) && out.holds(Action::A));

        let ds = s.mapper(Family::DualSense);
        let out = ds.apply(pressed(&[
            Control::A,
            Control::Touchpad,
            Control::X,
            Control::Y,
            Control::Guide,
        ]));
        assert!(
            out.holds(Action::A) && !out.holds(Action::B),
            "the family wins"
        );
        assert!(out.holds(Action::View));
        assert!(!out.holds(Action::Menu), "guide unbound for DualSense");
        assert_eq!((out.left_trigger, out.right_y), (1.0, 1.0));
        // The paddle binding of `all` still holds on the DualSense.
        assert!(ds.apply(pressed(&[Control::Paddle1])).holds(Action::A));

        // Rebinding `all` back to the default drops the entry; the family's
        // explicit `a=a` stays meaningful only while `all` differs.
        s.bind(ALL_PADS, "a", "a").unwrap();
        assert!(!s.profiles[ALL_PADS].buttons.contains_key("a"));
        assert!(!s.profiles["dualsense"].buttons.contains_key("a"));
        s.reset_profile("dualsense").unwrap();
        assert!(!s.profiles.contains_key("dualsense"));
        assert_eq!(s.bind("nope", "a", "b"), Err(EditError::UnknownProfile));
        assert_eq!(
            s.bind(ALL_PADS, "nope", "b"),
            Err(EditError::UnknownControl)
        );
        assert_eq!(s.bind(ALL_PADS, "a", "nope"), Err(EditError::UnknownTarget));
    }

    #[test]
    fn axis_sources_invert_and_swap() {
        let mut s = ControllerSettings::default();
        s.set_axis(ALL_PADS, "lefty", "lefty", true).unwrap();
        s.set_axis(ALL_PADS, "rightx", "leftx", false).unwrap();
        s.set_axis(ALL_PADS, "righttrigger", "righttrigger", true)
            .unwrap();
        let pad = LogicalPad {
            axes: [0.5, 0.25, -1.0, 0.0, 0.0, 0.25],
            ..LogicalPad::default()
        };
        let out = s.mapper(Family::Generic).apply(pad);
        assert_eq!(
            (out.left_y, out.right_x, out.right_trigger),
            (-0.25, 0.5, 0.75)
        );
        assert_eq!(s.profiles[ALL_PADS].axes["lefty"], "lefty~");
        assert_eq!(
            s.set_axis(ALL_PADS, "lefty", "sideways", false),
            Err(EditError::UnknownAxis)
        );
    }

    #[test]
    fn nintendo_labels_swap_only_nintendo_layouts() {
        let s = ControllerSettings {
            nintendo_labels: true,
            ..ControllerSettings::default()
        };
        // Position A (bottom) on a Switch pad is labelled B.
        let out = s
            .mapper(Family::SwitchPro)
            .apply(pressed(&[Control::A, Control::Y]));
        assert!(out.holds(Action::B) && out.holds(Action::X));
        let out = s.mapper(Family::DualSense).apply(pressed(&[Control::A]));
        assert!(out.holds(Action::A));
        let off = ControllerSettings::default().mapper(Family::SwitchPro);
        assert!(off.apply(pressed(&[Control::A])).holds(Action::A));
    }

    #[test]
    fn dead_zone_and_outer_threshold_shape_the_sticks() {
        assert_eq!(shape_stick(0.3, 0.4, 0.0, 1.0), (0.3, 0.4));
        assert_eq!(shape_stick(0.05, 0.05, 0.1, 1.0), (0.0, 0.0));
        let (x, y) = shape_stick(0.6, 0.0, 0.2, 0.9);
        assert!((x - (0.4 / 0.7)).abs() < 1e-6 && y == 0.0);
        assert_eq!(shape_stick(0.95, 0.0, 0.2, 0.9), (1.0, 0.0));
        assert_eq!(shape_stick(f32::NAN, 0.0, 0.0, 1.0), (0.0, 0.0));
        // `#284` review: the default keeps the corners (as #222 and XInput
        // report them), and an outer threshold makes a diagonal full on both
        // axes instead of shrinking it.
        for (x, y) in [(1.0, 1.0), (-1.0, 1.0), (0.8, -0.9), (1.0, 0.0)] {
            assert_eq!(shape_stick(x, y, 0.0, 1.0), (x, y), "({x}, {y})");
        }
        assert_eq!(shape_stick(0.9, 0.9, 0.0, 0.9), (1.0, 1.0));
        let mut corner = LogicalPad::default();
        corner.axes[..4].copy_from_slice(&[1.0, 1.0, -1.0, 1.0]);
        let out = ControllerSettings::default()
            .mapper(Family::DualSense)
            .apply(corner);
        assert_eq!(
            (out.left_x, out.left_y, out.right_x, out.right_y),
            (1.0, 1.0, -1.0, 1.0)
        );
        let s = ControllerSettings {
            deadzone: 2.0,
            outer_threshold: 0.1,
            ..ControllerSettings::default()
        };
        assert_eq!(s.stick_shape(), (MAX_DEADZONE, MAX_DEADZONE + 0.05));
        let mut pad = LogicalPad::default();
        pad.axes[0] = 0.4;
        assert_eq!(s.mapper(Family::XInput).apply(pad).left_x, 0.0);
    }

    #[test]
    fn env_round_trips_and_defaults_export_identity() {
        let defaults = ControllerSettings::default().to_env();
        assert_eq!(
            defaults,
            [
                ("BOXON_PAD_REMAP", String::new()),
                ("BOXON_PAD_DEADZONE", "0,1".to_owned()),
                ("BOXON_PAD_NINTENDO_LABELS", "0".to_owned()),
                ("BOXON_PAD_LEDS", "slot".to_owned()),
                ("BOXON_PROMPT_STYLE", "auto".to_owned()),
                ("BOXON_PAD_DB", String::new()),
                ("BOXON_INPUT_BACKEND", "auto".to_owned()),
            ]
        );
        let mut s = ControllerSettings {
            nintendo_labels: true,
            deadzone: 0.1,
            outer_threshold: 0.9,
            prompt_style: PromptStyle::PlayStation,
            player_leds: PlayerLeds::Off,
            mapping_db: " /home/u/pads.txt ".to_owned(),
            input_backend: BackendRequest::Hid,
            ..ControllerSettings::default()
        };
        s.bind(ALL_PADS, "paddle2", "y").unwrap();
        s.bind("switch_pro", "misc1", "view").unwrap();
        s.set_axis("switch_pro", "lefty", "lefty", true).unwrap();
        let env = s.to_env();
        assert_eq!(env[0].1, "all:paddle2=y|switch_pro:misc1=view,lefty=lefty~");
        let vars: BTreeMap<&str, String> = env.iter().cloned().collect();
        let (back, notes) = ControllerSettings::from_vars(|k| vars.get(k).cloned());
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(back, s.normalized());
        assert_eq!(back.mapping_db, "/home/u/pads.txt");
        assert_eq!(back.input_backend, BackendRequest::Hid);
        // Nothing set: the defaults.
        let (none, _) = ControllerSettings::from_vars(|_| None);
        assert_eq!(none, ControllerSettings::default());
    }

    #[test]
    fn bad_env_and_files_are_reported_not_fatal() {
        let (s, notes) = ControllerSettings::from_vars(|k| {
            (k == "BOXON_PAD_REMAP")
                .then(|| "all:a=b,zz=a,x=jump,lefty=up,justtext|wii:a=b|dualsense:".to_owned())
        });
        assert_eq!(s.profiles[ALL_PADS].buttons["a"], "b");
        assert_eq!(s.profiles.len(), 1);
        assert_eq!(notes.len(), 5, "{notes:?}");
        assert!(notes.contains(&Note::UnknownProfile("wii".into())));
        let mut hand = ControllerSettings::default();
        hand.profiles.insert("arcade".into(), Profile::default());
        assert_eq!(hand.notes(), [Note::UnknownProfile("arcade".into())]);
        assert!(hand.normalized().profiles.is_empty());
    }
}

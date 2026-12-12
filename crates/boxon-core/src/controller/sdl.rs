//! `SDL_GameControllerDB` mapping lines (`#284`): parsing, lookup and applying
//! a mapping to a device's raw state.
//!
//! A line is `GUID,name,field:value,...` where a field binds one *output*
//! (an Xbox-layout control such as `a`, `leftx` or `+lefty`) to one *input*
//! of the device (`b3` button 3, `a2` axis 2, `+a2` / `-a2` its halves, `a2~`
//! inverted, `h0.4` hat 0's down bit), plus `platform:Windows` and hints this
//! parser skips, except SDL's button-label hint (see [`Mapping::button_labels`]). The format is SDL's; the database itself is not vendored:
//! Boxon ships only the few lines it authors in
//! [`super::family::BUILT_IN_MAPPINGS`], and a user file (`BOXON_PAD_DB`)
//! overrides them.
//!
//! Raw state follows SDL's DirectInput conventions, so a line written for
//! Windows reads a HID pad the same way: buttons are the HID button usages
//! from 1 (`b0` is usage 1), axes are the generic-desktop values *present* on
//! the device in the order X, Y, Z, Rx, Ry, Rz, slider, dial, wheel, each
//! normalized to -1..=1, and hats carry SDL's bits (1 up, 2 right, 4 down,
//! 8 left).
//!
//! Output axes follow SDL too: `lefty` grows downwards. [`Mapping::apply`]
//! turns that into Boxon's [`super::LogicalPad`], whose Y axes grow upwards
//! like the title's.
//!
//! Threading: values only.

use std::fmt;

use super::{Axis, Control, LogicalPad};

/// SDL's 16-byte joystick GUID.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Guid(pub [u8; 16]);

/// Bus types SDL writes in a GUID's first two bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bus {
    Usb,
    Bluetooth,
    Other(u16),
}

impl Bus {
    /// The bus number in a GUID (`0x03` USB, `0x05` Bluetooth).
    pub fn code(self) -> u16 {
        match self {
            Bus::Usb => 0x03,
            Bus::Bluetooth => 0x05,
            Bus::Other(code) => code,
        }
    }

    /// The bus for a GUID's number.
    pub fn from_code(code: u16) -> Bus {
        match code {
            0x03 => Bus::Usb,
            0x05 => Bus::Bluetooth,
            other => Bus::Other(other),
        }
    }
}

/// What a GUID says about the device when it carries USB-style ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ids {
    pub bus: Bus,
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
}

impl Guid {
    /// Parses 32 hex digits.
    pub fn parse(hex: &str) -> Option<Guid> {
        let hex = hex.trim();
        if hex.len() != 32 || !hex.is_ascii() {
            return None;
        }
        let mut bytes = [0u8; 16];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
        }
        Some(Guid(bytes))
    }

    /// The GUID SDL builds for a HID device: bus, CRC (zero), vendor, 0,
    /// product, 0, version, 0, all little-endian 16-bit words.
    pub fn from_ids(ids: Ids) -> Guid {
        let mut bytes = [0u8; 16];
        bytes[0..2].copy_from_slice(&ids.bus.code().to_le_bytes());
        bytes[4..6].copy_from_slice(&ids.vendor.to_le_bytes());
        bytes[8..10].copy_from_slice(&ids.product.to_le_bytes());
        bytes[12..14].copy_from_slice(&ids.version.to_le_bytes());
        Guid(bytes)
    }

    fn word(&self, at: usize) -> u16 {
        u16::from_le_bytes([self.0[at], self.0[at + 1]])
    }

    /// The ids, when the GUID has SDL's USB-style layout (zero padding words
    /// and a vendor). `xinput` and name-hashed GUIDs have none.
    pub fn ids(&self) -> Option<Ids> {
        let padded = self.word(6) == 0 && self.word(10) == 0;
        let vendor = self.word(4);
        (padded && vendor != 0).then(|| Ids {
            bus: Bus::from_code(self.word(0)),
            vendor,
            product: self.word(8),
            version: self.word(12),
        })
    }

    /// The same GUID with the CRC word zeroed: SDL matches lines either way.
    fn without_crc(self) -> Guid {
        let mut bytes = self.0;
        bytes[2] = 0;
        bytes[3] = 0;
        Guid(bytes)
    }
}

impl fmt::Display for Guid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Which part of an axis a binding uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Range {
    /// -1..=1.
    Full,
    /// 0..=1 (`+a2`, `+leftx`).
    Positive,
    /// -1..=0 (`-a2`, `-leftx`).
    Negative,
}

/// A device input a field reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    /// `bN`.
    Button(u8),
    /// `aN`, `+aN`, `-aN`, with `~` for inverted.
    Axis {
        index: u8,
        range: Range,
        inverted: bool,
    },
    /// `hN.M`: hat `N`'s bit `M`.
    Hat { index: u8, mask: u8 },
}

/// The Xbox-layout control a field drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Output {
    Button(Control),
    Axis { axis: Axis, range: Range },
}

/// One parsed line.
#[derive(Clone, Debug, PartialEq)]
pub struct Mapping {
    pub guid: Guid,
    pub name: String,
    pub binds: Vec<(Output, Input)>,
    /// `platform:` (e.g. `Windows`, `Linux`), when the line names one.
    pub platform: Option<String>,
    /// `Some(true)` for a line SDL uses only with its
    /// `SDL_GAMECONTROLLER_USE_BUTTON_LABELS` hint on (Nintendo-layout face
    /// buttons bound by *label*: `a` is the right button), `Some(false)` for
    /// its twin used with the hint off (bound by *position*: `a` is the
    /// bottom button), `None` for a line without that hint.
    ///
    /// INVARIANT (#284): Boxon reads every pad by position (the bottom
    /// button is `a`) and swaps labels itself (`ControllerSettings::
    /// nintendo_labels`), so [`Database::parse`] keeps the positional twin
    /// whatever the file's order. Taking the label twin would swap A/B and
    /// X/Y with the setting off and swap them back with it on.
    pub button_labels: Option<bool>,
}

/// Why a line could not be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    BadGuid(String),
    MissingName,
    /// A field that is not `key:value`.
    BadField(String),
    /// An input that is not `bN`, `aN` (with `+`/`-`/`~`) or `hN.M`.
    BadInput {
        field: String,
        value: String,
    },
    /// A line with a GUID and a name but no control at all.
    NoBindings,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::BadGuid(g) => write!(f, "\"{g}\" is not a 32-digit GUID"),
            ParseError::MissingName => write!(f, "the line has no name"),
            ParseError::BadField(field) => write!(f, "\"{field}\" is not key:value"),
            ParseError::BadInput { field, value } => {
                write!(f, "{field}: \"{value}\" is not bN, aN or hN.M")
            }
            ParseError::NoBindings => write!(f, "the line binds no control"),
        }
    }
}

/// SDL's hint choosing between a line bound by label and one bound by
/// position (see [`Mapping::button_labels`]).
const BUTTON_LABELS_HINT: &str = "SDL_GAMECONTROLLER_USE_BUTTON_LABELS";

/// What a `hint:` value says about [`BUTTON_LABELS_HINT`]: `hint:NAME:=1`
/// applies with the hint on, `hint:!NAME:=1` with it off (`:=0` the other
/// way round). `None` for any other hint.
fn button_labels_hint(value: &str) -> Option<bool> {
    let value = value.trim();
    let (negated, rest) = match value.strip_prefix('!') {
        Some(rest) => (true, rest),
        None => (false, value),
    };
    let (name, wanted) = rest.split_once(":=")?;
    if name.trim() != BUTTON_LABELS_HINT {
        return None;
    }
    let on = matches!(wanted.trim(), "1" | "true");
    Some(on != negated)
}

/// Fields SDL lines carry that bind nothing; skipped silently.
const IGNORED_FIELDS: &[&str] = &["platform", "crc", "hint", "sdk>=", "sdk<=", "face", "type"];

fn parse_input(value: &str) -> Option<Input> {
    let value = value.trim();
    let (range, rest) = match value.as_bytes().first()? {
        b'+' => (Range::Positive, &value[1..]),
        b'-' => (Range::Negative, &value[1..]),
        _ => (Range::Full, value),
    };
    let (rest, inverted) = match rest.strip_suffix('~') {
        Some(r) => (r, true),
        None => (rest, false),
    };
    let number = |s: &str| s.parse::<u8>().ok();
    match rest.as_bytes().first()? {
        b'b' if range == Range::Full && !inverted => Some(Input::Button(number(&rest[1..])?)),
        b'a' => Some(Input::Axis {
            index: number(&rest[1..])?,
            range,
            inverted,
        }),
        b'h' if range == Range::Full && !inverted => {
            let (index, mask) = rest[1..].split_once('.')?;
            let mask = number(mask)?;
            // A hat bit is one of SDL's four direction bits.
            matches!(mask, 1 | 2 | 4 | 8).then_some(Input::Hat {
                index: number(index)?,
                mask,
            })
        }
        _ => None,
    }
}

fn parse_output(key: &str) -> Option<Output> {
    let (range, name) = match key.as_bytes().first()? {
        b'+' => (Range::Positive, &key[1..]),
        b'-' => (Range::Negative, &key[1..]),
        _ => (Range::Full, key),
    };
    if let Some(axis) = Axis::from_sdl(name) {
        return Some(Output::Axis { axis, range });
    }
    (range == Range::Full)
        .then(|| Control::from_sdl(name))
        .flatten()
        .map(Output::Button)
}

/// Parses one line. Blank lines and `#` comments are `Ok(None)`. A field this
/// parser does not know (SDL keeps adding controls) is skipped; an input it
/// cannot read fails the line, since half a mapping would press wrong buttons.
pub fn parse_line(line: &str) -> Result<Option<Mapping>, ParseError> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return Ok(None);
    }
    let mut fields = line.split(',');
    let guid_text = fields.next().unwrap_or_default().trim();
    let guid = Guid::parse(guid_text).ok_or_else(|| ParseError::BadGuid(guid_text.to_owned()))?;
    let name = fields.next().map(str::trim).unwrap_or_default();
    if name.is_empty() {
        return Err(ParseError::MissingName);
    }
    let mut binds = Vec::new();
    let mut platform = None;
    let mut button_labels = None;
    for field in fields.map(str::trim).filter(|f| !f.is_empty()) {
        let Some((key, value)) = field.split_once(':') else {
            return Err(ParseError::BadField(field.to_owned()));
        };
        let key = key.trim();
        if key == "platform" {
            platform = Some(value.trim().to_owned());
            continue;
        }
        if key == "hint" {
            button_labels = button_labels.or(button_labels_hint(value));
            continue;
        }
        if IGNORED_FIELDS.contains(&key) {
            continue;
        }
        let Some(output) = parse_output(key) else {
            continue;
        };
        let input = parse_input(value).ok_or_else(|| ParseError::BadInput {
            field: key.to_owned(),
            value: value.trim().to_owned(),
        })?;
        binds.push((output, input));
    }
    if binds.is_empty() {
        return Err(ParseError::NoBindings);
    }
    Ok(Some(Mapping {
        guid,
        name: name.to_owned(),
        binds,
        platform,
        button_labels,
    }))
}

/// A device's state in SDL's raw terms; see the module docs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RawState {
    /// Bit `n` is button `bN`.
    pub buttons: u64,
    /// `aN`, each -1..=1.
    pub axes: Vec<f32>,
    /// `hN`, SDL bits (0 centred).
    pub hats: Vec<u8>,
}

impl RawState {
    pub fn button(&self, index: u8) -> bool {
        index < 64 && self.buttons & (1 << index) != 0
    }

    /// Sets button `bN` (indices past 63 are ignored).
    pub fn press(&mut self, index: u8) {
        if index < 64 {
            self.buttons |= 1 << index;
        }
    }
}

/// SDL's hat bits for a HID hat switch: `0` up, clockwise to `7` up-left,
/// anything else centred.
pub fn hat_bits(direction: u32) -> u8 {
    match direction {
        0 => 1,
        1 => 1 | 2,
        2 => 2,
        3 => 2 | 4,
        4 => 4,
        5 => 4 | 8,
        6 => 8,
        7 => 8 | 1,
        _ => 0,
    }
}

/// A raw `[min, max]` value as -1..=1, SDL's normalization.
pub fn normalize(value: i64, min: i64, max: i64) -> f32 {
    if max <= min {
        return 0.0;
    }
    let unit = (value.clamp(min, max) - min) as f64 / (max - min) as f64;
    (unit * 2.0 - 1.0) as f32
}

impl Mapping {
    /// The value an input has under `range`, 0..=1 for half ranges and
    /// buttons, -1..=1 for a full axis.
    fn read(raw: &RawState, input: Input) -> f32 {
        match input {
            Input::Button(index) => f32::from(u8::from(raw.button(index))),
            Input::Hat { index, mask } => {
                let bits = raw.hats.get(usize::from(index)).copied().unwrap_or(0);
                f32::from(u8::from(bits & mask != 0))
            }
            Input::Axis {
                index,
                range,
                inverted,
            } => {
                let mut v = raw.axes.get(usize::from(index)).copied().unwrap_or(0.0);
                if v.is_nan() {
                    v = 0.0;
                }
                if inverted {
                    v = -v;
                }
                match range {
                    Range::Full => v.clamp(-1.0, 1.0),
                    Range::Positive => v.clamp(0.0, 1.0),
                    Range::Negative => (-v).clamp(0.0, 1.0),
                }
            }
        }
    }

    /// The Xbox-layout pad this mapping makes of `raw`.
    ///
    /// SDL semantics: an axis drives a button past half way (towards its
    /// positive end; `-aN` and `aN~` read the other way); a button or hat
    /// drives an axis (or its half) fully; a full axis drives a trigger from
    /// -1 (released) to 1 (pressed). Several fields on one control combine:
    /// buttons with OR, axes by the largest magnitude.
    pub fn apply(&self, raw: &RawState) -> LogicalPad {
        let mut pad = LogicalPad::default();
        for &(output, input) in &self.binds {
            let full_axis = matches!(
                input,
                Input::Axis {
                    range: Range::Full,
                    ..
                }
            );
            let v = Self::read(raw, input);
            match output {
                Output::Button(control) => {
                    // Past half way towards the positive end: a full trigger
                    // axis resting at -1 is released, a stick needs a real push.
                    if v > 0.5 {
                        pad.press(control);
                    }
                }
                Output::Axis { axis, range } => {
                    let value = if axis.is_trigger() {
                        // A full axis rests at -1 for a trigger.
                        if full_axis { (v + 1.0) / 2.0 } else { v }
                    } else {
                        match range {
                            Range::Full => v,
                            Range::Positive => v.abs(),
                            Range::Negative => -v.abs(),
                        }
                    };
                    // SDL's Y axes grow downwards; Boxon's grow upwards.
                    let value = if axis.is_y() { -value } else { value };
                    let slot = &mut pad.axes[axis.index()];
                    if value.abs() > slot.abs() {
                        *slot = value;
                    }
                }
            }
        }
        pad
    }
}

/// A database line that failed, by line number from 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineError {
    pub line: usize,
    pub error: ParseError,
}

/// Mapping lines, later ones winning for the same GUID.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Database {
    entries: Vec<Mapping>,
}

/// What reading a database text found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Loaded {
    pub database: Database,
    pub errors: Vec<LineError>,
    /// Lines for another platform, left out.
    pub other_platform: usize,
    /// Label-bound lines left out for their positional twin
    /// ([`Mapping::button_labels`]).
    pub label_twins: usize,
}

impl Database {
    /// Reads `text`, keeping lines with no platform or with `platform`
    /// (case ignored; `None` keeps every line).
    pub fn parse(text: &str, platform: Option<&str>) -> Loaded {
        let mut loaded = Loaded::default();
        for (n, line) in text.lines().enumerate() {
            match parse_line(line) {
                Ok(None) => {}
                Ok(Some(mapping)) => {
                    let wanted = match (platform, mapping.platform.as_deref()) {
                        (Some(want), Some(has)) => want.eq_ignore_ascii_case(has),
                        _ => true,
                    };
                    if !wanted {
                        loaded.other_platform += 1;
                    } else if loaded.database.insert_preferring_position(mapping) {
                        loaded.label_twins += 1;
                    }
                }
                Err(error) => loaded.errors.push(LineError { line: n + 1, error }),
            }
        }
        loaded
    }

    /// Adds `mapping` like [`Database::insert`], except that a line bound by
    /// label never replaces its positional twin, and a positional line always
    /// replaces a label one ([`Mapping::button_labels`]). Returns whether a
    /// label-bound line lost to its twin (either way round).
    fn insert_preferring_position(&mut self, mapping: Mapping) -> bool {
        let guid = mapping.guid.without_crc();
        let Some(existing) = self
            .entries
            .iter()
            .find(|m| m.guid.without_crc() == guid)
        else {
            self.entries.push(mapping);
            return false;
        };
        match (existing.button_labels, mapping.button_labels) {
            (Some(false) | None, Some(true)) => true,
            (Some(true), Some(false) | None) => {
                self.insert(mapping);
                true
            }
            _ => {
                self.insert(mapping);
                false
            }
        }
    }

    /// Adds `mapping`, replacing an entry with the same GUID.
    pub fn insert(&mut self, mapping: Mapping) {
        self.entries
            .retain(|m| m.guid.without_crc() != mapping.guid.without_crc());
        self.entries.push(mapping);
    }

    /// `other`'s lines over these.
    pub fn overlay(&mut self, other: &Database) {
        for mapping in &other.entries {
            self.insert(mapping.clone());
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[Mapping] {
        &self.entries
    }

    /// The line for a device: the same GUID (CRC ignored), else the same
    /// vendor and product on any bus and version, as SDL falls back.
    pub fn lookup(&self, guid: Guid) -> Option<&Mapping> {
        let exact = guid.without_crc();
        if let Some(found) = self
            .entries
            .iter()
            .rev()
            .find(|m| m.guid.without_crc() == exact)
        {
            return Some(found);
        }
        let ids = guid.ids()?;
        self.entries.iter().rev().find(|m| {
            m.guid
                .ids()
                .is_some_and(|i| i.vendor == ids.vendor && i.product == ids.product)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DS4: &str = "030000004c050000c405000000000000,PS4 Pad,a:b1,b:b2,back:b8,\
        dpdown:h0.4,dpleft:h0.8,dpright:h0.2,dpup:h0.1,guide:b12,leftshoulder:b4,\
        leftstick:b10,lefttrigger:a3,leftx:a0,lefty:a1,rightshoulder:b5,rightstick:b11,\
        righttrigger:a4,rightx:a2,righty:a5,start:b9,x:b0,y:b3,touchpad:b13,platform:Windows,";

    fn mapping(line: &str) -> Mapping {
        parse_line(line).unwrap().unwrap()
    }

    #[test]
    fn guid_round_trips_and_carries_ids() {
        let guid = Guid::parse("030000004c050000c405000000000000").unwrap();
        assert_eq!(guid.to_string(), "030000004c050000c405000000000000");
        let ids = guid.ids().unwrap();
        assert_eq!(
            ids,
            Ids {
                bus: Bus::Usb,
                vendor: 0x054c,
                product: 0x05c4,
                version: 0
            }
        );
        assert_eq!(Guid::from_ids(ids), guid);
        let bt = Guid::from_ids(Ids {
            bus: Bus::Bluetooth,
            version: 0x8111,
            ..ids
        });
        assert_eq!(bt.to_string(), "050000004c050000c405000011810000");
        assert_eq!(bt.ids().unwrap().bus, Bus::Bluetooth);
        // `xinput` and name-hashed GUIDs carry no ids.
        assert_eq!(
            Guid::parse("78696e70757401000000000000000000")
                .unwrap()
                .ids(),
            None
        );
        for bad in [
            "",
            "xyz",
            "030000004c050000c40500000000000",
            "03000000 4c050000c405000000000000",
        ] {
            assert_eq!(Guid::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn buttons_axes_and_hats_parse() {
        let m = mapping(DS4);
        assert_eq!(m.name, "PS4 Pad");
        assert_eq!(m.platform.as_deref(), Some("Windows"));
        assert_eq!(m.binds.len(), 22);
        assert!(
            m.binds
                .contains(&(Output::Button(Control::A), Input::Button(1)))
        );
        assert!(m.binds.contains(&(
            Output::Button(Control::DpDown),
            Input::Hat { index: 0, mask: 4 }
        )));
        assert!(m.binds.contains(&(
            Output::Axis {
                axis: Axis::LeftTrigger,
                range: Range::Full
            },
            Input::Axis {
                index: 3,
                range: Range::Full,
                inverted: false
            }
        )));
    }

    #[test]
    fn inverted_and_half_axes_parse() {
        let m = mapping(
            "03000000000000000000000000000000,Half,+leftx:b2,-leftx:b3,lefty:a1~,\
             righttrigger:+a5,lefttrigger:-a4~,a:+a6,",
        );
        let expect = [
            (
                Output::Axis {
                    axis: Axis::LeftX,
                    range: Range::Positive,
                },
                Input::Button(2),
            ),
            (
                Output::Axis {
                    axis: Axis::LeftX,
                    range: Range::Negative,
                },
                Input::Button(3),
            ),
            (
                Output::Axis {
                    axis: Axis::LeftY,
                    range: Range::Full,
                },
                Input::Axis {
                    index: 1,
                    range: Range::Full,
                    inverted: true,
                },
            ),
            (
                Output::Axis {
                    axis: Axis::RightTrigger,
                    range: Range::Full,
                },
                Input::Axis {
                    index: 5,
                    range: Range::Positive,
                    inverted: false,
                },
            ),
            (
                Output::Axis {
                    axis: Axis::LeftTrigger,
                    range: Range::Full,
                },
                Input::Axis {
                    index: 4,
                    range: Range::Negative,
                    inverted: true,
                },
            ),
            (
                Output::Button(Control::A),
                Input::Axis {
                    index: 6,
                    range: Range::Positive,
                    inverted: false,
                },
            ),
        ];
        assert_eq!(m.binds, expect);
        assert_eq!(m.platform, None);
    }

    #[test]
    fn malformed_lines_say_why() {
        assert_eq!(parse_line(""), Ok(None));
        assert_eq!(parse_line("  # a comment"), Ok(None));
        assert_eq!(
            parse_line("nothex,Name,a:b0"),
            Err(ParseError::BadGuid("nothex".into()))
        );
        assert_eq!(
            parse_line("030000004c050000c405000000000000,"),
            Err(ParseError::MissingName)
        );
        assert_eq!(
            parse_line("030000004c050000c405000000000000,N,a"),
            Err(ParseError::BadField("a".into()))
        );
        for value in ["x1", "b", "+b1", "b1~", "h0", "h0.3", "a300", "-h0.1"] {
            let line = format!("030000004c050000c405000000000000,N,a:{value}");
            assert_eq!(
                parse_line(&line),
                Err(ParseError::BadInput {
                    field: "a".into(),
                    value: value.into()
                }),
                "{value}"
            );
        }
        assert_eq!(
            parse_line("030000004c050000c405000000000000,N,platform:Linux,crc:1234"),
            Err(ParseError::NoBindings)
        );
        // Unknown controls (newer SDL) and hints are skipped, not fatal.
        let m = mapping("030000004c050000c405000000000000,N,a:b0,misc6:b9,hint:!X:=1,crc:ab12,");
        assert_eq!(m.binds, [(Output::Button(Control::A), Input::Button(0))]);
        assert_eq!(m.button_labels, None);
    }

    /// `#284` review: SDL ships Nintendo-layout pads as two lines with the
    /// same GUID, one bound by label (`hint:SDL_GAMECONTROLLER_USE_BUTTON_LABELS:=1`)
    /// and one by position (`hint:!...:=1`). Boxon reads by position, so the
    /// positional twin is kept in either order (before, the later line won).
    #[test]
    fn the_positional_twin_of_a_button_label_line_is_kept() {
        const GUID: &str = "03000000c82d00000160000000000000";
        let labels = format!(
            "{GUID},Pad by label,a:b1,b:b0,x:b4,y:b3,hint:SDL_GAMECONTROLLER_USE_BUTTON_LABELS:=1,platform:Windows,"
        );
        let position = format!(
            "{GUID},Pad by position,a:b0,b:b1,x:b3,y:b4,hint:!SDL_GAMECONTROLLER_USE_BUTTON_LABELS:=1,platform:Windows,"
        );
        assert_eq!(mapping(&labels).button_labels, Some(true));
        assert_eq!(mapping(&position).button_labels, Some(false));
        assert_eq!(
            mapping(&format!(
                "{GUID},N,a:b0,hint:!SDL_GAMECONTROLLER_USE_BUTTON_LABELS:=0"
            ))
            .button_labels,
            Some(true)
        );
        let guid = Guid::parse(GUID).unwrap();
        let mut bottom = RawState::default();
        bottom.press(0);
        for text in [
            format!("{labels}\n{position}\n"),
            format!("{position}\n{labels}\n"),
        ] {
            let loaded = Database::parse(&text, Some("Windows"));
            assert_eq!((loaded.database.len(), loaded.label_twins), (1, 1));
            let line = loaded.database.lookup(guid).unwrap();
            assert_eq!(line.name, "Pad by position");
            assert!(line.apply(&bottom).is_pressed(Control::A), "bottom is A");
        }
        // A label-bound line with no twin is still used.
        let alone = Database::parse(&labels, Some("Windows"));
        assert_eq!((alone.database.len(), alone.label_twins), (1, 0));
        // A user file still overrides a built-in line either way.
        let mut db = Database::parse(&position, None).database;
        db.overlay(&alone.database);
        assert_eq!(db.lookup(guid).unwrap().name, "Pad by label");
    }

    #[test]
    fn apply_follows_sdl_semantics_and_flips_y_up() {
        let m = mapping(DS4);
        let mut raw = RawState {
            buttons: 0,
            // lx, ly (down), rx, l2, r2, ry
            axes: vec![1.0, 1.0, -0.5, -1.0, 1.0, -1.0],
            hats: vec![hat_bits(1)],
        };
        raw.press(1); // cross
        raw.press(13); // touchpad
        let pad = m.apply(&raw);
        assert!(pad.is_pressed(Control::A) && pad.is_pressed(Control::Touchpad));
        assert!(pad.is_pressed(Control::DpUp) && pad.is_pressed(Control::DpRight));
        assert!(!pad.is_pressed(Control::DpDown));
        assert_eq!(pad.axis(Axis::LeftX), 1.0);
        assert_eq!(pad.axis(Axis::LeftY), -1.0, "down on the device is down");
        assert_eq!(pad.axis(Axis::RightY), 1.0);
        assert_eq!(
            pad.axis(Axis::LeftTrigger),
            0.0,
            "a resting full-axis trigger"
        );
        assert_eq!(pad.axis(Axis::RightTrigger), 1.0);

        // Buttons drive half axes; an axis past half way drives a button.
        let m =
            mapping("03000000000000000000000000000000,N,+leftx:b0,-leftx:b1,a:+a0,lefttrigger:b2,");
        let mut raw = RawState {
            axes: vec![0.6],
            ..RawState::default()
        };
        raw.press(1);
        raw.press(2);
        let pad = m.apply(&raw);
        assert_eq!(pad.axis(Axis::LeftX), -1.0);
        assert!(pad.is_pressed(Control::A));
        assert_eq!(pad.axis(Axis::LeftTrigger), 1.0);
        // Missing inputs read as released.
        assert_eq!(m.apply(&RawState::default()), LogicalPad::default());
    }

    #[test]
    fn database_filters_platform_overrides_and_falls_back_to_ids() {
        let text = format!(
            "# comment\n{DS4}\n\
             030000004c050000c405000000000000,Linux Pad,a:b0,platform:Linux,\n\
             garbage line\n"
        );
        let loaded = Database::parse(&text, Some("windows"));
        assert_eq!(loaded.database.len(), 1);
        assert_eq!(loaded.other_platform, 1);
        assert_eq!(loaded.errors.len(), 1);
        assert_eq!(loaded.errors[0].line, 4);

        let mut db = loaded.database;
        let user = Database::parse(
            "030000004c050000c405000000000000,Mine,a:b2,platform:Windows",
            Some("Windows"),
        );
        db.overlay(&user.database);
        assert_eq!(db.len(), 1, "the user line replaces the built-in one");
        let guid = Guid::parse("030000004c050000c405000000000000").unwrap();
        assert_eq!(db.lookup(guid).unwrap().name, "Mine");
        // Bluetooth with a version still finds the USB line by ids.
        let bt = Guid::from_ids(Ids {
            bus: Bus::Bluetooth,
            vendor: 0x054c,
            product: 0x05c4,
            version: 0x0100,
        });
        assert_eq!(db.lookup(bt).unwrap().name, "Mine");
        let other = Guid::from_ids(Ids {
            bus: Bus::Usb,
            vendor: 1,
            product: 2,
            version: 0,
        });
        assert!(db.lookup(other).is_none());
    }

    #[test]
    fn normalize_and_hat_bits() {
        assert_eq!(normalize(0, 0, 255), -1.0);
        assert_eq!(normalize(255, 0, 255), 1.0);
        assert!(normalize(128, 0, 255).abs() < 0.01);
        assert_eq!(normalize(-40000, -32768, 32767), -1.0);
        assert_eq!(normalize(5, 3, 3), 0.0);
        assert_eq!(
            (0..9).map(hat_bits).collect::<Vec<_>>(),
            [1, 3, 2, 6, 4, 12, 8, 9, 0]
        );
        assert_eq!(hat_bits(15), 0);
    }
}

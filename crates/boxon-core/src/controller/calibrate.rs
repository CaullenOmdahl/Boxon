//! Per-device stick and trigger calibration (`#297`): one model, applied in
//! one place ([`super::remap::Mapper::apply`]) for every input backend (Wine
//! HID, native Windows, the `#296` SDL3 library, XInput).
//!
//! A [`PadCal`] is the *user* layer. It sits on top of whatever the device
//! path already calibrated: SDL3 applies a pad's factory calibration itself,
//! and Boxon's HID reader applies the Switch Pro's SPI factory calibration
//! (`boxon-hle` `switch_hid`) before the mapping line. Nothing here reads a
//! device.
//!
//! Per stick, in order:
//!
//! 1. **Centre and range** per axis ([`AxisCal`]): the reading at rest maps
//!    to 0, the reading at full deflection on either side to -1 / 1,
//!    piecewise linear, clamped to -1..=1.
//! 2. **Radial shaping** ([`StickCal::shape`]): the deflection's radius is
//!    measured against the stick's [`Gate`] (circle, square or octagon), so
//!    "full" means "at the gate" in every direction; within that radius the
//!    dead zone reads 0, the outer range reads full, and the anti-dead zone
//!    is where the output starts just past the dead zone. The vector keeps
//!    its direction; each axis is clamped to -1..=1.
//!
//! Triggers ([`TriggerCal`]): a dead zone and the reading that is full.
//!
//! INVARIANT (#297): [`PadCal::default`] is the exact identity: every
//! reading, full diagonals included (`(1, 1)` stays `(1, 1)`, as XInput and
//! `#222` hand it to the title), comes out bit for bit as it went in (a
//! stick at rest reads `+0` even when it came in as `-0`). The
//! shaping scales the vector by `shaped / radius`, which is exactly 1 when
//! nothing is set, and never clamps the magnitude to the gate.
//!
//! Persistence: [`ControllerSettings::calibration`](super::ControllerSettings)
//! keyed [`ALL_DEVICES`] (every pad without its own entry) or by
//! [`DeviceKey::id`] (`vvvv:pppp`, or `vvvv:pppp:serial` when the device
//! reports a serial), exported as `BOXON_PAD_CAL` by [`encode`] and read back
//! by [`decode`]. A device entry replaces `all` whole.
//!
//! IMU calibration is out of scope: the title's pad reading has no motion
//! fields (gyro is disabled with that reason, `Family::support`), so a bias
//! and scale would have no consumer.
//!
//! Threading: values only.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

/// The key of the calibration every pad without its own entry gets.
pub const ALL_DEVICES: &str = "all";

/// Largest radial or trigger dead zone.
pub const MAX_DEADZONE: f32 = 0.5;

/// Largest anti-dead zone.
pub const MAX_ANTI_DEADZONE: f32 = 0.5;

/// Smallest distance between a dead zone and the reading that is full, and
/// between an axis's centre and either end of its range.
pub const MIN_SPAN: f32 = 0.05;

/// Largest captured centre offset.
pub const MAX_CENTER: f32 = 0.5;

/// The shape of a stick's gate: where full deflection is, per direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Gate {
    /// Full at radius 1 in every direction (most modern sticks).
    #[default]
    Circle,
    /// Full when either axis is full (corners at `(1, 1)`).
    Square,
    /// A regular octagon with its corners on the axes and the diagonals,
    /// all at radius 1 (notched gates).
    Octagon,
}

impl Gate {
    pub const ALL: [Gate; 3] = [Gate::Circle, Gate::Square, Gate::Octagon];

    pub fn as_str(self) -> &'static str {
        match self {
            Gate::Circle => "circle",
            Gate::Square => "square",
            Gate::Octagon => "octagon",
        }
    }

    pub fn parse(raw: &str) -> Option<Gate> {
        Gate::ALL
            .into_iter()
            .find(|g| g.as_str().eq_ignore_ascii_case(raw.trim()))
    }

    /// The deflection's radius in units of this gate: 1 at the gate in every
    /// direction. A norm, so it grows linearly along every ray.
    pub fn radius(self, x: f32, y: f32) -> f32 {
        match self {
            Gate::Circle => x.hypot(y),
            Gate::Square => x.abs().max(y.abs()),
            Gate::Octagon => {
                // Edge normals at 22.5 deg + k * 45 deg; the apothem is
                // cos(22.5 deg) for corners at radius 1.
                const COS: f32 = 0.923_879_5;
                const SIN: f32 = 0.382_683_43;
                let (x, y) = (x.abs(), y.abs());
                (x * COS + y * SIN).max(x * SIN + y * COS) / COS
            }
        }
    }
}

/// One axis's centre and range: the readings at rest and at full deflection
/// on either side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AxisCal {
    pub center: f32,
    pub min: f32,
    pub max: f32,
}

impl Default for AxisCal {
    fn default() -> Self {
        AxisCal {
            center: 0.0,
            min: -1.0,
            max: 1.0,
        }
    }
}

impl AxisCal {
    /// `raw` mapped to -1..=1: `center` to 0, `min` to -1, `max` to 1,
    /// linear on each side. Any unit works (the Switch factory layer uses
    /// 12-bit counts); the default is the identity on -1..=1.
    pub fn apply(&self, raw: f32) -> f32 {
        let v = raw - self.center;
        let v = if v >= 0.0 {
            v / (self.max - self.center)
        } else {
            v / (self.center - self.min)
        };
        if v.is_nan() { 0.0 } else { v.clamp(-1.0, 1.0) }
    }

    /// Finite, centre within [`MAX_CENTER`], each end at least [`MIN_SPAN`]
    /// from the centre and within -1..=1.
    fn sanitized(self) -> AxisCal {
        let d = AxisCal::default();
        let center = finite_or(self.center, d.center).clamp(-MAX_CENTER, MAX_CENTER);
        AxisCal {
            center,
            min: finite_or(self.min, d.min).clamp(-1.0, center - MIN_SPAN),
            max: finite_or(self.max, d.max).clamp(center + MIN_SPAN, 1.0),
        }
    }
}

fn finite_or(v: f32, default: f32) -> f32 {
    if v.is_finite() { v } else { default }
}

/// One stick.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StickCal {
    pub x: AxisCal,
    pub y: AxisCal,
    /// Radial dead zone, in gate units, 0 to [`MAX_DEADZONE`].
    pub deadzone: f32,
    /// Where the output starts just past the dead zone, 0 to
    /// [`MAX_ANTI_DEADZONE`] (for a title with its own dead zone).
    pub anti_deadzone: f32,
    /// The radius that already reads full, above `deadzone`, up to 1.
    pub outer: f32,
    pub gate: Gate,
}

impl Default for StickCal {
    fn default() -> Self {
        StickCal {
            x: AxisCal::default(),
            y: AxisCal::default(),
            deadzone: 0.0,
            anti_deadzone: 0.0,
            outer: 1.0,
            gate: Gate::Circle,
        }
    }
}

impl StickCal {
    /// A reading (Y up) through centre/range, then the radial shaping.
    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        self.shape(self.x.apply(x), self.y.apply(y))
    }

    /// The radial shaping alone: dead zone, outer range and anti-dead zone
    /// on the radius in [`Gate`] units, direction kept, each axis clamped.
    ///
    /// INVARIANT (#297): with the defaults `scale` is `radius / radius`,
    /// exactly 1, so the reading passes bit for bit (`(1, 1)` included);
    /// the output magnitude never falls as the deflection grows along a ray.
    pub fn shape(&self, x: f32, y: f32) -> (f32, f32) {
        let radius = self.gate.radius(x, y);
        if !radius.is_finite() || radius <= self.deadzone || radius == 0.0 {
            return (0.0, 0.0);
        }
        let t = (radius - self.deadzone) / (self.outer - self.deadzone);
        let shaped = self.anti_deadzone + (1.0 - self.anti_deadzone) * t;
        let scale = shaped / radius;
        ((x * scale).clamp(-1.0, 1.0), (y * scale).clamp(-1.0, 1.0))
    }

    fn sanitized(self) -> StickCal {
        let d = StickCal::default();
        let deadzone = finite_or(self.deadzone, d.deadzone).clamp(0.0, MAX_DEADZONE);
        StickCal {
            x: self.x.sanitized(),
            y: self.y.sanitized(),
            deadzone,
            anti_deadzone: finite_or(self.anti_deadzone, d.anti_deadzone)
                .clamp(0.0, MAX_ANTI_DEADZONE),
            outer: finite_or(self.outer, d.outer).clamp(deadzone + MIN_SPAN, 1.0),
            gate: self.gate,
        }
    }
}

/// One trigger: readings up to `deadzone` are 0, `max` and above are full.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TriggerCal {
    pub deadzone: f32,
    pub max: f32,
}

impl Default for TriggerCal {
    fn default() -> Self {
        TriggerCal {
            deadzone: 0.0,
            max: 1.0,
        }
    }
}

impl TriggerCal {
    /// A 0..=1 reading shaped; the default is the identity.
    pub fn apply(&self, v: f32) -> f32 {
        if v.is_nan() || v <= self.deadzone {
            return 0.0;
        }
        ((v - self.deadzone) / (self.max - self.deadzone)).clamp(0.0, 1.0)
    }

    fn sanitized(self) -> TriggerCal {
        let d = TriggerCal::default();
        let deadzone = finite_or(self.deadzone, d.deadzone).clamp(0.0, MAX_DEADZONE);
        TriggerCal {
            deadzone,
            max: finite_or(self.max, d.max).clamp(deadzone + MIN_SPAN, 1.0),
        }
    }
}

/// A pad's user calibration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PadCal {
    pub left: StickCal,
    pub right: StickCal,
    pub left_trigger: TriggerCal,
    pub right_trigger: TriggerCal,
}

impl PadCal {
    /// A logical pad's axes ([`super::Axis`] order: sticks Y up, triggers
    /// 0..=1) calibrated.
    pub fn apply(&self, axes: [f32; 6]) -> [f32; 6] {
        let [lx, ly, rx, ry, lt, rt] = axes;
        let (lx, ly) = self.left.apply(lx, ly);
        let (rx, ry) = self.right.apply(rx, ry);
        [
            lx,
            ly,
            rx,
            ry,
            self.left_trigger.apply(lt),
            self.right_trigger.apply(rt),
        ]
    }

    /// Every value finite and within its limits. Idempotent.
    pub fn sanitized(&self) -> PadCal {
        PadCal {
            left: self.left.sanitized(),
            right: self.right.sanitized(),
            left_trigger: self.left_trigger.sanitized(),
            right_trigger: self.right_trigger.sanitized(),
        }
    }

    pub fn is_identity(&self) -> bool {
        *self == PadCal::default()
    }
}

/// Which physical device a calibration belongs to.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceKey {
    pub vendor: u16,
    pub product: u16,
    /// [`DeviceKey::serial`]-normalized, never empty.
    pub serial: Option<String>,
}

impl DeviceKey {
    pub fn new(vendor: u16, product: u16, serial: Option<&str>) -> DeviceKey {
        DeviceKey {
            vendor,
            product,
            serial: serial.and_then(DeviceKey::serial),
        }
    }

    /// A serial as keys hold it: ASCII letters and digits only, lower case,
    /// at most 64 (so `A0:AB:51:..`, `a0-ab-51-..` and `a0ab51..` from
    /// different hosts are one device); `None` when nothing is left.
    pub fn serial(raw: &str) -> Option<String> {
        let s: String = raw
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .take(64)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        (!s.is_empty()).then_some(s)
    }

    /// The persisted id: `054c:0ce6` or `054c:0ce6:a0ab51123456`.
    pub fn id(&self) -> String {
        let mut id = format!("{:04x}:{:04x}", self.vendor, self.product);
        if let Some(serial) = &self.serial {
            let _ = write!(id, ":{serial}");
        }
        id
    }

    /// Reads an id; case and separators in the serial are normalized.
    pub fn parse(raw: &str) -> Option<DeviceKey> {
        let mut parts = raw.trim().splitn(3, ':');
        let hex = |p: Option<&str>| {
            let p = p?.trim();
            (p.len() == 4)
                .then(|| u16::from_str_radix(p, 16).ok())
                .flatten()
        };
        let vendor = hex(parts.next())?;
        let product = hex(parts.next())?;
        let serial = match parts.next() {
            None => None,
            Some(s) => Some(DeviceKey::serial(s)?),
        };
        Some(DeviceKey {
            vendor,
            product,
            serial,
        })
    }
}

/// Whether a calibration key is usable: [`ALL_DEVICES`] or a device id.
pub fn key_ok(key: &str) -> bool {
    key == ALL_DEVICES || DeviceKey::parse(key).is_some()
}

/// The canonical key: `all`, or the device id normalized.
pub fn canonical_key(key: &str) -> Option<String> {
    if key.trim() == ALL_DEVICES {
        return Some(ALL_DEVICES.to_owned());
    }
    DeviceKey::parse(key).map(|k| k.id())
}

/// How a pad's calibration was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Match {
    /// Its own ids and serial.
    Serial,
    /// Its ids (an entry without a serial).
    Ids,
    /// The pad reports no serial and exactly one entry has its ids.
    OnlyEntry,
    /// No entry of its own: [`ALL_DEVICES`].
    All,
}

/// The calibrations of a run, resolved once for lookups that allocate
/// nothing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Calibrations {
    pub all: PadCal,
    pub devices: Vec<(DeviceKey, PadCal)>,
}

impl Calibrations {
    /// From persisted entries; unusable keys are skipped.
    pub fn new(entries: &BTreeMap<String, PadCal>) -> Calibrations {
        let mut out = Calibrations::default();
        for (key, cal) in entries {
            if key == ALL_DEVICES {
                out.all = cal.sanitized();
            } else if let Some(device) = DeviceKey::parse(key) {
                out.devices.push((device, cal.sanitized()));
            }
        }
        out
    }

    /// The calibration of the pad with these ids and (raw) serial: its own
    /// serial's entry, else its ids' entry without a serial, else (a pad that
    /// reports no serial) the one entry with its ids, else `all`.
    pub fn lookup(&self, vendor: u16, product: u16, serial: Option<&str>) -> (&PadCal, Match) {
        let ids = |k: &DeviceKey| k.vendor == vendor && k.product == product;
        let serial = serial.and_then(DeviceKey::serial);
        if let Some(serial) = &serial
            && let Some((_, cal)) = self
                .devices
                .iter()
                .find(|(k, _)| ids(k) && k.serial.as_ref() == Some(serial))
        {
            return (cal, Match::Serial);
        }
        if let Some((_, cal)) = self
            .devices
            .iter()
            .find(|(k, _)| ids(k) && k.serial.is_none())
        {
            return (cal, Match::Ids);
        }
        if serial.is_none() {
            let mut same = self.devices.iter().filter(|(k, _)| ids(k));
            if let (Some((_, cal)), None) = (same.next(), same.next()) {
                return (cal, Match::OnlyEntry);
            }
        }
        (&self.all, Match::All)
    }
}

/// Something in `BOXON_PAD_CAL` that had to be dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalNote {
    pub key: String,
    pub entry: String,
}

impl std::fmt::Display for CalNote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "calibration {}: unusable entry \"{}\"",
            self.key, self.entry
        )
    }
}

fn axis_fields(a: &AxisCal) -> String {
    format!("{}/{}/{}", a.center, a.min, a.max)
}

/// `BOXON_PAD_CAL`: entries `key=field,field` joined by `|`, each field only
/// where it differs from the default (an identity device entry is `key=`):
///
/// | field | value |
/// | --- | --- |
/// | `lx` `ly` `rx` `ry` | `center/min/max` |
/// | `ls` `rs` | `deadzone/anti_deadzone/outer/gate` |
/// | `lt` `rt` | `deadzone/max` |
///
/// e.g. `all=ls:0.1/0/1/circle|054c:0ce6:a0ab51123456=lx:0.02/-0.97/0.95`.
pub fn encode(entries: &BTreeMap<String, PadCal>) -> String {
    let d = PadCal::default();
    entries
        .iter()
        .map(|(key, cal)| {
            let mut fields = Vec::new();
            for (name, stick, base) in [("l", &cal.left, &d.left), ("r", &cal.right, &d.right)] {
                for (axis, a, b) in [("x", &stick.x, &base.x), ("y", &stick.y, &base.y)] {
                    if a != b {
                        fields.push(format!("{name}{axis}:{}", axis_fields(a)));
                    }
                }
                if (stick.deadzone, stick.anti_deadzone, stick.outer, stick.gate)
                    != (base.deadzone, base.anti_deadzone, base.outer, base.gate)
                {
                    fields.push(format!(
                        "{name}s:{}/{}/{}/{}",
                        stick.deadzone,
                        stick.anti_deadzone,
                        stick.outer,
                        stick.gate.as_str()
                    ));
                }
            }
            for (name, t) in [("lt", &cal.left_trigger), ("rt", &cal.right_trigger)] {
                if *t != TriggerCal::default() {
                    fields.push(format!("{name}:{}/{}", t.deadzone, t.max));
                }
            }
            format!("{key}={}", fields.join(","))
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// Reads [`encode`]'s format. Unusable keys and fields are dropped and
/// reported; the rest of the entry keeps its defaults. Values are not
/// sanitized here (`ControllerSettings::normalized` does it).
pub fn decode(raw: &str) -> (BTreeMap<String, PadCal>, Vec<CalNote>) {
    let mut entries = BTreeMap::new();
    let mut notes = Vec::new();
    for part in raw.split('|').map(str::trim).filter(|p| !p.is_empty()) {
        let (key, fields) = part.split_once('=').unwrap_or((part, ""));
        let Some(key) = canonical_key(key) else {
            notes.push(CalNote {
                key: key.trim().to_owned(),
                entry: part.to_owned(),
            });
            continue;
        };
        let cal: &mut PadCal = entries.entry(key.clone()).or_default();
        for field in fields.split(',').map(str::trim).filter(|f| !f.is_empty()) {
            if !decode_field(cal, field) {
                notes.push(CalNote {
                    key: key.clone(),
                    entry: field.to_owned(),
                });
            }
        }
    }
    (entries, notes)
}

fn decode_field(cal: &mut PadCal, field: &str) -> bool {
    let Some((name, values)) = field.split_once(':') else {
        return false;
    };
    let values: Vec<&str> = values.split('/').map(str::trim).collect();
    let nums = |n: usize| -> Option<Vec<f32>> {
        (values.len() >= n)
            .then(|| values[..n].iter().map(|v| v.parse::<f32>().ok()).collect())
            .flatten()
    };
    let axis = |a: &mut AxisCal| match nums(3).as_deref() {
        Some(&[center, min, max]) if values.len() == 3 => {
            *a = AxisCal { center, min, max };
            true
        }
        _ => false,
    };
    let stick = |s: &mut StickCal| match (nums(3).as_deref(), values.get(3)) {
        (Some(&[deadzone, anti_deadzone, outer]), Some(gate)) if values.len() == 4 => {
            let Some(gate) = Gate::parse(gate) else {
                return false;
            };
            s.deadzone = deadzone;
            s.anti_deadzone = anti_deadzone;
            s.outer = outer;
            s.gate = gate;
            true
        }
        _ => false,
    };
    let trigger = |t: &mut TriggerCal| match nums(2).as_deref() {
        Some(&[deadzone, max]) if values.len() == 2 => {
            *t = TriggerCal { deadzone, max };
            true
        }
        _ => false,
    };
    match name.trim() {
        "lx" => axis(&mut cal.left.x),
        "ly" => axis(&mut cal.left.y),
        "rx" => axis(&mut cal.right.x),
        "ry" => axis(&mut cal.right.y),
        "ls" => stick(&mut cal.left),
        "rs" => stick(&mut cal.right),
        "lt" => trigger(&mut cal.left_trigger),
        "rt" => trigger(&mut cal.right_trigger),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-6;

    fn grid() -> impl Iterator<Item = (f32, f32)> {
        let steps = [
            -1.0,
            -0.999,
            -0.75,
            -0.5,
            -0.1,
            -0.0001,
            0.0,
            0.0001,
            0.3,
            std::f32::consts::FRAC_1_SQRT_2,
            1.0,
        ];
        steps
            .into_iter()
            .flat_map(move |x| steps.into_iter().map(move |y| (x, y)))
    }

    /// INVARIANT (#297): the defaults change nothing, bit for bit, for every
    /// gate (the gate only moves where a dead zone or outer range sits).
    #[test]
    fn defaults_are_the_exact_identity() {
        let cal = PadCal::default();
        assert!(cal.is_identity());
        for (x, y) in grid() {
            let axes = [x, y, -y, x, (x + 1.0) / 2.0, (y + 1.0) / 2.0];
            let out = cal.apply(axes);
            for (a, b) in axes.iter().zip(out) {
                // Bit for bit; a stick at rest reads +0 whatever its sign.
                let same = a.to_bits() == b.to_bits() || (*a == 0.0 && b == 0.0);
                assert!(same, "{axes:?} -> {out:?}");
            }
            for gate in Gate::ALL {
                let stick = StickCal {
                    gate,
                    ..StickCal::default()
                };
                assert_eq!(stick.apply(x, y), (x, y), "{gate:?} ({x}, {y})");
            }
        }
        // Full diagonals stay full on both axes.
        assert_eq!(cal.left.apply(1.0, 1.0), (1.0, 1.0));
        assert_eq!(cal.right.apply(-1.0, 1.0), (-1.0, 1.0));
        assert_eq!(
            cal.left.apply(f32::NAN, 0.5),
            (0.0, 0.5),
            "a NaN axis reads 0"
        );
    }

    #[test]
    fn centre_and_range_map_each_side_linearly_and_clamp() {
        let a = AxisCal {
            center: 0.1,
            min: -0.8,
            max: 0.9,
        };
        assert_eq!(a.apply(0.1), 0.0);
        assert!((a.apply(0.9) - 1.0).abs() < EPS);
        assert!((a.apply(-0.8) + 1.0).abs() < EPS);
        assert!((a.apply(0.5) - 0.5).abs() < EPS);
        assert!((a.apply(-0.35) + 0.5).abs() < EPS);
        assert_eq!(a.apply(1.0), 1.0, "past the range clamps");
        assert_eq!(a.apply(-1.0), -1.0);
        // Any unit: 12-bit counts.
        let counts = AxisCal {
            center: 2000.0,
            min: 600.0,
            max: 3500.0,
        };
        assert_eq!(counts.apply(2000.0), 0.0);
        assert_eq!(counts.apply(3500.0), 1.0);
        assert_eq!(counts.apply(1300.0), -0.5);
    }

    #[test]
    fn dead_zone_outer_range_and_anti_dead_zone() {
        let s = StickCal {
            deadzone: 0.2,
            outer: 0.9,
            ..StickCal::default()
        };
        assert_eq!(s.shape(0.15, 0.0), (0.0, 0.0));
        assert_eq!(s.shape(0.12, 0.12), (0.0, 0.0), "radial: 0.17 < 0.2");
        let (x, y) = s.shape(0.6, 0.0);
        assert!((x - 0.4 / 0.7).abs() < EPS && y == 0.0);
        assert_eq!(s.shape(0.95, 0.0), (1.0, 0.0));
        // Anti-dead zone: just past the dead zone the output starts there.
        let anti = StickCal {
            deadzone: 0.2,
            anti_deadzone: 0.25,
            ..StickCal::default()
        };
        let (x, _) = anti.shape(0.2001, 0.0);
        assert!((x - 0.25).abs() < 1e-3, "{x}");
        assert_eq!(anti.shape(1.0, 0.0), (1.0, 0.0));
        assert_eq!(anti.shape(0.1, 0.0), (0.0, 0.0));
        // Direction is kept.
        let (x, y) = s.shape(0.3, 0.4);
        assert!((y / x - 0.4 / 0.3).abs() < EPS);
    }

    #[test]
    fn gate_shapes_put_full_deflection_at_the_gate() {
        let outer = |gate| StickCal {
            gate,
            outer: 0.9,
            ..StickCal::default()
        };
        // Radius 1 at the gate in every direction.
        let d = std::f32::consts::FRAC_1_SQRT_2;
        assert!((Gate::Circle.radius(d, d) - 1.0).abs() < EPS);
        assert_eq!(Gate::Square.radius(1.0, 1.0), 1.0);
        assert_eq!(Gate::Square.radius(0.5, -1.0), 1.0);
        assert!((Gate::Octagon.radius(1.0, 0.0) - 1.0).abs() < EPS);
        assert!((Gate::Octagon.radius(0.0, -1.0) - 1.0).abs() < EPS);
        assert!((Gate::Octagon.radius(d, d) - 1.0).abs() < EPS);
        // Mid-edge of the octagon is inside the circle: 22.5 deg at the
        // apothem reads 1.
        let (s, c) = (22.5f32.to_radians().sin(), 22.5f32.to_radians().cos());
        let apothem = 0.923_879_5;
        assert!((Gate::Octagon.radius(c * apothem, s * apothem) - 1.0).abs() < 1e-5);
        assert!(Gate::Circle.radius(c * apothem, s * apothem) < 0.93);
        // With an outer range, a square gate reads a corner full on both
        // axes; a circle gate reads the round gate's diagonal full.
        assert_eq!(outer(Gate::Square).shape(0.9, 0.9), (1.0, 1.0));
        let (x, y) = outer(Gate::Circle).shape(0.9 * d, 0.9 * d);
        assert!((x - d).abs() < 1e-5 && (y - d).abs() < 1e-5);
        let (x, y) = outer(Gate::Octagon).shape(0.9 * d, 0.9 * d);
        assert!((x - d).abs() < 1e-5 && (y - d).abs() < 1e-5);
        // The dead zone follows the gate: square is axial at the edges.
        let dz = |gate| StickCal {
            gate,
            deadzone: 0.2,
            ..StickCal::default()
        };
        assert_eq!(dz(Gate::Square).shape(0.15, 0.15), (0.0, 0.0));
        assert_ne!(dz(Gate::Circle).shape(0.15, 0.15), (0.0, 0.0));
    }

    /// The output never falls as the deflection grows along a ray, for every
    /// gate and setting, and each axis stays in -1..=1.
    #[test]
    fn shaping_is_monotonic_in_radius_and_clamped() {
        let settings = [
            (0.0, 0.0, 1.0),
            (0.2, 0.0, 0.9),
            (0.1, 0.3, 1.0),
            (0.5, 0.5, 0.55),
        ];
        for gate in Gate::ALL {
            for (deadzone, anti_deadzone, outer) in settings {
                let s = StickCal {
                    gate,
                    deadzone,
                    anti_deadzone,
                    outer,
                    ..StickCal::default()
                };
                for step in 0..32 {
                    let angle = step as f32 * std::f32::consts::TAU / 32.0;
                    let (dx, dy) = (angle.cos(), angle.sin());
                    let mut last = 0.0f32;
                    for i in 0..=200 {
                        let r = i as f32 / 100.0; // past the corners too
                        let (x, y) = s.shape((dx * r).clamp(-1.0, 1.0), (dy * r).clamp(-1.0, 1.0));
                        assert!((-1.0..=1.0).contains(&x) && (-1.0..=1.0).contains(&y));
                        let m = x.hypot(y);
                        assert!(
                            m + 1e-6 >= last,
                            "{gate:?} {deadzone} {anti_deadzone} {outer} at {angle} r {r}: {m} < {last}"
                        );
                        last = m;
                    }
                }
            }
        }
    }

    #[test]
    fn triggers_dead_zone_and_range() {
        let d = TriggerCal::default();
        for v in [0.0f32, 0.001, 0.3, 0.999, 1.0] {
            assert_eq!(d.apply(v).to_bits(), v.to_bits());
        }
        let t = TriggerCal {
            deadzone: 0.1,
            max: 0.9,
        };
        assert_eq!(t.apply(0.05), 0.0);
        assert!((t.apply(0.5) - 0.5).abs() < EPS);
        assert_eq!(t.apply(0.95), 1.0);
        assert_eq!(t.apply(f32::NAN), 0.0);
    }

    #[test]
    fn sanitizing_clamps_every_value() {
        let wild = PadCal {
            left: StickCal {
                x: AxisCal {
                    center: 0.9,
                    min: 0.95,
                    max: f32::NAN,
                },
                deadzone: 2.0,
                anti_deadzone: -1.0,
                outer: 0.1,
                ..StickCal::default()
            },
            left_trigger: TriggerCal {
                deadzone: 0.6,
                max: 0.2,
            },
            ..PadCal::default()
        };
        let s = wild.sanitized();
        assert_eq!(
            s.left.x,
            AxisCal {
                center: MAX_CENTER,
                min: MAX_CENTER - MIN_SPAN,
                max: 1.0
            }
        );
        assert_eq!(
            (s.left.deadzone, s.left.anti_deadzone, s.left.outer),
            (MAX_DEADZONE, 0.0, MAX_DEADZONE + MIN_SPAN)
        );
        assert_eq!(s.left_trigger.max, MAX_DEADZONE + MIN_SPAN);
        assert_eq!(s.sanitized(), s);
        assert_eq!(PadCal::default().sanitized(), PadCal::default());
    }

    #[test]
    fn device_keys_normalize_serials() {
        let k = DeviceKey::new(0x054c, 0x0ce6, Some("A0:AB:51-12 34:56"));
        assert_eq!(k.id(), "054c:0ce6:a0ab51123456");
        assert_eq!(DeviceKey::parse("054C:0CE6:a0-ab-51-12-34-56"), Some(k));
        assert_eq!(
            DeviceKey::parse("057e:2009").unwrap().id(),
            "057e:2009",
            "no serial"
        );
        assert_eq!(DeviceKey::new(1, 2, Some(" :: ")).serial, None);
        for bad in ["", "all", "54c:0ce6", "054c", "054c:zzzz", "054c:0ce6:--"] {
            assert_eq!(DeviceKey::parse(bad), None, "{bad}");
        }
        assert!(key_ok("all") && key_ok("057e:2009") && !key_ok("dualsense"));
    }

    #[test]
    fn lookup_prefers_serial_then_ids_then_the_only_entry_then_all() {
        let cal = |dz| PadCal {
            left: StickCal {
                deadzone: dz,
                ..StickCal::default()
            },
            ..PadCal::default()
        };
        let mut entries = BTreeMap::new();
        entries.insert("all".to_owned(), cal(0.05));
        entries.insert("054c:0ce6:aaaa".to_owned(), cal(0.1));
        entries.insert("054c:0ce6".to_owned(), cal(0.2));
        entries.insert("057e:2009:bbbb".to_owned(), cal(0.3));
        let c = Calibrations::new(&entries);
        let dz = |(cal, m): (&PadCal, Match)| (cal.left.deadzone, m);
        assert_eq!(
            dz(c.lookup(0x054c, 0x0ce6, Some("AA-AA"))),
            (0.1, Match::Serial)
        );
        assert_eq!(
            dz(c.lookup(0x054c, 0x0ce6, Some("cccc"))),
            (0.2, Match::Ids)
        );
        assert_eq!(dz(c.lookup(0x054c, 0x0ce6, None)), (0.2, Match::Ids));
        assert_eq!(
            dz(c.lookup(0x057e, 0x2009, None)),
            (0.3, Match::OnlyEntry),
            "SDL3 reports no serial"
        );
        assert_eq!(
            dz(c.lookup(0x057e, 0x2009, Some("cccc"))),
            (0.05, Match::All)
        );
        assert_eq!(dz(c.lookup(0x045e, 0x0b12, None)), (0.05, Match::All));
    }

    #[test]
    fn env_encoding_round_trips_and_is_lenient() {
        let mut entries = BTreeMap::new();
        entries.insert(
            "all".to_owned(),
            PadCal {
                left: StickCal {
                    deadzone: 0.1,
                    gate: Gate::Octagon,
                    ..StickCal::default()
                },
                ..PadCal::default()
            },
        );
        entries.insert(
            "054c:0ce6:a0ab51123456".to_owned(),
            PadCal {
                right: StickCal {
                    y: AxisCal {
                        center: 0.02,
                        min: -0.97,
                        max: 0.95,
                    },
                    anti_deadzone: 0.2,
                    ..StickCal::default()
                },
                right_trigger: TriggerCal {
                    deadzone: 0.05,
                    max: 0.98,
                },
                ..PadCal::default()
            },
        );
        entries.insert("057e:2009".to_owned(), PadCal::default());
        let text = encode(&entries);
        assert_eq!(
            text,
            "054c:0ce6:a0ab51123456=ry:0.02/-0.97/0.95,rs:0/0.2/1/circle,rt:0.05/0.98|\
             057e:2009=|all=ls:0.1/0/1/octagon"
        );
        let (back, notes) = decode(&text);
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(back, entries);
        assert_eq!(decode(""), (BTreeMap::new(), Vec::new()));

        let (some, notes) = decode(
            "all=ls:0.1/0/1/round,lt:0.1/0.9,zz:1|nope=lx:0/-1/1|057E:2009:AB-CD=lx:0.1/-1|054c:0ce6=rx:a/b/c",
        );
        assert_eq!(notes.len(), 5, "{notes:?}");
        assert_eq!(some["all"].left_trigger.deadzone, 0.1);
        assert_eq!(some["all"].left.deadzone, 0.0, "a bad gate drops the field");
        assert!(some["057e:2009:abcd"].is_identity());
        assert!(some["054c:0ce6"].is_identity());
        assert!(!some.contains_key("nope"));
    }
}

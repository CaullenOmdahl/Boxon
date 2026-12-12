//! Pads as a Windows host reports them (`#284`), before Boxon reads them:
//! HID interfaces and XInput slots, and the rules that turn those records
//! into "which family plays this slot" and "is this pad read twice".
//!
//! The Win32 calls that produce the records live in `boxon-hle` `hidpad`
//! (`SetupDiGetClassDevsW`, `HidD_GetAttributes`, `XInputGetCapabilitiesEx`);
//! the HLE's scan and input poll and the launcher's Windows detector
//! (`boxon-gui` `controllers`) all decide with the functions here, so they
//! agree, and the decisions are unit-tested on every host.
//!
//! * [`xinput_ids`]: the ids XInput has (`IG_` interfaces and the slots'
//!   own), by which a HID twin of an XInput pad is skipped.
//! * [`xinput_slot_family`]: the family of the pad in an XInput slot, from
//!   its own ids (`XInputGetCapabilitiesEx`) or, when those are unknown, from
//!   the XInput (`IG_`) HID interfaces when they all agree.
//! * [`SteamIgnore`]: the pads Steam Input presents as its own virtual pad
//!   (`SDL_GAMECONTROLLER_IGNORE_DEVICES`), which Boxon must not also read
//!   over HID.
//! * [`bus_from_path`]: USB or Bluetooth from a HID device path.
//!
//! Threading: values only.

use super::Family;
use super::sdl::Bus;

/// A HID interface's identity, read without keeping the device open.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HidRecord {
    pub vendor: u16,
    pub product: u16,
    pub version: u16,
    /// The top collection's usage page and usage.
    pub usage_page: u16,
    pub usage: u16,
    pub name: String,
    pub bus: Bus,
    /// An XInput interface (`IG_` in its path): the pad plays an XInput slot.
    pub xinput: bool,
    /// The device's serial number string (`HidD_GetSerialNumberString`),
    /// empty when it reports none; part of its calibration key (`#297`).
    pub serial: String,
}

/// HID's generic desktop page and the top collections the HLE reads as pads.
pub const USAGE_PAGE_GENERIC: u16 = 0x01;
pub const USAGE_JOYSTICK: u16 = 0x04;
pub const USAGE_GAMEPAD: u16 = 0x05;
pub const USAGE_MULTI_AXIS: u16 = 0x08;

impl HidRecord {
    /// Whether the top collection is one the HLE reads as a pad (joystick,
    /// gamepad, or multi-axis controller, as `hidpad`'s scan takes them).
    pub fn is_pad_collection(&self) -> bool {
        self.usage_page == USAGE_PAGE_GENERIC
            && [USAGE_JOYSTICK, USAGE_GAMEPAD, USAGE_MULTI_AXIS].contains(&self.usage)
    }

    pub fn ids(&self) -> (u16, u16) {
        (self.vendor, self.product)
    }
}

/// A connected XInput slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XInputRecord {
    pub slot: u8,
    /// Vendor and product from `XInputGetCapabilitiesEx`; `None` where only
    /// `XInputGetCapabilities` is available.
    pub ids: Option<(u16, u16)>,
    /// `XINPUT_CAPS_WIRELESS`.
    pub wireless: bool,
}

/// The vendor and product ids XInput has, which `boxon-hle`
/// `pad_map::hid_skip` drops HID twins by: those of the XInput (`IG_`) HID
/// interfaces, then the slots' own ([`XInputRecord::ids`]).
///
/// INVARIANT (#284): the HLE's HID scan and the launcher's Windows detector
/// both build the list here, so a pad XInput plays without an `IG_`
/// interface (the slot's own ids only) is neither read over HID as a second
/// slot nor hidden by the launcher while the run reads it twice.
pub fn xinput_ids(ig_ids: &[(u16, u16)], slots: &[XInputRecord]) -> Vec<(u16, u16)> {
    let mut ids = ig_ids.to_vec();
    ids.extend(slots.iter().filter_map(|s| s.ids));
    ids
}

/// Steam Input's virtual XInput pad (`28de:11ff`): it stands for a physical
/// pad Steam reads itself.
pub const STEAM_VIRTUAL_PAD: (u16, u16) = (0x28de, 0x11ff);

/// The family of the pad in an XInput slot: from the slot's own ids when
/// XInput reports them (native Windows: `XInputGetCapabilitiesEx`), else the
/// one family every XInput (`IG_`) HID interface has, else
/// [`Family::XInput`]. XInput alone does not say which pad plays a slot.
///
/// INVARIANT (#284): a USB Xbox pad on native Windows has no HID interface,
/// so without the slot's own ids its family (and the `xbox_series` /
/// `xbox_one` / `xbox_elite` remap profiles) would never apply.
pub fn xinput_slot_family(ids: Option<(u16, u16)>, ig_ids: &[(u16, u16)]) -> Family {
    if let Some((vendor, product)) = ids {
        return Family::from_ids(vendor, product).unwrap_or(Family::XInput);
    }
    let mut families = ig_ids
        .iter()
        .map(|&(v, p)| Family::from_ids(v, p).unwrap_or(Family::XInput));
    match families.next() {
        Some(first) if families.all(|f| f == first) => first,
        _ => Family::XInput,
    }
}

/// The physical pads Steam Input presents as its virtual pad, from
/// `SDL_GAMECONTROLLER_IGNORE_DEVICES` (Steam sets it for what it launches:
/// SDL's comma-separated `0xVVVV/0xPPPP` list). A pad on it reaches the
/// title through Steam's XInput pad already.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SteamIgnore {
    ids: Vec<(u16, u16)>,
}

/// The variable Steam sets and SDL reads.
pub const STEAM_IGNORE_VAR: &str = "SDL_GAMECONTROLLER_IGNORE_DEVICES";

impl SteamIgnore {
    /// Parses SDL's list; entries that do not read are skipped.
    pub fn parse(list: &str) -> Self {
        let hex = |s: &str| {
            let s = s.trim();
            let s = s
                .strip_prefix("0x")
                .or_else(|| s.strip_prefix("0X"))
                .unwrap_or(s);
            u16::from_str_radix(s, 16).ok()
        };
        Self {
            ids: list
                .split(',')
                .filter_map(|entry| {
                    let (v, p) = entry.split_once('/')?;
                    Some((hex(v)?, hex(p)?))
                })
                .collect(),
        }
    }

    /// From the process environment (`var` is the variable reader).
    pub fn from_var(var: impl Fn(&str) -> Option<String>) -> Self {
        var(STEAM_IGNORE_VAR).map_or_else(Self::default, |v| Self::parse(&v))
    }

    /// Whether Steam Input presents the pad with these ids.
    ///
    /// INVARIANT (#284): a pad Steam presents as its virtual XInput pad is
    /// never also read over HID, or one hand drives two slots.
    pub fn presents(&self, vendor: u16, product: u16) -> bool {
        self.ids.contains(&(vendor, product))
    }
}

/// The bus of a Windows HID device path: Bluetooth for the classic HID
/// (`00001124-...`) and LE HID-over-GATT (`00001812-...`) service classes,
/// USB otherwise.
pub fn bus_from_path(path: &str) -> Bus {
    let path = path.to_ascii_lowercase();
    if path.contains("00001124-0000-1000-8000-00805f9b34fb")
        || path.contains("00001812-0000-1000-8000-00805f9b34fb")
    {
        Bus::Bluetooth
    } else {
        Bus::Usb
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xinput_slots_take_their_own_ids_first() {
        // Native Windows, USB Xbox Series pad: no IG_ interface at all.
        assert_eq!(
            xinput_slot_family(Some((0x045e, 0x0b12)), &[]),
            Family::XboxSeries
        );
        // The slot's ids win over disagreeing IG_ interfaces.
        assert_eq!(
            xinput_slot_family(Some((0x045e, 0x02ea)), &[(0x045e, 0x0b12)]),
            Family::XboxOne
        );
        // Unknown ids (a third-party pad) and Steam's virtual pad: XInput.
        assert_eq!(
            xinput_slot_family(Some((0x1234, 0x5678)), &[]),
            Family::XInput
        );
        assert_eq!(
            xinput_slot_family(Some(STEAM_VIRTUAL_PAD), &[]),
            Family::XInput
        );
        // Without the slot's ids: the IG_ interfaces when they agree (#222's rule).
        assert_eq!(
            xinput_slot_family(None, &[(0x045e, 0x0b13), (0x045e, 0x0b12)]),
            Family::XboxSeries
        );
        assert_eq!(
            xinput_slot_family(None, &[(0x045e, 0x0b12), (0x045e, 0x02ea)]),
            Family::XInput
        );
        assert_eq!(xinput_slot_family(None, &[]), Family::XInput);
    }

    /// A pad XInput plays with no `IG_` interface (the slot's own ids only)
    /// is still an XInput twin; slots without ids add nothing.
    #[test]
    fn xinput_ids_take_ig_interfaces_and_the_slots_own_ids() {
        let slot = |slot, ids| XInputRecord {
            slot,
            ids,
            wireless: false,
        };
        assert_eq!(
            xinput_ids(
                &[(0x045e, 0x0b12)],
                &[slot(0, Some((0x2dc8, 0x3106))), slot(1, None)]
            ),
            [(0x045e, 0x0b12), (0x2dc8, 0x3106)]
        );
        assert_eq!(xinput_ids(&[], &[]), []);
    }

    #[test]
    fn steam_ignore_reads_sdls_list() {
        let ignore = SteamIgnore::parse("0x054c/0x0ce6, 0X057E/0x2009,junk,0x28de/");
        assert!(ignore.presents(0x054c, 0x0ce6));
        assert!(ignore.presents(0x057e, 0x2009));
        assert!(!ignore.presents(0x054c, 0x09cc));
        assert_eq!(ignore.ids.len(), 2);
        assert_eq!(SteamIgnore::parse(""), SteamIgnore::default());
        let from = SteamIgnore::from_var(|k| (k == STEAM_IGNORE_VAR).then(|| "054c/05c4".into()));
        assert!(from.presents(0x054c, 0x05c4));
        assert!(!SteamIgnore::from_var(|_| None).presents(0x054c, 0x05c4));
    }

    #[test]
    fn bluetooth_paths_are_told_from_usb() {
        assert_eq!(
            bus_from_path(
                r"\\?\HID#{00001124-0000-1000-8000-00805F9B34FB}_VID&0002054C_PID&0CE6#9&1"
            ),
            Bus::Bluetooth
        );
        assert_eq!(
            bus_from_path(r"\\?\HID#{00001812-0000-1000-8000-00805f9b34fb}&Dev&VID_045e&PID_0b13"),
            Bus::Bluetooth
        );
        assert_eq!(
            bus_from_path(r"\\?\HID#VID_054C&PID_0CE6&MI_03#8&2"),
            Bus::Usb
        );
    }

    #[test]
    fn pad_collections_are_the_hles() {
        let record = |usage_page, usage| HidRecord {
            usage_page,
            usage,
            ..HidRecord::default()
        };
        assert!(record(1, 5).is_pad_collection());
        assert!(record(1, 4).is_pad_collection());
        assert!(record(1, 8).is_pad_collection());
        assert!(!record(1, 6).is_pad_collection(), "keyboard");
        assert!(!record(0xff00, 5).is_pad_collection(), "vendor page");
    }
}

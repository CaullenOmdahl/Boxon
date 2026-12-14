//! Launcher side of controller mapping (`#284`): the Settings page's
//! Controllers panel.
//!
//! Same pattern as the keyboard panel (`keys`, `#274`): the page keeps the
//! persisted [`ControllerSettings`] in the global config, and every edit is a
//! pure function of those settings, a profile key and one operation, done on
//! top of `boxon_core::controller` (the one implementation of profiles,
//! targets and defaults that the HLE also runs), answered with the settings
//! to save and a fresh view to draw. Remap targets are the same
//! [`Action`]s the keyboard binds.
//!
//! The panel also lists the pads plugged into this machine, each with its
//! family and what Boxon drives on it ([`Family::support`] for the platform
//! a run would drive pads through, [`launch_platform`]: the input backend
//! `BOXON_INPUT_BACKEND` asks for (`#296`), whether the runtime runs under
//! Wine and whether the SDL3 input library is installed; driven, or disabled
//! with the reason):
//!
//! * on Linux from sysfs ([`detect_in`], with the root injectable for tests;
//!   nothing here opens a device);
//! * on Windows from the HID interfaces and XInput slots the HLE itself
//!   enumerates (`hidpad::hid_records` / `xinput_records`, behind
//!   [`HostPads`]), turned into views by [`detect_windows`] with the HLE's own
//!   rules (`host::xinput_slot_family`, `pad_map::hid_skip`), so the panel
//!   shows what a run will read. HID interfaces are opened for attributes
//!   only (no access rights); nothing is read or written.
//!
//! It also checks a user mapping file the way the HLE will load it, and
//! shows the prompt style the last run published ([`prompt_style_path`]).
//!
//! Calibration (`#297`): every detected pad carries the key its calibration
//! is persisted under ([`DeviceView::cal_key`], the same ids and serial the
//! HLE looks it up with); edits go through `ControllerSettings`'
//! calibration operations ([`EditOp::SetCalibration`] and friends), and the
//! page's live preview runs the core model itself ([`cal_preview`]), so what
//! the page shows is what a run applies. Live axes come from the web view's
//! Gamepad API on the page (the same reading "find a button" uses); the
//! launcher's own detection reads no axes.
//!
//! Threading: pure functions, short file reads and device queries; the
//! commands hold no state.

use std::path::{Path, PathBuf};

use boxon_core::controller::backend::{self, BackendRequest, InputBackend};
use boxon_core::controller::calibrate::{
    DeviceKey, Gate, MAX_ANTI_DEADZONE, MAX_CENTER, MIN_SPAN, PadCal,
};
#[cfg(test)]
use boxon_core::controller::calibrate;
use boxon_core::controller::family::{Feature, InputPath, Platform, Support, built_in};
use boxon_core::controller::host::{
    self as pads, HidRecord, STEAM_VIRTUAL_PAD, SteamIgnore, XInputRecord,
};
use boxon_core::controller::remap::{
    ALL_PADS, EditError, MAX_DEADZONE, PlayerLeds, Remap, UNBOUND,
};
use boxon_core::controller::sdl::{Bus, Database, Guid, Ids};
use boxon_core::controller::{Axis, Control, ControllerSettings, Family, PromptStyle};
use boxon_core::key_bindings::Action;
use boxon_hle::modules::pad_map::{HidSkip, hid_skip};
use serde::{Deserialize, Serialize};

/// The file a run publishes its resolved prompt style to
/// (`BOXON_PROMPT_STYLE_FILE`), under the launcher's config directory.
pub fn prompt_style_path(config_dir: &Path) -> PathBuf {
    config_dir.join("prompt-style.txt")
}

/// The platform of mapping lines the HLE keeps: it runs as a Windows process.
const RUNTIME_PLATFORM: &str = "Windows";

/// One feature of a family as the page shows it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FeatureView {
    pub id: &'static str,
    pub label: &'static str,
    /// `driven`, `disabled` or `absent`.
    pub state: &'static str,
    /// For `driven`, a qualifier; for `disabled`, why.
    pub detail: &'static str,
}

/// One device family.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FamilyView {
    pub id: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    /// `xinput`, `steam_input`, `hid` or `mapped`.
    pub input_path: &'static str,
    /// Its face buttons' layout: `xbox`, `playstation` or `nintendo`.
    pub face_layout: &'static str,
    pub features: Vec<FeatureView>,
}

fn family_view(family: Family, platform: Platform) -> FamilyView {
    use boxon_core::controller::FaceLayout;
    FamilyView {
        id: family.id(),
        label: family.label(),
        group: family.group(),
        input_path: match family.input_path() {
            InputPath::XInput => "xinput",
            InputPath::SteamInput => "steam_input",
            InputPath::Hid(_) => "hid",
            InputPath::Mapped => "mapped",
        },
        face_layout: match family.face_layout() {
            FaceLayout::Xbox => "xbox",
            FaceLayout::PlayStation => "playstation",
            FaceLayout::Nintendo => "nintendo",
        },
        features: Feature::ALL
            .into_iter()
            .map(|f| {
                let (state, detail) = match family.support(f, platform) {
                    Support::Driven { note } => ("driven", note),
                    Support::Disabled { reason } => ("disabled", reason),
                    Support::Absent => ("absent", ""),
                };
                FeatureView {
                    id: f.id(),
                    label: f.label(),
                    state,
                    detail,
                }
            })
            .collect(),
    }
}

/// One remap target.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TargetView {
    pub id: &'static str,
    pub label: &'static str,
    pub group: &'static str,
}

/// One control row of the remapper.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ControlView {
    pub id: &'static str,
    pub label: &'static str,
    /// Paddles, touchpad and misc: unbound unless the user binds them.
    pub extra: bool,
    /// An action id or `none`.
    pub target: &'static str,
    /// What this profile inherits (`all`, or the defaults for `all`).
    pub inherited: &'static str,
}

/// One axis row of the remapper.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AxisView {
    pub id: &'static str,
    pub label: &'static str,
    pub source: &'static str,
    pub inverted: bool,
    pub inherited_source: &'static str,
    pub inherited_inverted: bool,
}

/// One profile in the selector.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProfileView {
    pub key: &'static str,
    pub label: &'static str,
    pub customized: bool,
}

/// Everything the Controllers panel draws for one profile.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ControllersView {
    pub profile: &'static str,
    pub profiles: Vec<ProfileView>,
    pub controls: Vec<ControlView>,
    pub axes: Vec<AxisView>,
    pub targets: Vec<TargetView>,
    pub axis_ids: Vec<&'static str>,
    pub families: Vec<FamilyView>,
    pub prompt_styles: Vec<&'static str>,
    pub player_leds: Vec<&'static str>,
    /// The `BOXON_INPUT_BACKEND` choices (`#296`).
    pub input_backends: Vec<&'static str>,
    /// The backend a run would pick with the saved choice (the run's log
    /// says what it did pick: SDL3 also has to start).
    pub input_backend: &'static str,
    pub max_deadzone: f32,
    /// Calibration limits and choices (`#297`).
    pub calibration: CalLimits,
    /// Anything in the saved settings that had to be dropped.
    pub notes: Vec<String>,
}

/// What the calibration step may set (`#297`), from the core model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalLimits {
    pub gates: Vec<&'static str>,
    pub max_deadzone: f32,
    pub max_anti_deadzone: f32,
    pub max_center: f32,
    pub min_span: f32,
}

/// The backend a run of the launcher's runtime would pick for `request`: the
/// runtime runs under Wine unless the launcher itself is on Windows, and
/// `unixlib` needs the library where a launch would point the run.
///
/// INVARIANT (#296): the library is looked up exactly as the launch looks it
/// up (`runner::configured_input_so`: the runtime the saved Runtime / Wine
/// paths and launch mode find, then `runner::launch_input_so`), and only when
/// the answer can change the pick.
pub fn launch_backend(request: BackendRequest) -> InputBackend {
    let on_wine = !cfg!(windows);
    let needs_library =
        on_wine && matches!(request, BackendRequest::Auto | BackendRequest::Unixlib);
    let library_found = needs_library && {
        let cfg = crate::config::load_global_config(
            &crate::backend::default_config_dir().join("boxon-gui.toml"),
        )
        .unwrap_or_default();
        crate::runner::configured_input_so(
            &cfg.runtime_path,
            &cfg.wine_path,
            cfg.launch_mode.eq_ignore_ascii_case("diagnostic"),
        )
        .is_some()
    };
    backend::expected(request, on_wine, library_found)
}

/// What [`Family::support`] describes the pads with for `request`.
pub fn launch_platform(request: BackendRequest) -> Platform {
    launch_backend(request).platform()
}

fn profile_key(key: &str) -> &'static str {
    Family::from_id(key).map_or(ALL_PADS, Family::id)
}

/// The panel's view of `settings` with profile `key` selected (unknown keys
/// select `all`).
pub fn view(settings: &ControllerSettings, key: &str) -> ControllersView {
    let backend = launch_backend(settings.input_backend);
    let platform = backend.platform();
    let key = profile_key(key);
    let remap = settings.remap_for_key(key);
    let inherited = if key == ALL_PADS {
        ControllerSettings::default().remap_for_key(ALL_PADS)
    } else {
        settings.remap_for_key(ALL_PADS)
    };
    let target_id = |a: Option<Action>| a.map_or(UNBOUND, Action::id);
    let mut profiles = vec![ProfileView {
        key: ALL_PADS,
        label: "All controllers",
        customized: settings.profiles.contains_key(ALL_PADS),
    }];
    profiles.extend(Family::ALL.into_iter().map(|f| ProfileView {
        key: f.id(),
        label: f.label(),
        customized: settings.profiles.contains_key(f.id()),
    }));
    ControllersView {
        profile: key,
        profiles,
        controls: Control::ALL
            .into_iter()
            .map(|c| ControlView {
                id: c.id(),
                label: c.label(),
                extra: c.is_extra(),
                target: target_id(remap.target(c)),
                inherited: target_id(inherited.target(c)),
            })
            .collect(),
        axes: Axis::ALL
            .into_iter()
            .map(|a| axis_view(a, &remap, &inherited))
            .collect(),
        targets: Action::ALL
            .into_iter()
            .map(|a| TargetView {
                id: a.id(),
                label: a.label(),
                group: a.group(),
            })
            .collect(),
        axis_ids: Axis::ALL.into_iter().map(Axis::id).collect(),
        families: Family::ALL
            .into_iter()
            .map(|f| family_view(f, platform))
            .collect(),
        prompt_styles: PromptStyle::ALL
            .into_iter()
            .map(PromptStyle::as_str)
            .collect(),
        player_leds: [PlayerLeds::Slot, PlayerLeds::Off]
            .into_iter()
            .map(PlayerLeds::as_str)
            .collect(),
        input_backends: BackendRequest::ALL
            .into_iter()
            .map(BackendRequest::as_str)
            .collect(),
        input_backend: backend.as_str(),
        max_deadzone: MAX_DEADZONE,
        calibration: CalLimits {
            gates: Gate::ALL.into_iter().map(Gate::as_str).collect(),
            max_deadzone: MAX_DEADZONE,
            max_anti_deadzone: MAX_ANTI_DEADZONE,
            max_center: MAX_CENTER,
            min_span: MIN_SPAN,
        },
        notes: settings.notes().iter().map(ToString::to_string).collect(),
    }
}

fn axis_view(a: Axis, remap: &Remap, inherited: &Remap) -> AxisView {
    let (s, i) = (remap.source(a), inherited.source(a));
    AxisView {
        id: a.id(),
        label: a.label(),
        source: s.axis.id(),
        inverted: s.inverted,
        inherited_source: i.axis.id(),
        inherited_inverted: i.inverted,
    }
}

/// One edit from the page.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EditOp {
    /// `control` (an SDL control id) to `target` (an action id or `none`).
    Bind { control: String, target: String },
    /// Axis `axis` reads `source`, optionally inverted.
    SetAxis {
        axis: String,
        source: String,
        #[serde(default)]
        inverted: bool,
    },
    /// The profile back to what it inherits.
    ResetProfile,
    /// Calibration of `device` (`all` or a [`DeviceView::cal_key`]); the
    /// profile is not involved.
    SetCalibration { device: String, cal: PadCal },
    /// Reset to factory: `device`'s user layer is the identity (on top of
    /// what the device path calibrates itself); `all` back to the identity.
    ResetCalibration { device: String },
    /// `device` inherits `all` again.
    ForgetCalibration { device: String },
}

/// What an edit did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    UnknownProfile,
    UnknownControl,
    UnknownTarget,
    UnknownAxis,
    UnknownDevice,
}

impl From<EditError> for Status {
    fn from(e: EditError) -> Self {
        match e {
            EditError::UnknownProfile => Status::UnknownProfile,
            EditError::UnknownControl => Status::UnknownControl,
            EditError::UnknownTarget => Status::UnknownTarget,
            EditError::UnknownAxis => Status::UnknownAxis,
            EditError::UnknownDevice => Status::UnknownDevice,
        }
    }
}

/// The answer to [`controllers_edit`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EditResult {
    pub status: Status,
    /// Settings to save (unchanged unless `status` is `ok`).
    pub settings: ControllerSettings,
    pub view: ControllersView,
}

/// Applies `op` to profile `profile` of `settings`.
pub fn edit(settings: &ControllerSettings, profile: &str, op: &EditOp) -> EditResult {
    let mut next = settings.normalized();
    let done = match op {
        EditOp::Bind { control, target } => next.bind(profile, control, target),
        EditOp::SetAxis {
            axis,
            source,
            inverted,
        } => next.set_axis(profile, axis, source, *inverted),
        EditOp::ResetProfile => next.reset_profile(profile),
        EditOp::SetCalibration { device, cal } => next.set_calibration(device, *cal),
        EditOp::ResetCalibration { device } => next.reset_calibration(device),
        EditOp::ForgetCalibration { device } => next.forget_calibration(device),
    };
    let (status, settings) = match done {
        Ok(()) => (Status::Ok, next),
        // A refused edit leaves the saved settings as they were.
        Err(e) => (e.into(), settings.clone()),
    };
    EditResult {
        status,
        view: view(&settings, profile),
        settings,
    }
}

/// One pad plugged into this machine.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DeviceView {
    pub name: String,
    /// Hex ids; empty when the host does not report them.
    pub vendor: String,
    pub product: String,
    /// `usb`, `bluetooth`, `wireless` (an XInput wireless pad) or `other`.
    pub bus: &'static str,
    pub family: FamilyView,
    /// The SDL GUID the mapping database is searched with (empty without ids).
    pub guid: String,
    /// `not_needed` (XInput / Steam Input), `built_in`, `user` or `missing`.
    pub mapping: &'static str,
    /// The XInput slot (0-3) the pad plays, for an XInput pad on Windows.
    pub slot: Option<u8>,
    /// Why Boxon reads it differently than its family suggests (empty when
    /// nothing to say): Steam Input owns it, or it is Steam's virtual pad.
    pub note: String,
    /// The key its calibration is persisted under (`#297`): `vvvv:pppp`, or
    /// `vvvv:pppp:serial` when the host reports a serial; empty without ids.
    pub cal_key: String,
}

/// A device's calibration key from its ids and (raw) serial.
fn cal_key(ids: Option<(u16, u16)>, serial: &str) -> String {
    ids.map_or_else(String::new, |(vendor, product)| {
        DeviceKey::new(vendor, product, Some(serial)).id()
    })
}

/// The calibration step's live preview: a reading through `cal`, by the
/// core model a run applies (`PadCal::apply`), so the page never
/// re-implements the shaping.
#[cfg(test)]
pub fn cal_preview(cal: &PadCal, axes: [f32; 6]) -> [f32; 6] {
    cal.sanitized().apply(axes)
}

/// The calibration a run applies to `key`, for the step's editor
/// (`ControllerSettings::calibration_for`: the runtime's lookup rule).
#[cfg(test)]
pub fn cal_for(settings: &ControllerSettings, key: &str) -> Option<PadCal> {
    calibrate::canonical_key(key).map(|k| settings.calibration_for(&k))
}

const STEAM_VIRTUAL_NOTE: &str =
    "Steam Input's virtual pad: it stands for a pad Steam reads; configure that pad in Steam";

fn bus_id(bus: Bus) -> &'static str {
    match bus {
        Bus::Usb => "usb",
        Bus::Bluetooth => "bluetooth",
        _ => "other",
    }
}

/// The answer to [`controllers_detect`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DetectResult {
    pub supported: bool,
    /// Why detection is unavailable, or what went wrong.
    pub message: String,
    pub devices: Vec<DeviceView>,
}

/// `BTN_JOYSTICK` / `BTN_GAMEPAD` in `linux/input-event-codes.h`.
#[cfg_attr(
    not(any(target_os = "linux", test)),
    expect(dead_code, reason = "Linux detection; tested on every host")
)]
const BTN_JOYSTICK: usize = 0x120;
#[cfg_attr(
    not(any(target_os = "linux", test)),
    expect(dead_code, reason = "Linux detection; tested on every host")
)]
const BTN_GAMEPAD: usize = 0x130;

/// Whether a sysfs `capabilities/key` bitmap (hex words, most significant
/// first, each one `unsigned long`) has `bit`.
#[cfg_attr(
    not(any(target_os = "linux", test)),
    expect(dead_code, reason = "Linux detection; tested on every host")
)]
fn has_key(bitmap: &str, bit: usize) -> bool {
    let words: Vec<&str> = bitmap.split_whitespace().collect();
    let word_bits = usize::BITS as usize;
    let Some(word) = words
        .len()
        .checked_sub(1 + bit / word_bits)
        .and_then(|i| words.get(i))
    else {
        return false;
    };
    u64::from_str_radix(word, 16).is_ok_and(|w| w >> (bit % word_bits) & 1 == 1)
}

#[cfg_attr(
    not(any(target_os = "linux", test)),
    expect(dead_code, reason = "Linux detection; tested on every host")
)]
fn hex_id(raw: &str) -> Option<u16> {
    u16::from_str_radix(raw.trim(), 16).ok()
}

/// Where a device's mapping comes from: nowhere needed, the built-in lines,
/// or the user's file.
fn mapping_source(family: Family, guid: Guid, user: Option<&Database>) -> &'static str {
    if !family.read_over_hid() {
        return "not_needed";
    }
    if user.and_then(|db| db.lookup(guid)).is_some() {
        "user"
    } else if built_in().lookup(guid).is_some() {
        "built_in"
    } else {
        "missing"
    }
}

/// The pads under `root` (`/sys/class/input` on a real system): every input
/// node whose key capabilities include a gamepad or joystick button, read
/// from its `id/*` and `name` files. `user` is the user's mapping file;
/// `platform` decides what [`Family::support`] says.
#[cfg_attr(
    not(any(target_os = "linux", test)),
    expect(dead_code, reason = "Linux detection; tested on every host")
)]
pub fn detect_in(
    root: &Path,
    user: Option<&Database>,
    platform: Platform,
) -> std::io::Result<Vec<DeviceView>> {
    let mut nodes: Vec<PathBuf> = std::fs::read_dir(root)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("input"))
        })
        .collect();
    nodes.sort();
    let read = |p: &Path, f: &str| std::fs::read_to_string(p.join(f)).unwrap_or_default();
    let mut devices = Vec::new();
    for node in nodes {
        let keys = read(&node, "capabilities/key");
        if !has_key(&keys, BTN_GAMEPAD) && !has_key(&keys, BTN_JOYSTICK) {
            continue;
        }
        let (Some(bus), Some(vendor), Some(product)) = (
            hex_id(&read(&node, "id/bustype")),
            hex_id(&read(&node, "id/vendor")),
            hex_id(&read(&node, "id/product")),
        ) else {
            continue;
        };
        let version = hex_id(&read(&node, "id/version")).unwrap_or(0);
        let name = read(&node, "name").trim().to_owned();
        // The input device's unique id (a Bluetooth pad's address).
        let uniq = read(&node, "uniq");
        let family = Family::resolve(vendor, product, &name);
        let bus = Bus::from_code(bus);
        let guid = Guid::from_ids(Ids {
            bus,
            vendor,
            product,
            version,
        });
        devices.push(DeviceView {
            name,
            vendor: format!("{vendor:04x}"),
            product: format!("{product:04x}"),
            bus: bus_id(bus),
            family: family_view(family, platform),
            guid: guid.to_string(),
            mapping: mapping_source(family, guid, user),
            slot: None,
            note: if (vendor, product) == STEAM_VIRTUAL_PAD {
                STEAM_VIRTUAL_NOTE.to_owned()
            } else {
                String::new()
            },
            cal_key: cal_key(Some((vendor, product)), &uniq),
        });
    }
    Ok(devices)
}

/// The pads a Windows host reports, as the HLE enumerates them; a fake in
/// tests (the real one opens no device for reading or writing).
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "Windows detection; tested on every host")
)]
pub trait HostPads {
    /// Every present HID interface (`hidpad::hid_records`).
    fn hid(&self) -> Vec<HidRecord>;
    /// Every connected XInput slot (`hidpad::xinput_records`).
    fn xinput(&self) -> Vec<XInputRecord>;
}

/// The real Windows host: the HLE's own enumeration.
#[cfg(windows)]
pub struct Win32Pads;

#[cfg(windows)]
impl HostPads for Win32Pads {
    fn hid(&self) -> Vec<HidRecord> {
        boxon_hle::modules::hidpad::hid_records()
    }
    fn xinput(&self) -> Vec<XInputRecord> {
        boxon_hle::modules::hidpad::xinput_records()
    }
}

/// The pads a Windows host reports, as the runtime will see them: every
/// XInput slot (family from its own ids, `host::xinput_slot_family`), then
/// every HID pad collection the HLE could read, minus those that are the
/// same pad as an XInput slot (`pad_map::hid_skip`). A pad Steam Input
/// presents is listed with that note, because the runtime leaves it to
/// Steam. `platform` decides what [`Family::support`] says.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "Windows detection; tested on every host")
)]
pub fn detect_windows(
    host: &dyn HostPads,
    user: Option<&Database>,
    steam: &SteamIgnore,
    platform: Platform,
) -> Vec<DeviceView> {
    let hid = host.hid();
    let slots = host.xinput();
    let ig_ids: Vec<(u16, u16)> = hid
        .iter()
        .filter(|r| r.xinput)
        .map(HidRecord::ids)
        .collect();
    let xinput_ids = pads::xinput_ids(&ig_ids, &slots);
    let hex = |ids: Option<(u16, u16)>| {
        ids.map_or((String::new(), String::new()), |(v, p)| {
            (format!("{v:04x}"), format!("{p:04x}"))
        })
    };
    let mut devices: Vec<DeviceView> = slots
        .iter()
        .map(|slot| {
            let family = pads::xinput_slot_family(slot.ids, &ig_ids);
            // The XInput interface's product string names the pad, if any.
            let named = slot
                .ids
                .and_then(|ids| hid.iter().find(|r| r.xinput && r.ids() == ids))
                .map(|r| r.name.clone())
                .filter(|n| !n.is_empty());
            let (vendor, product) = hex(slot.ids);
            DeviceView {
                name: named.unwrap_or_else(|| family.label().to_owned()),
                vendor,
                product,
                bus: if slot.wireless { "wireless" } else { "usb" },
                family: family_view(family, platform),
                guid: slot.ids.map_or_else(String::new, |(vendor, product)| {
                    Guid::from_ids(Ids {
                        bus: Bus::Usb,
                        vendor,
                        product,
                        version: 0,
                    })
                    .to_string()
                }),
                mapping: "not_needed",
                slot: Some(slot.slot),
                note: if slot.ids == Some(STEAM_VIRTUAL_PAD) {
                    STEAM_VIRTUAL_NOTE.to_owned()
                } else {
                    String::new()
                },
                // XInput reports no serial; the HLE keys the slot by ids.
                cal_key: cal_key(slot.ids, ""),
            }
        })
        .collect();
    for record in hid.iter().filter(|r| !r.xinput) {
        let family = Family::resolve(record.vendor, record.product, &record.name);
        let note = match hid_skip(record, family, &xinput_ids, steam) {
            // Not a pad, or listed above as its XInput slot.
            Some(HidSkip::NotAPad | HidSkip::XInputTwin) => continue,
            Some(skip @ HidSkip::SteamInput) => skip.reason().to_owned(),
            Some(HidSkip::NotReadOverHid) | None => String::new(),
        };
        let guid = Guid::from_ids(Ids {
            bus: record.bus,
            vendor: record.vendor,
            product: record.product,
            version: record.version,
        });
        let (vendor, product) = hex(Some(record.ids()));
        devices.push(DeviceView {
            name: record.name.clone(),
            vendor,
            product,
            bus: bus_id(record.bus),
            family: family_view(family, platform),
            guid: guid.to_string(),
            mapping: if note.is_empty() {
                mapping_source(family, guid, user)
            } else {
                "not_needed"
            },
            slot: None,
            note,
            cal_key: cal_key(Some(record.ids()), &record.serial),
        });
    }
    devices
}

/// The answer to `db_check`.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DbCheck {
    pub ok: bool,
    /// Lines the runtime will use.
    pub lines: usize,
    /// Lines for another platform, which the runtime skips.
    pub other_platform: usize,
    pub errors: Vec<String>,
    pub message: String,
}

/// Reads a user mapping file as the HLE will (Windows lines only).
#[cfg(test)]
pub fn db_check(path: &str) -> DbCheck {
    let path = path.trim();
    if path.is_empty() {
        return DbCheck {
            ok: true,
            lines: 0,
            other_platform: 0,
            errors: Vec::new(),
            message: format!("No file: the {} built-in lines only.", built_in().len()),
        };
    }
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let loaded = Database::parse(&text, Some(RUNTIME_PLATFORM));
            let errors: Vec<String> = loaded
                .errors
                .iter()
                .map(|e| format!("line {}: {}", e.line, e.error))
                .collect();
            DbCheck {
                ok: errors.is_empty(),
                lines: loaded.database.len(),
                other_platform: loaded.other_platform,
                message: format!(
                    "{} line(s) used, {} for other platforms skipped, {} label-bound twin(s) skipped for their by-position line, {} unusable.",
                    loaded.database.len(),
                    loaded.other_platform,
                    loaded.label_twins,
                    errors.len()
                ),
                errors,
            }
        }
        Err(e) => DbCheck {
            ok: false,
            lines: 0,
            other_platform: 0,
            errors: Vec::new(),
            message: format!("Cannot read {path}: {e}"),
        },
    }
}

/// The user's mapping file, if it reads.
fn user_database(path: &str) -> Option<Database> {
    let path = path.trim();
    (!path.is_empty())
        .then(|| std::fs::read_to_string(path).ok())
        .flatten()
        .map(|text| Database::parse(&text, Some(RUNTIME_PLATFORM)).database)
}

/// What the last run published.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PromptStatus {
    /// Whether a run has published anything.
    pub published: bool,
    pub style: String,
    pub preference: String,
    /// The family id of the pad in slot 0, or `none`.
    pub slot0: String,
}

/// Parses the `key=value` lines `pad_map::prompt_text` writes.
pub fn parse_prompt_status(text: &str) -> PromptStatus {
    let mut status = PromptStatus::default();
    for line in text.lines() {
        match line.split_once('=') {
            Some(("style", v)) => status.style = v.trim().to_owned(),
            Some(("preference", v)) => status.preference = v.trim().to_owned(),
            Some(("slot0", v)) => status.slot0 = v.trim().to_owned(),
            _ => {}
        }
    }
    status.published = !status.style.is_empty();
    status
}

/// The Controllers panel for the saved settings and profile `profile`.
pub fn controllers_view(settings: ControllerSettings, profile: String) -> ControllersView {
    view(&settings, &profile)
}

/// One remap edit; the caller saves `settings` when `status` is `ok`.
pub fn controllers_edit(settings: ControllerSettings, profile: String, op: EditOp) -> EditResult {
    edit(&settings, &profile, &op)
}

fn detected(devices: Vec<DeviceView>) -> DetectResult {
    DetectResult {
        supported: true,
        message: if devices.is_empty() {
            "No controller is connected.".into()
        } else {
            String::new()
        },
        devices,
    }
}

/// The pads plugged into this machine: sysfs on Linux, the HLE's HID and
/// XInput enumeration on Windows.
pub fn controllers_detect(mapping_db: String, input_backend: Option<String>) -> DetectResult {
    let user = user_database(&mapping_db);
    let platform = launch_platform(BackendRequest::parse(
        input_backend.as_deref().unwrap_or(""),
    ));
    #[cfg(windows)]
    {
        let steam = SteamIgnore::from_var(|k| std::env::var(k).ok());
        detected(detect_windows(&Win32Pads, user.as_ref(), &steam, platform))
    }
    #[cfg(target_os = "linux")]
    {
        match detect_in(Path::new("/sys/class/input"), user.as_ref(), platform) {
            Ok(devices) => detected(devices),
            Err(e) => DetectResult {
                supported: false,
                message: format!("Cannot read /sys/class/input: {e}"),
                devices: Vec::new(),
            },
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (user, platform, detected);
        DetectResult {
            supported: false,
            message: "Pad detection reads Linux sysfs or the Windows HID and XInput APIs; this host has neither.".into(),
            devices: Vec::new(),
        }
    }
}

/// Merges platform enumeration (`controllers_detect`) with live polled [`crate::gamepad::ConnectedPad`]
/// entries without duplicating devices already matched by USB/Bluetooth VID/PID.
pub fn detect_with_live_pads(
    mapping_db: String,
    input_backend: Option<String>,
    live_pads: &[crate::gamepad::ConnectedPad],
) -> Vec<DeviceView> {
    let platform = launch_platform(BackendRequest::parse(
        input_backend.as_deref().unwrap_or(""),
    ));
    let mut devices = controllers_detect(mapping_db, input_backend).devices;
    merge_live_pads_into(&mut devices, live_pads, platform);
    devices
}

fn merge_live_pads_into(
    devices: &mut Vec<DeviceView>,
    live_pads: &[crate::gamepad::ConnectedPad],
    platform: Platform,
) {
    for pad in live_pads {
        let vid_hex = (pad.vendor != 0).then(|| format!("{:04x}", pad.vendor));
        let pid_hex = (pad.product != 0).then(|| format!("{:04x}", pad.product));
        let already_listed = devices.iter().any(|d| {
            if let (Some(v), Some(p)) = (&vid_hex, &pid_hex) {
                d.vendor == *v && d.product == *p
            } else {
                d.family.id == pad.family.id() && (!pad.raw_name.is_empty() && d.name == pad.raw_name)
            }
        });
        if already_listed {
            continue;
        }
        let bus_kind = match pad.wireless {
            Some(true) => Bus::Bluetooth,
            Some(false) => Bus::Usb,
            None => Bus::Other(0),
        };
        let guid = if pad.vendor != 0 || pad.product != 0 {
            Guid::from_ids(Ids {
                bus: bus_kind,
                vendor: pad.vendor,
                product: pad.product,
                version: 0,
            })
            .to_string()
        } else {
            String::new()
        };
        devices.push(DeviceView {
            name: if pad.raw_name.trim().is_empty() {
                pad.display_label()
            } else {
                pad.raw_name.clone()
            },
            vendor: vid_hex.unwrap_or_default(),
            product: pid_hex.unwrap_or_default(),
            bus: bus_id(bus_kind),
            family: family_view(pad.family, platform),
            guid,
            mapping: "not_needed",
            slot: None,
            note: String::new(),
            cal_key: cal_key(
                (pad.vendor != 0 || pad.product != 0).then_some((pad.vendor, pad.product)),
                "",
            ),
        });
    }
}

/// The prompt style the last run published.
pub fn controllers_prompt_status(config_dir: &Path) -> PromptStatus {
    std::fs::read_to_string(prompt_style_path(config_dir))
        .map(|t| parse_prompt_status(&t))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn bind(s: &ControllerSettings, profile: &str, control: &str, target: &str) -> EditResult {
        edit(
            s,
            profile,
            &EditOp::Bind {
                control: control.into(),
                target: target.into(),
            },
        )
    }

    #[test]
    fn the_default_view_is_the_identity_and_lists_every_family() {
        let v = view(&ControllerSettings::default(), "all");
        assert_eq!(v.profile, ALL_PADS);
        assert_eq!(v.controls.len(), Control::ALL.len());
        assert!(v.controls.iter().all(|c| c.target == c.inherited));
        let guide = v.controls.iter().find(|c| c.id == "guide").unwrap();
        assert_eq!(guide.target, "menu");
        let paddle = v.controls.iter().find(|c| c.id == "paddle1").unwrap();
        assert!(paddle.extra && paddle.target == UNBOUND);
        assert_eq!(v.families.len(), Family::ALL.len());
        assert_eq!(v.profiles.len(), Family::ALL.len() + 1);
        assert_eq!(view(&ControllerSettings::default(), "nope").profile, "all");
        // Every disabled feature carries its reason (Rule 15).
        for f in &v.families {
            for feature in &f.features {
                assert!(
                    feature.state != "disabled" || !feature.detail.is_empty(),
                    "{} {}",
                    f.id,
                    feature.id
                );
            }
        }
    }

    #[test]
    fn edits_layer_family_profiles_over_all_and_refusals_keep_settings() {
        let s = ControllerSettings::default();
        let r = bind(&s, "all", "a", "b");
        assert_eq!(r.status, Status::Ok);
        assert_eq!(r.settings.profiles["all"].buttons["a"], "b");
        let r = bind(&r.settings, "dualsense", "touchpad", "view");
        let ds = r.view.controls.iter().find(|c| c.id == "a").unwrap();
        assert_eq!((ds.target, ds.inherited), ("b", "b"), "inherits all");
        assert!(
            r.view
                .profiles
                .iter()
                .any(|p| p.key == "dualsense" && p.customized)
        );

        let refused = bind(&r.settings, "dualsense", "a", "jump");
        assert_eq!(refused.status, Status::UnknownTarget);
        assert_eq!(refused.settings, r.settings);
        assert_eq!(bind(&s, "arcade", "a", "b").status, Status::UnknownProfile);

        let axis = edit(
            &r.settings,
            "dualsense",
            &EditOp::SetAxis {
                axis: "lefty".into(),
                source: "lefty".into(),
                inverted: true,
            },
        );
        let row = axis.view.axes.iter().find(|a| a.id == "lefty").unwrap();
        assert!(row.inverted && !row.inherited_inverted);

        let reset = edit(&axis.settings, "dualsense", &EditOp::ResetProfile);
        assert!(!reset.settings.profiles.contains_key("dualsense"));
        assert!(reset.settings.profiles.contains_key("all"));
    }

    #[test]
    fn the_page_sends_ops_in_its_json_shape() {
        let op: EditOp =
            serde_json::from_str(r#"{"op":"bind","control":"paddle1","target":"a"}"#).unwrap();
        assert_eq!(
            op,
            EditOp::Bind {
                control: "paddle1".into(),
                target: "a".into()
            }
        );
        let op: EditOp =
            serde_json::from_str(r#"{"op":"set_axis","axis":"rightx","source":"leftx"}"#).unwrap();
        assert!(matches!(
            op,
            EditOp::SetAxis {
                inverted: false,
                ..
            }
        ));
        let op: EditOp = serde_json::from_str(r#"{"op":"reset_profile"}"#).unwrap();
        assert_eq!(op, EditOp::ResetProfile);
        // #297: the calibration step's ops, with a partial calibration (the
        // rest keeps its defaults).
        let op: EditOp = serde_json::from_str(
            r#"{"op":"set_calibration","device":"054c:0ce6","cal":{"left":{"deadzone":0.1,"gate":"octagon","x":{"center":0.02}}}}"#,
        )
        .unwrap();
        let EditOp::SetCalibration { device, cal } = op else {
            panic!("{op:?}")
        };
        assert_eq!(device, "054c:0ce6");
        assert_eq!((cal.left.deadzone, cal.left.gate), (0.1, Gate::Octagon));
        assert_eq!((cal.left.x.center, cal.left.x.max), (0.02, 1.0));
        assert_eq!(cal.right, PadCal::default().right);
        let op: EditOp =
            serde_json::from_str(r#"{"op":"reset_calibration","device":"all"}"#).unwrap();
        assert_eq!(
            op,
            EditOp::ResetCalibration {
                device: "all".into()
            }
        );
        let op: EditOp =
            serde_json::from_str(r#"{"op":"forget_calibration","device":"057e:2009"}"#).unwrap();
        assert_eq!(
            op,
            EditOp::ForgetCalibration {
                device: "057e:2009".into()
            }
        );
    }

    /// #297: the calibration step's edits, preview and reset to factory.
    #[test]
    fn calibration_edits_preview_and_reset() {
        let s = ControllerSettings::default();
        let v = view(&s, "all");
        assert_eq!(v.calibration.gates, ["circle", "square", "octagon"]);
        let identity = PadCal::default();
        let axes = [1.0, 1.0, -0.25, 0.5, 0.0, 1.0];
        assert_eq!(
            cal_preview(&identity, axes),
            axes,
            "full diagonals stay full"
        );
        let mut cal = PadCal::default();
        cal.left.deadzone = 0.2;
        cal.right_trigger.deadzone = 2.0;
        let r = edit(
            &s,
            "all",
            &EditOp::SetCalibration {
                device: "054C:0CE6".into(),
                cal,
            },
        );
        assert_eq!(r.status, Status::Ok);
        let saved = r.settings.calibration["054c:0ce6"];
        assert_eq!(saved.right_trigger.deadzone, MAX_DEADZONE, "sanitized");
        assert_eq!(cal_for(&r.settings, "054c:0ce6"), Some(saved));
        assert_eq!(
            cal_for(&r.settings, "057e:2009"),
            Some(identity),
            "inherits all"
        );
        assert_eq!(cal_for(&r.settings, "nope"), None);
        assert_eq!(
            cal_preview(&saved, [0.1, 0.1, 0.0, 0.0, 0.0, 0.0])[..2],
            [0.0, 0.0]
        );
        let reset = edit(
            &r.settings,
            "all",
            &EditOp::ResetCalibration {
                device: "054c:0ce6".into(),
            },
        );
        assert!(reset.settings.calibration["054c:0ce6"].is_identity());
        let gone = edit(
            &reset.settings,
            "all",
            &EditOp::ForgetCalibration {
                device: "054c:0ce6".into(),
            },
        );
        assert!(gone.settings.calibration.is_empty());
        let refused = edit(
            &s,
            "all",
            &EditOp::SetCalibration {
                device: "dualsense".into(),
                cal,
            },
        );
        assert_eq!(refused.status, Status::UnknownDevice);
        assert_eq!(refused.settings, s);
    }

    #[test]
    fn key_bitmaps_are_read_from_the_last_word() {
        // A pad: BTN_SOUTH (0x130) in word 4 counting from the end, 64-bit.
        let pad = "7fdb000000000000 0 0 0 0";
        assert!(has_key(pad, BTN_GAMEPAD));
        assert!(!has_key(pad, BTN_JOYSTICK));
        assert!(!has_key("0", BTN_GAMEPAD));
        assert!(!has_key("", BTN_GAMEPAD));
        assert!(has_key("1 0 0 0 0", 0x100));
    }

    fn node(root: &Path, n: &str, ids: [&str; 4], name: &str, keys: &str) {
        let dir = root.join(n);
        fs::create_dir_all(dir.join("id")).unwrap();
        fs::create_dir_all(dir.join("capabilities")).unwrap();
        for (f, v) in ["bustype", "vendor", "product", "version"].iter().zip(ids) {
            fs::write(dir.join("id").join(f), format!("{v}\n")).unwrap();
        }
        fs::write(dir.join("name"), format!("{name}\n")).unwrap();
        fs::write(dir.join("capabilities/key"), format!("{keys}\n")).unwrap();
    }

    #[test]
    fn detection_reads_sysfs_families_and_mapping_sources() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let pad = "7fdb000000000000 0 0 0 0";
        node(
            root,
            "input3",
            ["0003", "054c", "0ce6", "8111"],
            "Wireless Controller",
            pad,
        );
        fs::write(root.join("input3/uniq"), "a0:ab:51:12:34:56\n").unwrap();
        // The DualSense's motion-sensor node: no buttons, not a pad.
        node(
            root,
            "input4",
            ["0003", "054c", "0ce6", "8111"],
            "Motion Sensors",
            "0",
        );
        node(
            root,
            "input5",
            ["0003", "045e", "0b12", "0509"],
            "Xbox pad",
            pad,
        );
        node(
            root,
            "input6",
            ["0005", "2dc8", "6012", "0001"],
            "8BitDo pad",
            pad,
        );
        node(
            root,
            "input7",
            ["0003", "1234", "5678", "0100"],
            "Arcade stick",
            "100000000 0 0 0 0",
        );
        fs::write(root.join("event0"), "").unwrap();

        let found = detect_in(root, None, Platform::Wine).unwrap();
        let summary: Vec<_> = found
            .iter()
            .map(|d| (d.family.id, d.bus, d.mapping))
            .collect();
        assert_eq!(
            summary,
            [
                ("dualsense", "usb", "built_in"),
                ("xbox_series", "usb", "not_needed"),
                ("8bitdo_ultimate", "bluetooth", "missing"),
                ("generic", "usb", "missing"),
            ]
        );
        assert_eq!(found[0].guid, "030000004c050000e60c000011810000");
        // #297: sysfs `uniq` (the Bluetooth address) keys its calibration.
        assert_eq!(found[0].cal_key, "054c:0ce6:a0ab51123456");
        assert_eq!(found[1].cal_key, "045e:0b12");

        // A user line for the stick makes it mapped.
        let user = Database::parse(
            "03000000341200007856000000010000,Arcade stick,a:b0,b:b1,platform:Windows",
            Some(RUNTIME_PLATFORM),
        )
        .database;
        let found = detect_in(root, Some(&user), Platform::Wine).unwrap();
        assert_eq!(found[3].mapping, "user");
        assert!(detect_in(&root.join("missing"), None, Platform::Wine).is_err());
    }

    /// A fake Windows host: records as `hidpad` would report them.
    struct FakeHost {
        hid: Vec<HidRecord>,
        xinput: Vec<XInputRecord>,
    }

    impl HostPads for FakeHost {
        fn hid(&self) -> Vec<HidRecord> {
            self.hid.clone()
        }
        fn xinput(&self) -> Vec<XInputRecord> {
            self.xinput.clone()
        }
    }

    fn hid(ids: (u16, u16), usage: u16, bus: Bus, xinput: bool, name: &str) -> HidRecord {
        HidRecord {
            vendor: ids.0,
            product: ids.1,
            version: 0x0100,
            usage_page: 1,
            usage,
            name: name.into(),
            bus,
            xinput,
            serial: String::new(),
        }
    }

    fn feature<'a>(d: &'a DeviceView, id: &str) -> &'a FeatureView {
        d.family.features.iter().find(|f| f.id == id).unwrap()
    }

    /// Windows detection (#284): XInput slots by their own ids (a USB Xbox
    /// pad has no HID interface, review finding #7), HID pads with the HLE's
    /// rules, twins and non-pads dropped, Steam's pads explained.
    #[test]
    fn windows_records_become_the_same_device_views() {
        let host = FakeHost {
            hid: vec![
                // The Bluetooth Xbox pad's XInput interface: names slot 1.
                hid(
                    (0x045e, 0x0b13),
                    5,
                    Bus::Bluetooth,
                    true,
                    "Xbox Wireless Controller",
                ),
                HidRecord {
                    serial: "a0:ab:51:12:34:56".into(),
                    ..hid(
                        (0x054c, 0x0ce6),
                        5,
                        Bus::Bluetooth,
                        false,
                        "Wireless Controller",
                    )
                },
                // The DualSense's other collections and a keyboard: not pads.
                hid(
                    (0x054c, 0x0ce6),
                    0x06,
                    Bus::Bluetooth,
                    false,
                    "Wireless Controller",
                ),
                hid((0x046d, 0xc31c), 0x06, Bus::Usb, false, "Keyboard"),
                // An 8BitDo pad seen both as XInput (same ids) and HID.
                hid((0x2dc8, 0x6012), 5, Bus::Usb, false, "8BitDo Ultimate"),
                hid((0x1234, 0x5678), 4, Bus::Usb, false, "Arcade stick"),
            ],
            xinput: vec![
                XInputRecord {
                    slot: 0,
                    ids: Some((0x045e, 0x0b12)),
                    wireless: false,
                },
                XInputRecord {
                    slot: 1,
                    ids: Some((0x045e, 0x0b13)),
                    wireless: true,
                },
                XInputRecord {
                    slot: 2,
                    ids: Some((0x2dc8, 0x6012)),
                    wireless: false,
                },
            ],
        };
        let found = detect_windows(
            &host,
            None,
            &SteamIgnore::default(),
            Platform::NativeWindows,
        );
        let summary: Vec<_> = found
            .iter()
            .map(|d| (d.family.id, d.bus, d.mapping, d.slot))
            .collect();
        assert_eq!(
            summary,
            [
                ("xbox_series", "usb", "not_needed", Some(0)),
                ("xbox_series", "wireless", "not_needed", Some(1)),
                ("8bitdo_ultimate", "usb", "not_needed", Some(2)),
                ("dualsense", "bluetooth", "built_in", None),
                ("generic", "usb", "missing", None),
            ]
        );
        assert_eq!(found[0].name, "Xbox Series X|S controller");
        assert_eq!(found[1].name, "Xbox Wireless Controller");
        // #297: the keys the HLE looks calibration up with: XInput slots by
        // ids, HID pads with their serial when they report one.
        assert_eq!(found[0].cal_key, "045e:0b12");
        assert_eq!(found[3].cal_key, "054c:0ce6:a0ab51123456");
        assert_eq!(found[4].cal_key, "1234:5678");
        assert_eq!(found[3].guid, "050000004c050000e60c000000010000");
        // Native Windows drives the impulse triggers; the same pad under
        // Wine shows them disabled with the reason.
        assert_eq!(feature(&found[0], "trigger_effects").state, "driven");
        let wine = detect_windows(&host, None, &SteamIgnore::default(), Platform::Wine);
        let triggers = feature(&wine[0], "trigger_effects");
        assert_eq!(triggers.state, "disabled");
        assert!(triggers.detail.contains("Wine"), "{}", triggers.detail);
        assert!(found.iter().all(|d| d.note.is_empty()));
    }

    /// Review finding #5: Steam Input's virtual pad in an XInput slot and
    /// the physical DualSense it presents; without `XInputGetCapabilitiesEx`
    /// the slot takes the family its XInput interfaces agree on.
    #[test]
    fn steam_input_pads_are_explained_and_slots_fall_back_to_ig_ids() {
        let host = FakeHost {
            hid: vec![hid((0x054c, 0x0ce6), 5, Bus::Usb, false, "DualSense")],
            xinput: vec![XInputRecord {
                slot: 0,
                ids: Some(STEAM_VIRTUAL_PAD),
                wireless: false,
            }],
        };
        let steam = SteamIgnore::parse("0x054c/0x0ce6");
        let found = detect_windows(&host, None, &steam, Platform::NativeWindows);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].family.id, "xinput");
        assert!(found[0].note.contains("Steam Input's virtual pad"));
        assert_eq!(found[1].family.id, "dualsense");
        assert_eq!(found[1].mapping, "not_needed");
        assert!(
            found[1].note.contains("Steam Input presents"),
            "{}",
            found[1].note
        );

        let old = FakeHost {
            hid: vec![hid((0x045e, 0x02ea), 5, Bus::Usb, true, "")],
            xinput: vec![XInputRecord {
                slot: 3,
                ids: None,
                wireless: false,
            }],
        };
        let found = detect_windows(&old, None, &SteamIgnore::default(), Platform::Wine);
        assert_eq!(found.len(), 1);
        assert_eq!(
            (found[0].family.id, found[0].vendor.as_str(), found[0].slot),
            ("xbox_one", "", Some(3))
        );
        assert!(found[0].guid.is_empty());
        assert!(found[0].cal_key.is_empty(), "no ids, no key: it gets `all`");
    }

    #[test]
    fn db_check_reports_lines_platforms_and_errors() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("pads.txt");
        fs::write(
            &file,
            "# mine\n\
             03000000341200007856000000000000,Stick,a:b0,platform:Windows\n\
             03000000341200007856000000000000,Stick,a:b0,platform:Linux\n\
             zz,Broken,a:b0\n",
        )
        .unwrap();
        let c = db_check(file.to_str().unwrap());
        assert_eq!((c.ok, c.lines, c.other_platform), (false, 1, 1));
        assert_eq!(c.errors.len(), 1);
        assert!(c.errors[0].starts_with("line 4:"), "{:?}", c.errors);
        assert!(db_check("").ok);
        assert!(!db_check(tmp.path().join("none").to_str().unwrap()).ok);
    }

    #[test]
    fn prompt_status_parses_what_the_runtime_writes() {
        let text = boxon_hle::modules::pad_map::prompt_text(
            PromptStyle::PlayStation,
            PromptStyle::Auto,
            Some(Family::DualSense),
        );
        let s = parse_prompt_status(&text);
        assert!(s.published);
        assert_eq!(
            (s.style.as_str(), s.preference.as_str(), s.slot0.as_str()),
            ("playstation", "auto", "dualsense")
        );
        assert!(!parse_prompt_status("").published);
        assert_eq!(
            prompt_style_path(Path::new("/cfg")),
            Path::new("/cfg/prompt-style.txt")
        );
    }

    /// `#296`: the panel offers every backend and shows what a run would
    /// pick; a backend that never probes for the library is deterministic.
    #[test]
    fn the_view_offers_every_input_backend_and_the_expected_pick() {
        let v = view(&ControllerSettings::default(), "all");
        assert_eq!(v.input_backends, ["auto", "unixlib", "hid", "native"]);
        let settings = ControllerSettings {
            input_backend: BackendRequest::Hid,
            ..ControllerSettings::default()
        };
        let v = view(&settings, "all");
        // `hid` is Wine's / Windows' HID path everywhere (`backend::select`);
        // `native` is Windows' own path, which under Wine means `hid`.
        assert_eq!(v.input_backend, "hid");
        let native = if cfg!(windows) { "native" } else { "hid" };
        assert_eq!(launch_backend(BackendRequest::Native).as_str(), native);
        assert_eq!(launch_backend(BackendRequest::Hid).as_str(), "hid");
        if !cfg!(windows) {
            // Wine's HID path: no impulse triggers on Xbox pads.
            let xbox = v.families.iter().find(|f| f.id == "xbox_series").unwrap();
            let triggers = xbox
                .features
                .iter()
                .find(|f| f.id == "trigger_effects")
                .unwrap();
            assert_eq!(triggers.state, "disabled", "{triggers:?}");
        }
    }

    #[test]
    fn live_pads_merge_without_duplicating_matching_vid_pid() {
        let mut devices = vec![DeviceView {
            name: "Sony Interactive Entertainment Wireless Controller".to_owned(),
            vendor: "054c".to_owned(),
            product: "09cc".to_owned(),
            bus: "usb",
            family: family_view(Family::DualShock4, Platform::Unixlib),
            guid: String::new(),
            mapping: "built_in",
            slot: None,
            note: String::new(),
            cal_key: "054c:09cc".to_owned(),
        }];
        let pads = [
            crate::gamepad::ConnectedPad {
                raw_name: "PS4 Controller".to_owned(),
                vendor: 0x054c,
                product: 0x09cc,
                family: Family::DualShock4,
                wireless: Some(false),
            },
            crate::gamepad::ConnectedPad {
                raw_name: "Xbox Series X Controller".to_owned(),
                vendor: 0x045e,
                product: 0x0b12,
                family: Family::XboxSeries,
                wireless: Some(true),
            },
        ];
        merge_live_pads_into(&mut devices, &pads, Platform::Unixlib);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].family.id, "dualshock4");
        assert_eq!(devices[1].family.id, "xbox_series");
        assert_eq!(devices[1].bus, "bluetooth");
    }
}

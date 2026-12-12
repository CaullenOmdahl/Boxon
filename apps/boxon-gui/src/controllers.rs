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
//! The panel also lists the pads plugged into this machine, read from Linux
//! sysfs ([`detect_in`], with the root injectable for tests; nothing here
//! opens a device), each with its family and what Boxon drives on it
//! ([`Family::support`]: driven, or disabled with the reason), checks a user
//! mapping file the way the HLE will load it, and shows the prompt style the
//! last run published ([`prompt_style_path`]).
//!
//! Threading: pure functions and short file reads; the commands hold no state.

use std::path::{Path, PathBuf};

use boxon_core::controller::family::{Feature, InputPath, Support, built_in};
use boxon_core::controller::remap::{
    ALL_PADS, EditError, MAX_DEADZONE, PlayerLeds, Remap, UNBOUND,
};
use boxon_core::controller::sdl::{Bus, Database, Guid, Ids};
use boxon_core::controller::{Axis, Control, ControllerSettings, Family, PromptStyle};
use boxon_core::key_bindings::Action;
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

fn family_view(family: Family) -> FamilyView {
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
                let (state, detail) = match family.support(f) {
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
    pub max_deadzone: f32,
    /// Anything in the saved settings that had to be dropped.
    pub notes: Vec<String>,
}

fn profile_key(key: &str) -> &'static str {
    Family::from_id(key).map_or(ALL_PADS, Family::id)
}

/// The panel's view of `settings` with profile `key` selected (unknown keys
/// select `all`).
pub fn view(settings: &ControllerSettings, key: &str) -> ControllersView {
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
        families: Family::ALL.into_iter().map(family_view).collect(),
        prompt_styles: PromptStyle::ALL
            .into_iter()
            .map(PromptStyle::as_str)
            .collect(),
        player_leds: [PlayerLeds::Slot, PlayerLeds::Off]
            .into_iter()
            .map(PlayerLeds::as_str)
            .collect(),
        max_deadzone: MAX_DEADZONE,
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
}

impl From<EditError> for Status {
    fn from(e: EditError) -> Self {
        match e {
            EditError::UnknownProfile => Status::UnknownProfile,
            EditError::UnknownControl => Status::UnknownControl,
            EditError::UnknownTarget => Status::UnknownTarget,
            EditError::UnknownAxis => Status::UnknownAxis,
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
    pub vendor: String,
    pub product: String,
    /// `usb`, `bluetooth` or `other`.
    pub bus: &'static str,
    pub family: FamilyView,
    /// The SDL GUID the mapping database is searched with.
    pub guid: String,
    /// `not_needed` (XInput / Steam Input), `built_in`, `user` or `missing`.
    pub mapping: &'static str,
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
const BTN_JOYSTICK: usize = 0x120;
const BTN_GAMEPAD: usize = 0x130;

/// Whether a sysfs `capabilities/key` bitmap (hex words, most significant
/// first, each one `unsigned long`) has `bit`.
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
/// from its `id/*` and `name` files. `user` is the user's mapping file.
pub fn detect_in(root: &Path, user: Option<&Database>) -> std::io::Result<Vec<DeviceView>> {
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
            bus: match bus {
                Bus::Usb => "usb",
                Bus::Bluetooth => "bluetooth",
                _ => "other",
            },
            family: family_view(family),
            guid: guid.to_string(),
            mapping: mapping_source(family, guid, user),
        });
    }
    Ok(devices)
}

/// The answer to [`controllers_db_check`].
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
#[tauri::command]
pub fn controllers_view(settings: ControllerSettings, profile: String) -> ControllersView {
    view(&settings, &profile)
}

/// One remap edit; the page saves `settings` when `status` is `ok`.
#[tauri::command]
pub fn controllers_edit(settings: ControllerSettings, profile: String, op: EditOp) -> EditResult {
    edit(&settings, &profile, &op)
}

/// The pads plugged into this machine.
#[tauri::command]
pub fn controllers_detect(mapping_db: String) -> DetectResult {
    if !cfg!(target_os = "linux") {
        return DetectResult {
            supported: false,
            message: "Pad detection reads Linux sysfs; it is not available on this host.".into(),
            devices: Vec::new(),
        };
    }
    let user = user_database(&mapping_db);
    match detect_in(Path::new("/sys/class/input"), user.as_ref()) {
        Ok(devices) => DetectResult {
            supported: true,
            message: if devices.is_empty() {
                "No controller is connected.".into()
            } else {
                String::new()
            },
            devices,
        },
        Err(e) => DetectResult {
            supported: false,
            message: format!("Cannot read /sys/class/input: {e}"),
            devices: Vec::new(),
        },
    }
}

/// Checks a user mapping file.
#[tauri::command]
pub fn controllers_db_check(path: String) -> DbCheck {
    db_check(&path)
}

/// The prompt style the last run published.
#[tauri::command]
pub fn controllers_prompt_status(
    state: tauri::State<'_, crate::backend::AppState>,
) -> PromptStatus {
    std::fs::read_to_string(prompt_style_path(&state.config_dir))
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

        let found = detect_in(root, None).unwrap();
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

        // A user line for the stick makes it mapped.
        let user = Database::parse(
            "03000000341200007856000000010000,Arcade stick,a:b0,b:b1,platform:Windows",
            Some(RUNTIME_PLATFORM),
        )
        .database;
        let found = detect_in(root, Some(&user)).unwrap();
        assert_eq!(found[3].mapping, "user");
        assert!(detect_in(&root.join("missing"), None).is_err());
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
}

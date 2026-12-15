//! Controller mapping in the HLE (`#284`): the run's settings, the mapping
//! database, which HID pad plays which slot, and the prompt style.
//!
//! Everything here is pure or behind injectable functions so it is tested on
//! every host; the Windows HID reader (`hidpad`) and the input poll
//! (`gameinput`'s host source) call it.
//!
//! * [`settings`]: `BOXON_PAD_*` / `BOXON_PROMPT_STYLE` read once with
//!   `ControllerSettings::from_vars`, the exact inverse of what the launcher
//!   exports (`ControllerSettings::to_env`).
//! * [`database`]: Boxon's built-in mapping lines with the user's
//!   `BOXON_PAD_DB` file over them.
//! * [`mapper`]: per-family remap and label swap, built once.
//! * [`calibration`]: a device's stick and trigger calibration (`#297`) by
//!   its ids and serial, resolved once per run; every backend hands it to
//!   `Mapper::apply` with the device's reading.
//! * [`hid_pad_for_slot`]: XInput keeps its slots; HID pads fill the empty
//!   ones in the order they connected.
//! * [`hid_skip`]: why a HID interface is not read as a pad (the
//!   HLE's scan logs it; the launcher's Windows detector shows it), so no
//!   pad is read twice.
//! * [`publish_prompt`]: the resolved prompt style written to
//!   `BOXON_PROMPT_STYLE_FILE` whenever it changes, for external title
//!   profiles and clean-room mod hooks (no glyphs ship with Boxon).
//!
//! Threading: [`settings`], [`database`], [`mapper`] and the calibrations
//! are immutable after first use; [`calibration`] logs each device once
//! behind a mutex. The prompt publisher's state sits behind a mutex taken only by
//! the input poll thread.

use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, PoisonError};

use boxon_core::controller::calibrate::{Calibrations, DeviceKey, Match, PadCal};
use boxon_core::controller::family::built_in;
use boxon_core::controller::host::{HidRecord, SteamIgnore};
use boxon_core::controller::remap::{Mapper, PlayerLeds};
use boxon_core::controller::sdl::Database;
use boxon_core::controller::{ControllerSettings, Family, PromptStyle};

/// A host path as this process opens it: under Wine a Unix path from the
/// launcher (`/home/...`) is `Z:\home\...`. One implementation for the
/// controller database and the input recorder (`gameinput::replay`).
pub(crate) fn host_path(raw: &std::ffi::OsStr) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = raw.to_str()
        && s.starts_with('/')
        && !s.starts_with("//")
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    PathBuf::from(raw)
}

/// The run's controller settings, read once.
pub fn settings() -> &'static ControllerSettings {
    static SETTINGS: LazyLock<ControllerSettings> = LazyLock::new(|| {
        let (settings, notes) = ControllerSettings::from_vars(boxon_core::env::var);
        for note in &notes {
            tracing::warn!(%note, "controller settings");
        }
        settings
    });
    &SETTINGS
}

/// The built-in lines with the file at `path` (if any) over them, and what
/// went wrong reading it. `read` is the file system in tests.
pub fn load_database(
    path: Option<&Path>,
    read: impl Fn(&Path) -> std::io::Result<String>,
) -> (Database, Vec<String>) {
    let mut database = built_in();
    let mut notes = Vec::new();
    if let Some(path) = path {
        match read(path) {
            Ok(text) => {
                let loaded = Database::parse(&text, Some("Windows"));
                for e in &loaded.errors {
                    notes.push(format!("{}:{}: {}", path.display(), e.line, e.error));
                }
                tracing::info!(
                    path = %path.display(),
                    lines = loaded.database.len(),
                    other_platform = loaded.other_platform,
                    label_twins = loaded.label_twins,
                    "controller mapping file"
                );
                database.overlay(&loaded.database);
            }
            Err(error) => notes.push(format!("{}: {error}", path.display())),
        }
    }
    (database, notes)
}

/// The run's mapping database, read once.
pub fn database() -> &'static Database {
    static DATABASE: LazyLock<Database> = LazyLock::new(|| {
        let raw = &settings().mapping_db;
        let path = (!raw.is_empty()).then(|| host_path(raw.as_ref()));
        let (database, notes) = load_database(path.as_deref(), |p| std::fs::read_to_string(p));
        for note in &notes {
            tracing::warn!(%note, "BOXON_PAD_DB");
        }
        database
    });
    &DATABASE
}

/// What the run applies to pads of `family`.
pub fn mapper(family: Family) -> &'static Mapper {
    static MAPPERS: LazyLock<Vec<Mapper>> =
        LazyLock::new(|| Family::ALL.iter().map(|&f| settings().mapper(f)).collect());
    let index = Family::ALL
        .iter()
        .position(|&f| f == family)
        .expect("every family is in ALL");
    &MAPPERS[index]
}

/// The run's calibrations, resolved once.
fn calibrations() -> &'static Calibrations {
    static CALIBRATIONS: LazyLock<Calibrations> = LazyLock::new(|| settings().calibrations());
    &CALIBRATIONS
}

/// The calibration of the device with these ids (`None`: the path does not
/// report them, an XInput slot without `XInputGetCapabilitiesEx`; it gets
/// `all`) and serial (`None` when the path reports none: SDL3, XInput). No
/// allocation for a device already seen; each device's match is logged once.
pub fn calibration(ids: Option<(u16, u16)>, serial: Option<&str>) -> &'static PadCal {
    static LOGGED: Mutex<Vec<(u16, u16, Option<String>)>> = Mutex::new(Vec::new());
    let Some((vendor, product)) = ids else {
        return &calibrations().all;
    };
    let (cal, how) = calibrations().lookup(vendor, product, serial);
    let mut logged = LOGGED.lock().unwrap_or_else(PoisonError::into_inner);
    if !logged
        .iter()
        .any(|(v, p, s)| (*v, *p) == (vendor, product) && s.as_deref() == serial)
    {
        logged.push((vendor, product, serial.map(str::to_owned)));
        let key = DeviceKey::new(vendor, product, serial).id();
        let how = match how {
            Match::Serial => "its own (ids and serial)",
            Match::Ids => "its own (ids)",
            Match::OnlyEntry => "the only entry with its ids",
            Match::All => "all pads'",
        };
        tracing::info!(
            device = key,
            calibration = how,
            identity = cal.is_identity(),
            "controller calibration"
        );
    }
    cal
}

/// The player number a pad in `slot` lights (0 is off).
pub fn player_for_slot(leds: PlayerLeds, slot: usize) -> u8 {
    match leds {
        PlayerLeds::Slot if slot < 4 => slot as u8 + 1,
        _ => 0,
    }
}

/// Which connected HID pad plays `slot`, given which slots XInput answers.
///
/// INVARIANT (#284): an XInput pad keeps its slot (`#222` let a DualSense
/// play slot 0 only when XInput had none there); HID pads fill the slots
/// XInput leaves empty, in the order they connected. `connected` lists the
/// HID pad indices in that order.
pub fn hid_pad_for_slot(slot: usize, xinput: &[bool], connected: &[usize]) -> Option<usize> {
    if xinput.get(slot).copied().unwrap_or(false) {
        return None;
    }
    let rank = xinput[..slot.min(xinput.len())]
        .iter()
        .filter(|&&taken| !taken)
        .count();
    connected.get(rank).copied()
}

/// Why a HID interface is not read as a pad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HidSkip {
    /// Its top collection is no joystick, gamepad or multi-axis controller.
    NotAPad,
    /// Its family is read through XInput or Steam Input.
    NotReadOverHid,
    /// XInput reports a pad with the same ids: the same pad.
    XInputTwin,
    /// Steam Input presents it as its virtual pad.
    SteamInput,
}

impl HidSkip {
    pub fn reason(self) -> &'static str {
        match self {
            HidSkip::NotAPad => "not a gamepad collection",
            HidSkip::NotReadOverHid => "read through XInput / Steam Input",
            HidSkip::XInputTwin => "XInput has the same pad",
            HidSkip::SteamInput => {
                "Steam Input presents this pad as its virtual XInput pad (SDL_GAMECONTROLLER_IGNORE_DEVICES)"
            }
        }
    }
}

/// Why the HID interface `found` (of `family`) is not read as a pad, or
/// `None` when it is a candidate (a mapping line is still needed).
/// `xinput_ids` are the vendor and product ids XInput reports (its `IG_`
/// interfaces, and the slots' own ids where known); `steam` the pads Steam
/// Input presents.
///
/// INVARIANT (#284): one physical pad plays one slot. A pad XInput already
/// has (same ids) or Steam Input presents as its virtual pad
/// (`SDL_GAMECONTROLLER_IGNORE_DEVICES`) is never also read over HID, or the
/// same hand drives two slots.
pub fn hid_skip(
    found: &HidRecord,
    family: Family,
    xinput_ids: &[(u16, u16)],
    steam: &SteamIgnore,
) -> Option<HidSkip> {
    if !found.is_pad_collection() {
        Some(HidSkip::NotAPad)
    } else if !family.read_over_hid() {
        Some(HidSkip::NotReadOverHid)
    } else if xinput_ids.contains(&found.ids()) {
        Some(HidSkip::XInputTwin)
    } else if steam.presents(found.vendor, found.product) {
        Some(HidSkip::SteamInput)
    } else {
        None
    }
}

/// Tracks the last published prompt style (including KB+M active state, #515).
#[derive(Debug, Default)]
pub struct PromptPublisher {
    last: Option<(PromptStyle, Option<Family>, bool)>,
}

impl PromptPublisher {
    /// Resolves `preference` for the pad in slot 0 and calls `write` with the
    /// file's text when the style or the pad changed.
    pub fn update(
        &mut self,
        preference: PromptStyle,
        slot0: Option<Family>,
        write: impl FnOnce(&str),
    ) {
        let style = preference.resolve(slot0);
        if self.last == Some((style, slot0, false)) {
            return;
        }
        self.last = Some((style, slot0, false));
        tracing::info!(
            style = style.as_str(),
            preference = preference.as_str(),
            slot0 = slot0.map_or("none", Family::id),
            "prompt style"
        );
        write(&prompt_text(style, preference, slot0));
    }

    /// Publishes either `"kbm"` + active per-button keycap labels (when `kbm_active` is true and
    /// `preference == PromptStyle::Auto`) or the resolved controller prompt style (#515).
    pub fn update_with_kbm(
        &mut self,
        preference: PromptStyle,
        slot0: Option<Family>,
        kbm_active: bool,
        bindings: &boxon_core::key_bindings::Bindings,
        write: impl FnOnce(&str),
    ) {
        let use_kbm = kbm_active && preference == PromptStyle::Auto;
        let style = preference.resolve(slot0);
        if self.last == Some((style, slot0, use_kbm)) {
            return;
        }
        self.last = Some((style, slot0, use_kbm));
        if use_kbm {
            tracing::info!(
                style = "kbm",
                preference = preference.as_str(),
                slot0 = "kbm",
                "prompt style"
            );
            write(&prompt_text_kbm(preference, bindings));
        } else {
            tracing::info!(
                style = style.as_str(),
                preference = preference.as_str(),
                slot0 = slot0.map_or("none", Family::id),
                "prompt style"
            );
            write(&prompt_text(style, preference, slot0));
        }
    }
}

fn first_key_label(
    bindings: &boxon_core::key_bindings::Bindings,
    action: boxon_core::key_bindings::Action,
) -> String {
    let layout = bindings.layout();
    bindings
        .keys(action)
        .first()
        .map(|&sc| boxon_core::key_bindings::label(sc, layout))
        .unwrap_or_else(|| "-".to_owned())
}

/// The published `BOXON_PROMPT_STYLE_FILE` payload when KB+M is active: `style=kbm` plus active
/// per-button keycap labels consumed by both the Control Legend HUD (`F8`) and external `#229`
/// glyph hooks (#515).
pub fn prompt_text_kbm(
    preference: PromptStyle,
    bindings: &boxon_core::key_bindings::Bindings,
) -> String {
    use boxon_core::key_bindings::Action;
    let mv = format!(
        "{}/{}/{}/{}",
        first_key_label(bindings, Action::LeftStickUp),
        first_key_label(bindings, Action::LeftStickLeft),
        first_key_label(bindings, Action::LeftStickDown),
        first_key_label(bindings, Action::LeftStickRight),
    );
    format!(
        "style=kbm\npreference={}\nslot0=kbm\n\
         A={}\nB={}\nX={}\nY={}\n\
         LB={}\nRB={}\nLT={}\nRT={}\n\
         L3={}\nR3={}\nMenu={}\nView={}\n\
         DUp={}\nDDown={}\nDLeft={}\nDRight={}\n\
         Move={mv}\nLook=Mouse\n",
        preference.as_str(),
        first_key_label(bindings, Action::A),
        first_key_label(bindings, Action::B),
        first_key_label(bindings, Action::X),
        first_key_label(bindings, Action::Y),
        first_key_label(bindings, Action::LeftShoulder),
        first_key_label(bindings, Action::RightShoulder),
        first_key_label(bindings, Action::LeftTrigger),
        first_key_label(bindings, Action::RightTrigger),
        first_key_label(bindings, Action::LeftStickClick),
        first_key_label(bindings, Action::RightStickClick),
        first_key_label(bindings, Action::Menu),
        first_key_label(bindings, Action::View),
        first_key_label(bindings, Action::DpadUp),
        first_key_label(bindings, Action::DpadDown),
        first_key_label(bindings, Action::DpadLeft),
        first_key_label(bindings, Action::DpadRight),
    )
}

/// The published file: `key=value` lines a hook reads.
pub fn prompt_text(style: PromptStyle, preference: PromptStyle, slot0: Option<Family>) -> String {
    format!(
        "style={}\npreference={}\nslot0={}\n",
        style.as_str(),
        preference.as_str(),
        slot0.map_or("none", Family::id)
    )
}

/// Writes `text` to `path` through a temporary file, so a reader never sees
/// half of it.
fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Publishes the prompt style for the pad now in slot 0 (`None`: no pad).
/// Without `BOXON_PROMPT_STYLE_FILE` the style is only logged.
pub fn publish_prompt(slot0: Option<Family>) {
    let bindings = boxon_core::key_bindings::Bindings::defaults(
        boxon_core::key_bindings::Layout::Qwerty,
    );
    publish_prompt_with_kbm(slot0, false, &bindings);
}

/// Publishes the prompt style for slot 0, switching to `"kbm"` + live bound keycap labels when
/// KB+M is the active input source (#515).
pub fn publish_prompt_with_kbm(
    slot0: Option<Family>,
    kbm_active: bool,
    bindings: &boxon_core::key_bindings::Bindings,
) {
    static PUBLISHER: Mutex<PromptPublisher> = Mutex::new(PromptPublisher { last: None });
    static FILE: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
        boxon_core::env::var_os("BOXON_PROMPT_STYLE_FILE")
            .filter(|p| !p.is_empty())
            .map(|p| host_path(&p))
    });
    let mut publisher = PUBLISHER.lock().unwrap_or_else(PoisonError::into_inner);
    publisher.update_with_kbm(settings().prompt_style, slot0, kbm_active, bindings, |text| {
        if let Some(path) = FILE.as_deref()
            && let Err(error) = write_atomic(path, text)
        {
            tracing::warn!(path = %path.display(), %error, "prompt style file");
        }
    });
}

#[cfg(test)]
mod tests {
    use boxon_core::controller::Control;
    use boxon_core::controller::sdl::{Bus, Guid, Ids};

    use super::*;

    #[test]
    fn xinput_keeps_its_slots_and_hid_pads_fill_the_rest_in_order() {
        // No XInput: HID pads take slots 0, 1, ...
        let none = [false; 4];
        assert_eq!(hid_pad_for_slot(0, &none, &[2, 0]), Some(2));
        assert_eq!(hid_pad_for_slot(1, &none, &[2, 0]), Some(0));
        assert_eq!(hid_pad_for_slot(2, &none, &[2, 0]), None);
        // XInput in slot 0: the first HID pad plays slot 1 (as #222 kept a
        // DualSense out of an occupied slot 0).
        let x0 = [true, false, false, false];
        assert_eq!(hid_pad_for_slot(0, &x0, &[3]), None);
        assert_eq!(hid_pad_for_slot(1, &x0, &[3]), Some(3));
        let gaps = [false, true, false, true];
        assert_eq!(hid_pad_for_slot(2, &gaps, &[0, 1]), Some(1));
        assert_eq!(hid_pad_for_slot(3, &gaps, &[0, 1]), None);
    }

    /// Finding #5 of the #284 review: a DualSense Steam Input wraps (its
    /// virtual pad in XInput slot 0) is not read over HID as well; without
    /// Steam's list it is, and XInput twins and non-pads stay skipped.
    #[test]
    fn a_pad_steam_input_presents_is_not_read_twice() {
        let dualsense = HidRecord {
            vendor: 0x054c,
            product: 0x0ce6,
            usage_page: 1,
            usage: 5,
            ..HidRecord::default()
        };
        let steam = SteamIgnore::parse("0x054c/0x0ce6");
        let steam_slot = [boxon_core::controller::host::STEAM_VIRTUAL_PAD];
        let skip = hid_skip(&dualsense, Family::DualSense, &steam_slot, &steam);
        assert_eq!(skip, Some(HidSkip::SteamInput));
        assert!(HidSkip::SteamInput.reason().contains("Steam Input"));
        assert_eq!(
            hid_skip(
                &dualsense,
                Family::DualSense,
                &steam_slot,
                &SteamIgnore::default()
            ),
            None,
            "a pad Steam does not list is read"
        );
        assert_eq!(
            hid_skip(
                &dualsense,
                Family::DualSense,
                &[(0x054c, 0x0ce6)],
                &SteamIgnore::default()
            ),
            Some(HidSkip::XInputTwin)
        );
        let keyboard = HidRecord {
            usage: 6,
            ..dualsense.clone()
        };
        assert_eq!(
            hid_skip(&keyboard, Family::DualSense, &[], &steam),
            Some(HidSkip::NotAPad)
        );
        let xbox = HidRecord {
            vendor: 0x045e,
            product: 0x0b13,
            ..dualsense
        };
        assert_eq!(
            hid_skip(&xbox, Family::XboxSeries, &[], &SteamIgnore::default()),
            Some(HidSkip::NotReadOverHid)
        );
    }

    #[test]
    fn player_leds_follow_the_slot_or_stay_off() {
        assert_eq!(player_for_slot(PlayerLeds::Slot, 0), 1);
        assert_eq!(player_for_slot(PlayerLeds::Slot, 3), 4);
        assert_eq!(player_for_slot(PlayerLeds::Slot, 4), 0);
        assert_eq!(player_for_slot(PlayerLeds::Off, 0), 0);
    }

    #[test]
    fn a_user_file_overrides_built_in_lines_and_reports_bad_ones() {
        let file = "030000004c050000c405000000000000,Mine,a:b2,platform:Windows\n\
                    junk\n\
                    030000004c050000c405000000000000,Linux,a:b0,platform:Linux\n";
        let (db, notes) = load_database(Some(Path::new("/pads.txt")), |_| Ok(file.to_owned()));
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert!(notes[0].contains(":2:"), "{notes:?}");
        let guid = Guid::from_ids(Ids {
            bus: Bus::Usb,
            vendor: 0x054c,
            product: 0x05c4,
            version: 0,
        });
        assert_eq!(db.lookup(guid).unwrap().name, "Mine");
        assert_eq!(db.len(), built_in().len(), "replaced, not added");

        let (db, notes) = load_database(Some(Path::new("/missing")), |_| {
            Err(std::io::Error::from(std::io::ErrorKind::NotFound))
        });
        assert_eq!((db.len(), notes.len()), (built_in().len(), 1));
        assert_eq!(load_database(None, |_| unreachable!()).0, built_in());
    }

    #[test]
    fn prompt_style_is_published_on_change_only() {
        let mut publisher = PromptPublisher::default();
        let mut written = Vec::new();
        for slot0 in [
            None,
            None,
            Some(Family::DualSense),
            Some(Family::DualSense),
            Some(Family::SwitchPro),
            None,
        ] {
            publisher.update(PromptStyle::Auto, slot0, |t| written.push(t.to_owned()));
        }
        assert_eq!(
            written,
            [
                "style=xbox\npreference=auto\nslot0=none\n",
                "style=playstation\npreference=auto\nslot0=dualsense\n",
                "style=nintendo\npreference=auto\nslot0=switch_pro\n",
                "style=xbox\npreference=auto\nslot0=none\n",
            ]
        );
        let mut manual = PromptPublisher::default();
        let mut text = String::new();
        manual.update(PromptStyle::PlayStation, Some(Family::XboxSeries), |t| {
            text = t.to_owned()
        });
        assert_eq!(
            text,
            "style=playstation\npreference=playstation\nslot0=xbox_series\n"
        );
    }

    #[test]
    fn the_prompt_file_is_replaced_whole() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prompt-style");
        write_atomic(&path, "style=xbox\n").unwrap();
        write_atomic(&path, "style=nintendo\n").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "style=nintendo\n");
        assert!(!path.with_extension("tmp").exists());
    }

    /// Settings from the environment reach the per-family mapper.
    #[test]
    fn settings_from_vars_drive_the_mapper() {
        let (s, notes) = ControllerSettings::from_vars(|k| match k {
            "BOXON_PAD_REMAP" => Some("dualshock4:touchpad=a".to_owned()),
            "BOXON_PAD_NINTENDO_LABELS" => Some("1".to_owned()),
            _ => None,
        });
        assert!(notes.is_empty());
        let mut pad = boxon_core::controller::LogicalPad::default();
        pad.press(Control::Touchpad);
        let out = s.mapper(Family::DualShock4).apply(pad, &PadCal::default());
        assert!(out.holds(boxon_core::key_bindings::Action::A));
        assert!(s.mapper(Family::SwitchPro).swap_labels);
    }

    #[test]
    fn prompt_publisher_emits_kbm_keycaps_and_flips_back_to_gamepad_515() {
        let qwerty = boxon_core::key_bindings::Bindings::defaults(
            boxon_core::key_bindings::Layout::Qwerty,
        );
        let azerty = boxon_core::key_bindings::Bindings::defaults(
            boxon_core::key_bindings::Layout::Azerty,
        );

        let mut pub_state = PromptPublisher::default();
        let mut out = String::new();
        pub_state.update_with_kbm(PromptStyle::Auto, None, true, &qwerty, |t| {
            out = t.to_owned();
        });
        assert!(out.contains("style=kbm\n"), "got:\n{out}");
        assert!(out.contains("slot0=kbm\n"), "got:\n{out}");
        assert!(out.contains("A=Space\n"), "got:\n{out}");
        assert!(out.contains("RT=LMB\n"), "got:\n{out}");
        assert!(out.contains("LT=RMB\n"), "got:\n{out}");
        assert!(out.contains("Move=W/A/S/D\n"), "got:\n{out}");
        assert!(out.contains("Look=Mouse\n"), "got:\n{out}");

        // Switching to a physical DualSense flips immediately back to playstation prompts.
        out.clear();
        pub_state.update_with_kbm(
            PromptStyle::Auto,
            Some(Family::DualSense),
            false,
            &qwerty,
            |t| {
                out = t.to_owned();
            },
        );
        assert_eq!(out, "style=playstation\npreference=auto\nslot0=dualsense\n");

        // AZERTY bindings reflect Z/Q/S/D movement labels cleanly.
        let az_text = prompt_text_kbm(PromptStyle::Auto, &azerty);
        assert!(az_text.contains("Move=Z/Q/S/D\n"), "got:\n{az_text}");
    }
}

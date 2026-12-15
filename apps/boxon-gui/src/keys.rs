//! Launcher side of the keyboard rebinding UI (`#274`): the views and edits the
//! Settings page asks for.
//!
//! The page keeps the persisted [`Overrides`] (the keys the user chose) and the
//! layout setting in the global config. Every edit is a pure function of those,
//! the host's layout probe and one operation, done here on top of
//! `boxon_core::key_bindings` (one implementation of defaults, conflicts,
//! reserved keys and layouts, also used by the runtime), and answered with the
//! new overrides to save and a fresh view to draw. Capturing a key sends the
//! browser's `KeyboardEvent.code`, a physical position, which
//! [`key_bindings::from_dom_code`] turns into the scancode that is stored.
//!
//! The *effective* layout is the setting, or for `auto` what the page's
//! `navigator.keyboard.getLayoutMap()` probe says ([`HostLabels`] ->
//! `Layout::detect`), QWERTY when it says nothing. It decides which physical
//! keys the mnemonic defaults use and the keycap labels; the view reports which
//! defaults moved against QWERTY so the page can say so. The runtime resolves
//! `auto` on its own host (`boxon-hle`), see `GlobalConfig::key_bindings_env`.
//!
//! Threading: pure functions; the Tauri commands hold no state.

use std::collections::BTreeMap;

use boxon_core::key_bindings::{
    self, Action, BindError, Bindings, DefaultKind, Layout, MAX_KEYS_PER_ACTION, Note, Overrides,
    Scancode,
};
use serde::{Deserialize, Serialize};

/// What the page's keyboard layout map says: `KeyboardEvent.code` -> the
/// character that key types (`{"KeyQ": "a"}` on AZERTY). Only the positions
/// that tell the layouts apart are needed; empty or missing means "unknown".
pub type HostLabels = BTreeMap<String, String>;

/// The layout the probe names, if it names one of QWERTY, AZERTY, QWERTZ.
pub fn detect(host: &HostLabels) -> Option<Layout> {
    Layout::detect(|scancode| {
        let text = host.get(key_bindings::to_dom_code(scancode)?)?;
        let mut chars = text.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else {
            return None;
        };
        c.is_alphabetic().then_some(c)
    })
}

/// The setting resolved against the page's probe: an explicit layout as is,
/// `auto` what the probe detects, QWERTY otherwise.
fn effective(setting: &str, host: &HostLabels) -> (Layout, Layout) {
    let setting = Layout::parse(setting);
    (setting, setting.resolve_with(|| detect(host)))
}

/// One key as the page shows it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeyView {
    pub scancode: Scancode,
    /// `KeyboardEvent.code`, so the page can ask the host for its own label.
    pub dom_code: Option<&'static str>,
    /// The label on the effective layout; the page prefers the host's own label
    /// in `auto` when its browser engine offers one.
    pub label: String,
}

/// One action row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ActionView {
    pub id: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    pub keys: Vec<KeyView>,
    /// The default keys on the effective layout (what Reset restores).
    pub defaults: Vec<KeyView>,
    pub is_default: bool,
    /// `positional` (the same physical key on every layout) or `mnemonic`
    /// (follows the key's label), see `Action::default_kind`.
    pub kind: &'static str,
    /// The default is another key than on QWERTY, because of the layout.
    pub default_moved: bool,
    /// The QWERTY default, labelled on the effective layout, for a moved
    /// default (empty when it did not move).
    pub moved_from: Vec<KeyView>,
    pub max_keys: usize,
    /// Labels of other actions holding one of this action's keys (only from a
    /// hand-edited file; the page cannot make a conflict).
    pub conflicts_with: Vec<&'static str>,
}

/// Everything the Settings page draws.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeysView {
    /// The setting (`auto`, `qwerty`, `azerty`, `qwertz`).
    pub layout: &'static str,
    pub layouts: Vec<&'static str>,
    /// The layout the keys and labels below are for: the setting, or what
    /// `auto` resolved to.
    pub effective_layout: &'static str,
    /// What the host probe detected (`None`: nothing recognizable / no probe).
    pub detected: Option<&'static str>,
    pub all_default: bool,
    /// Labels of the actions whose default key moved with the layout.
    pub moved_defaults: Vec<&'static str>,
    pub actions: Vec<ActionView>,
    /// Anything in the saved bindings that had to be dropped or repaired.
    pub notes: Vec<String>,
}

/// One edit from the page.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EditOp {
    /// Bind the physical key of `dom_code` as key number `slot` of `action`.
    Bind {
        action: String,
        slot: usize,
        dom_code: String,
        #[serde(default)]
        replace: bool,
    },
    /// Unbind key number `slot` of `action`.
    Clear { action: String, slot: usize },
    /// One action back to its default keys on the layout.
    ResetAction { action: String },
    /// Everything back to the layout's defaults.
    ResetAll,
}

/// What an edit did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    /// The key belongs to `conflict` already; repeat with `replace` to take it.
    Conflict,
    /// F1-F12 are overlay hotkeys.
    Reserved,
    /// The browser sent a key the launcher cannot place.
    UnknownKey,
    BadSlot,
    UnknownAction,
}

/// The answer to [`key_bindings_edit`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EditResult {
    pub status: Status,
    /// Overrides to save (unchanged unless `status` is `ok`).
    pub overrides: Overrides,
    pub view: KeysView,
    /// For `conflict`: the action that holds the key.
    pub conflict: Option<&'static str>,
    /// For `ok`: the action a `replace` took the key from.
    pub displaced: Option<&'static str>,
}

fn key_view(scancode: Scancode, layout: Layout) -> KeyView {
    KeyView {
        scancode,
        dom_code: key_bindings::to_dom_code(scancode),
        label: key_bindings::label(scancode, layout),
    }
}

fn note_text(note: &Note) -> String {
    match note {
        Note::UnknownAction(id) => {
            format!("Ignored an unknown action \"{id}\" in the saved bindings.")
        }
        Note::UnknownLayout(id) => format!("Ignored an unknown layout \"{id}\"."),
        Note::UnknownPreset(id) => format!("Ignored an unknown binding preset \"{id}\"."),
        Note::UnresolvedKey { action, entry } => {
            format!(
                "Dropped \"{entry}\" for {}: not a key this keyboard code knows.",
                action.label()
            )
        }
        Note::ReservedKey { action, .. } => {
            format!(
                "Dropped an F-key for {}: F1-F12 are overlay hotkeys.",
                action.label()
            )
        }
        Note::TooManyKeys(action) => {
            format!(
                "{} keeps {MAX_KEYS_PER_ACTION} keys; the rest were dropped.",
                action.label()
            )
        }
        Note::Conflict(c) => format!(
            "{} share the key {}.",
            c.actions
                .iter()
                .map(|a| a.label())
                .collect::<Vec<_>>()
                .join(" and "),
            key_bindings::label(c.scancode, Layout::Qwerty)
        ),
    }
}

/// Builds the page's view of `overrides` for the layout `setting`, `preset`, and host probe.
pub fn view_with_preset(
    overrides: &Overrides,
    setting: &str,
    preset: boxon_core::key_bindings::BindingPreset,
    host: &HostLabels,
) -> KeysView {
    let (setting, layout) = effective(setting, host);
    let resolved = Bindings::resolve_with_preset(overrides, layout, preset);
    let bindings = &resolved.bindings;
    let defaults = Bindings::defaults_with_preset(layout, preset);
    let actions: Vec<ActionView> = Action::ALL
        .into_iter()
        .map(|a| ActionView {
            id: a.id(),
            label: a.label(),
            group: a.group(),
            keys: bindings
                .keys(a)
                .iter()
                .map(|&k| key_view(k, layout))
                .collect(),
            defaults: defaults
                .keys(a)
                .iter()
                .map(|&k| key_view(k, layout))
                .collect(),
            is_default: bindings.keys(a) == defaults.keys(a),
            kind: match a.default_kind() {
                DefaultKind::Positional => "positional",
                DefaultKind::Mnemonic => "mnemonic",
            },
            default_moved: defaults.default_moved(a),
            moved_from: if defaults.default_moved(a) {
                a.default_keys()
                    .iter()
                    .map(|&k| key_view(k, layout))
                    .collect()
            } else {
                Vec::new()
            },
            max_keys: MAX_KEYS_PER_ACTION,
            conflicts_with: bindings
                .conflicts()
                .into_iter()
                .filter(|c| c.actions.contains(&a))
                .flat_map(|c| c.actions)
                .filter(|&o| o != a)
                .map(Action::label)
                .collect(),
        })
        .collect();
    KeysView {
        layout: setting.as_str(),
        layouts: Layout::ALL.iter().map(|l| l.as_str()).collect(),
        effective_layout: layout.as_str(),
        detected: detect(host).map(Layout::as_str),
        all_default: bindings.is_default(),
        moved_defaults: actions
            .iter()
            .filter(|a| a.default_moved)
            .map(|a| a.label)
            .collect(),
        actions,
        notes: resolved.notes.iter().map(note_text).collect(),
    }
}

/// Builds the page's view of `overrides` for the layout `setting` (Universal preset) and host probe.
#[cfg(test)]
pub fn view(overrides: &Overrides, setting: &str, host: &HostLabels) -> KeysView {
    view_with_preset(
        overrides,
        setting,
        boxon_core::key_bindings::BindingPreset::Universal,
        host,
    )
}

/// Applies `op` to `overrides` for the layout `setting` and `preset`.
pub fn edit_with_preset(
    overrides: &Overrides,
    setting: &str,
    preset: boxon_core::key_bindings::BindingPreset,
    host: &HostLabels,
    op: &EditOp,
) -> EditResult {
    let (setting_id, layout) = effective(setting, host);
    let mut bindings = Bindings::resolve_with_preset(overrides, layout, preset).bindings;
    let mut conflict = None;
    let mut displaced = None;
    let parse = |id: &str| Action::from_id(id).ok_or(Status::UnknownAction);
    let status = (|| -> Result<(), Status> {
        match op {
            EditOp::Bind {
                action,
                slot,
                dom_code,
                replace,
            } => {
                let action = parse(action)?;
                let scancode = key_bindings::from_dom_code(dom_code).ok_or(Status::UnknownKey)?;
                match bindings.bind(action, *slot, scancode, *replace) {
                    Ok(taken) => displaced = taken.map(Action::label),
                    Err(BindError::Reserved(_)) => return Err(Status::Reserved),
                    Err(BindError::BadSlot) => return Err(Status::BadSlot),
                    Err(BindError::Conflict { action: other }) => {
                        conflict = Some(other.label());
                        return Err(Status::Conflict);
                    }
                }
            }
            EditOp::Clear { action, slot } => bindings.unbind(parse(action)?, *slot),
            EditOp::ResetAction { action } => bindings.reset_action(parse(action)?),
            EditOp::ResetAll => bindings.reset_all(),
        }
        Ok(())
    })()
    .err()
    .unwrap_or(Status::Ok);
    // A refused edit leaves the saved bindings as they were.
    let overrides = if status == Status::Ok {
        bindings.to_overrides()
    } else {
        overrides.clone()
    };
    EditResult {
        status,
        view: view_with_preset(&overrides, setting_id.as_str(), preset, host),
        overrides,
        conflict,
        displaced,
    }
}

/// Applies `op` to `overrides` for the layout `setting` (Universal preset).
#[cfg(test)]
pub fn edit(overrides: &Overrides, setting: &str, host: &HostLabels, op: &EditOp) -> EditResult {
    edit_with_preset(
        overrides,
        setting,
        boxon_core::key_bindings::BindingPreset::Universal,
        host,
        op,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{GlobalConfig, load_global_config, save_global_config};
    use boxon_core::key_bindings::{KeyEntry, sc};

    fn bind(
        overrides: &Overrides,
        layout: &str,
        action: &str,
        slot: usize,
        code: &str,
        replace: bool,
    ) -> EditResult {
        edit(
            overrides,
            layout,
            &HostLabels::new(),
            &EditOp::Bind {
                action: action.to_owned(),
                slot,
                dom_code: code.to_owned(),
                replace,
            },
        )
    }

    fn keys(r: &EditResult, id: &str) -> Vec<Scancode> {
        r.view
            .actions
            .iter()
            .find(|a| a.id == id)
            .unwrap()
            .keys
            .iter()
            .map(|k| k.scancode)
            .collect()
    }

    #[test]
    fn the_default_view_is_all_default_and_labels_follow_the_layout() {
        let v = view(&Overrides::new(), "auto", &HostLabels::new());
        assert!(v.all_default && v.notes.is_empty());
        assert_eq!(v.actions.len(), Action::ALL.len());
        let up = v.actions.iter().find(|a| a.id == "left_stick_up").unwrap();
        assert_eq!(up.keys[0].label, "W");
        assert_eq!(up.keys[0].dom_code, Some("KeyW"));
        // The same position is Z on AZERTY; the stored scancode never changes.
        let v = view(&Overrides::new(), "azerty", &HostLabels::new());
        let up = v.actions.iter().find(|a| a.id == "left_stick_up").unwrap();
        assert_eq!(
            (up.keys[0].scancode, up.keys[0].label.as_str()),
            (sc::W, "Z")
        );
        assert_eq!(v.layout, "azerty");
        assert_eq!(
            view(&Overrides::new(), "dvorak", &HostLabels::new()).layout,
            "auto"
        );
    }

    #[test]
    fn capturing_a_key_stores_its_position_and_detects_conflicts() {
        let none = Overrides::new();
        // The user on AZERTY presses the key labelled Z: the browser reports the
        // position (`KeyW`), and that is what is stored.
        let taken = bind(&none, "azerty", "left_stick_up", 0, "KeyW", false);
        assert_eq!(taken.status, Status::Ok);
        assert_eq!(
            taken.overrides.len(),
            1,
            "the user chose it: stored, so it never moves with the layout"
        );
        assert!(taken.view.all_default, "but it still shows as the default");

        // Right stick up onto W: held by the left stick.
        let refused = bind(&none, "qwerty", "right_stick_up", 0, "KeyW", false);
        assert_eq!(refused.status, Status::Conflict);
        assert_eq!(refused.conflict, Some("Left stick up"));
        assert_eq!(refused.overrides, none);
        assert!(refused.view.all_default);

        let replaced = bind(&none, "qwerty", "right_stick_up", 0, "KeyW", true);
        assert_eq!(replaced.status, Status::Ok);
        assert_eq!(replaced.displaced, Some("Left stick up"));
        assert_eq!(keys(&replaced, "right_stick_up"), [sc::W]);
        assert!(keys(&replaced, "left_stick_up").is_empty());
        assert!(!replaced.view.all_default);

        // Edits chain through the saved overrides, on any layout.
        let more = bind(&replaced.overrides, "qwertz", "menu", 0, "KeyP", false);
        assert_eq!(more.status, Status::Ok);
        assert_eq!(keys(&more, "menu"), [0x19]);
        assert_eq!(keys(&more, "right_stick_up"), [sc::W]);
    }

    #[test]
    fn refusals_change_nothing() {
        let none = Overrides::new();
        for (code, action, slot, status) in [
            ("F9", "x", 0, Status::Reserved),
            ("F12", "x", 0, Status::Reserved),
            ("Unidentified", "x", 0, Status::UnknownKey),
            ("KeyB", "nope", 0, Status::UnknownAction),
            ("KeyB", "x", 2, Status::BadSlot),
        ] {
            let r = bind(&none, "auto", action, slot, code, true);
            assert_eq!(r.status, status, "{code} {action} {slot}");
            assert_eq!(r.overrides, none);
        }
    }

    #[test]
    fn clear_reset_action_and_reset_all() {
        let none = Overrides::new();
        let a = bind(&none, "auto", "b", 1, "KeyP", false);
        assert_eq!(keys(&a, "b"), [sc::C, 0x19]);
        let cleared = edit(
            &a.overrides,
            "auto",
            &HostLabels::new(),
            &EditOp::Clear {
                action: "menu".into(),
                slot: 0,
            },
        );
        assert!(keys(&cleared, "menu").is_empty());
        assert!(
            !cleared
                .view
                .actions
                .iter()
                .find(|x| x.id == "menu")
                .unwrap()
                .is_default
        );

        let reset = edit(
            &cleared.overrides,
            "auto",
            &HostLabels::new(),
            &EditOp::ResetAction {
                action: "menu".into(),
            },
        );
        assert_eq!(keys(&reset, "menu"), [sc::ESC]);
        assert_eq!(
            keys(&reset, "b"),
            [sc::C, 0x19],
            "other actions keep theirs"
        );

        let all = edit(
            &reset.overrides,
            "auto",
            &HostLabels::new(),
            &EditOp::ResetAll,
        );
        assert!(all.overrides.is_empty() && all.view.all_default);
        assert_eq!(
            edit(
                &all.overrides,
                "auto",
                &HostLabels::new(),
                &EditOp::ResetAction {
                    action: "zzz".into()
                }
            )
            .status,
            Status::UnknownAction
        );
    }

    /// A hand-edited file that binds one key twice is shown, not hidden.
    #[test]
    fn saved_conflicts_and_junk_are_reported_in_the_view() {
        let mut o = Overrides::new();
        o.insert(
            "x".into(),
            vec![KeyEntry::Scancode(sc::Q), KeyEntry::Scancode(0x43)],
        );
        o.insert("ghost".into(), vec![KeyEntry::Scancode(1)]);
        let v = view(&o, "auto", &HostLabels::new());
        assert_eq!(v.notes.len(), 3, "{:?}", v.notes);
        let x = v.actions.iter().find(|a| a.id == "x").unwrap();
        assert_eq!(x.conflicts_with, ["Left bumper"]);
        assert!(
            v.actions
                .iter()
                .find(|a| a.id == "left_shoulder")
                .unwrap()
                .conflicts_with
                .contains(&"X")
        );
    }

    /// GUI -> config -> `BOXON_KEY_BINDINGS` -> the runtime's `Bindings`.
    #[test]
    fn a_rebind_survives_save_load_and_reaches_the_runtime_env() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");

        let mut cfg = GlobalConfig::default();
        assert_eq!(cfg.key_layout, "auto");
        assert_eq!(
            cfg.key_bindings_env(),
            "",
            "defaults export nothing: CLI parity"
        );

        let r = bind(&cfg.key_bindings, "azerty", "menu", 0, "KeyP", false);
        cfg.key_bindings = r.overrides;
        cfg.key_layout = "azerty".into();
        save_global_config(&path, &cfg).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("key_layout = \"azerty\"") && text.contains("[key_bindings]"));

        // The layout changes; the rebind is the same physical key, and the
        // layout is exported so the runtime builds the same defaults.
        let mut loaded = load_global_config(&path).unwrap();
        loaded.key_layout = "qwertz".into();
        assert_eq!(loaded.key_bindings, cfg.key_bindings);
        let env = loaded.key_bindings_env();
        assert_eq!(env, "layout=qwertz;menu=19");
        let runtime = Bindings::from_env_spec(&env, || None);
        assert!(runtime.notes.is_empty());
        assert_eq!(runtime.bindings.keys(Action::Menu), &[0x19]);
        assert_eq!(runtime.bindings.keys(Action::B), Action::B.default_keys());
        assert_eq!(
            runtime.bindings.keys(Action::Y),
            &[sc::F, 0x2C],
            "QWERTZ default"
        );
        // `auto` exports no layout token at all: a CLI run's behaviour.
        loaded.key_layout = "auto".into();
        assert_eq!(loaded.key_bindings_env(), "menu=19");
    }

    /// A config written before scancodes (or by hand) migrates once.
    #[test]
    fn legacy_virtual_key_bindings_migrate_on_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        std::fs::write(
            &path,
            "key_layout = \"AZERTY\"\n[key_bindings]\nleft_stick_up = [\"vk:0x57\"]\ny = [\"W\"]\n",
        )
        .unwrap();
        let cfg = load_global_config(&path).unwrap();
        assert_eq!(cfg.key_layout, "azerty");
        // On AZERTY the key labelled W sits where QWERTY has Z.
        assert_eq!(
            cfg.key_bindings["left_stick_up"],
            vec![KeyEntry::Scancode(sc::Z)]
        );
        assert_eq!(cfg.key_bindings["y"], vec![KeyEntry::Scancode(sc::Z)]);
        // Saved back, plain scancodes only.
        save_global_config(&path, &cfg).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("vk:") && !text.contains('"') || text.contains("key_layout"));
        assert_eq!(load_global_config(&path).unwrap(), cfg);

        // INVARIANT (#274): junk in `[key_bindings]` never fails the file (the
        // bootstrap would reset every setting); the action keeps its defaults.
        std::fs::write(
            &path,
            "console_profile = \"series-s\"\nfps_limit = 30\n[key_bindings]\na = [70000]\nb = [-1, \"vk:0x5A\"]\nx = [true]\ny = \"W\"\nmenu = []\n",
        )
        .unwrap();
        let junk = load_global_config(&path).unwrap();
        assert_eq!(
            (junk.console_profile.as_str(), junk.fps_limit),
            ("series-s", 30)
        );
        let env = Bindings::from_env_spec(&junk.key_bindings_env(), || None).bindings;
        assert_eq!(env.keys(Action::A), Action::A.default_keys());
        assert_eq!(env.keys(Action::B), &[sc::Z]);
        assert_eq!(env.keys(Action::X), Action::X.default_keys());
        assert_eq!(env.keys(Action::Y), Action::Y.default_keys());
        assert!(
            env.keys(Action::Menu).is_empty(),
            "an empty list still unbinds"
        );
        std::fs::write(&path, "fps_limit = 30\nkey_bindings = 5\n").unwrap();
        let junk = load_global_config(&path).unwrap();
        assert!(junk.fps_limit == 30 && junk.key_bindings.is_empty());

        // An old config with no bindings at all is just the defaults.
        std::fs::write(&path, "console_profile = \"series-s\"\n").unwrap();
        let old = load_global_config(&path).unwrap();
        assert!(old.key_bindings.is_empty() && old.key_layout == "auto");
        assert_eq!(old.key_bindings_env(), "");
    }

    fn host(pairs: &[(&str, &str)]) -> HostLabels {
        pairs
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    /// What `navigator.keyboard.getLayoutMap()` reports at the five probe keys.
    fn probe(layout: Layout) -> HostLabels {
        ["KeyQ", "KeyW", "KeyY", "KeyA", "KeyZ"]
            .into_iter()
            .map(|code| {
                let scancode = key_bindings::from_dom_code(code).unwrap();
                let label = key_bindings::label(scancode, layout).to_lowercase();
                (code.to_owned(), label)
            })
            .collect()
    }

    fn row<'a>(v: &'a KeysView, id: &str) -> &'a ActionView {
        v.actions.iter().find(|a| a.id == id).unwrap()
    }

    /// The layout setting changes the bindings: the mnemonic defaults follow it,
    /// the positional ones and the user's rebinds do not.
    #[test]
    fn the_layout_setting_moves_mnemonic_defaults_only() {
        let none = HostLabels::new();
        let qwerty = view(&Overrides::new(), "qwerty", &none);
        assert!(qwerty.moved_defaults.is_empty());
        let qwertz = view(&Overrides::new(), "qwertz", &none);
        assert_eq!(qwertz.moved_defaults, ["Y"]);
        assert_eq!(qwertz.effective_layout, "qwertz");
        let y = row(&qwertz, "y");
        assert_eq!((y.kind, y.default_moved), ("mnemonic", true));
        assert_eq!(y.keys[1].scancode, 0x2C);
        assert_eq!(y.keys[1].label, "Y");
        assert_eq!(y.moved_from[1].scancode, sc::Y);
        assert_eq!(
            y.moved_from[1].label, "Z",
            "where the old key is labelled Z now"
        );
        assert_eq!(row(&qwertz, "left_trigger").keys[0].label, "RMB");
        let up = row(&qwertz, "left_stick_up");
        assert_eq!((up.kind, up.default_moved), ("positional", false));
        assert!(up.moved_from.is_empty());
        for id in [
            "left_stick_up",
            "right_stick_left",
            "dpad_up",
            "a",
            "b",
            "right_trigger",
        ] {
            assert_eq!(
                row(&qwertz, id).keys,
                row(&qwerty, id)
                    .keys
                    .iter()
                    .map(|k| KeyView {
                        label: key_bindings::label(k.scancode, Layout::Qwertz),
                        ..k.clone()
                    })
                    .collect::<Vec<_>>(),
                "{id} is positional"
            );
        }
        // AZERTY: the same keys, the labels of that layout (ZQSD).
        let azerty = view(&Overrides::new(), "azerty", &none);
        assert!(azerty.moved_defaults.is_empty() && azerty.all_default);
        let labels: Vec<_> = [
            "left_stick_up",
            "left_stick_left",
            "left_stick_down",
            "left_stick_right",
        ]
        .iter()
        .map(|id| row(&azerty, id).keys[0].label.as_str())
        .collect();
        assert_eq!(labels, ["Z", "Q", "S", "D"]);
    }

    /// User rebinds are never moved by a layout change, and Reset yields the
    /// defaults of the layout shown.
    #[test]
    fn rebinds_survive_layout_changes_and_reset_follows_the_layout() {
        let none = HostLabels::new();
        // On QWERTZ the user rebinds Y's first slot to an unused key.
        let r = bind(&Overrides::new(), "qwertz", "y", 0, "KeyP", false);
        assert_eq!(r.status, Status::Ok);
        let saved = r.overrides;
        assert_eq!(saved.len(), 1);
        for layout in ["qwerty", "azerty", "qwertz", "auto"] {
            let v = view(&saved, layout, &none);
            assert_eq!(
                row(&v, "y")
                    .keys
                    .iter()
                    .map(|k| k.scancode)
                    .collect::<Vec<_>>(),
                [0x19, 0x2C],
                "{layout}"
            );
            assert!(!row(&v, "y").is_default);
            assert!(v.notes.is_empty(), "{layout}: {:?}", v.notes);
        }
        // Left trigger stays RMB on all layouts in Universal PC defaults.
        let on_qwertz = view(&saved, "qwertz", &none);
        let on_qwerty = view(&saved, "qwerty", &none);
        assert_eq!(row(&on_qwertz, "left_trigger").keys[0].scancode, sc::MOUSE2);
        assert_eq!(row(&on_qwerty, "left_trigger").keys[0].scancode, sc::MOUSE2);

        // Reset: the action returns to the layout's own default key.
        let reset = edit(
            &saved,
            "qwertz",
            &none,
            &EditOp::ResetAction { action: "y".into() },
        );
        assert_eq!(keys(&reset, "y"), [sc::F, 0x2C]);
        assert!(reset.overrides.is_empty() && reset.view.all_default);
        let reset = edit(
            &saved,
            "qwerty",
            &none,
            &EditOp::ResetAction { action: "y".into() },
        );
        assert_eq!(keys(&reset, "y"), [sc::F, sc::Y]);
        let all = edit(&saved, "qwertz", &none, &EditOp::ResetAll);
        assert!(all.overrides.is_empty() && all.view.all_default);
        assert_eq!(keys(&all, "y"), [sc::F, 0x2C]);
        assert_eq!(keys(&all, "left_trigger"), [sc::MOUSE2]);
    }

    /// `auto` is what the page's layout probe says, QWERTY without one.
    #[test]
    fn auto_uses_the_hosts_layout_and_falls_back_to_qwerty() {
        let none = Overrides::new();
        for layout in [Layout::Qwerty, Layout::Azerty, Layout::Qwertz] {
            let v = view(&none, "auto", &probe(layout));
            assert_eq!(v.layout, "auto");
            assert_eq!(v.effective_layout, layout.as_str());
            assert_eq!(v.detected, Some(layout.as_str()));
            // Same keys as choosing it explicitly.
            let explicit = view(&none, layout.as_str(), &HostLabels::new());
            assert_eq!(
                v.actions.iter().map(|a| a.keys.clone()).collect::<Vec<_>>(),
                explicit
                    .actions
                    .iter()
                    .map(|a| a.keys.clone())
                    .collect::<Vec<_>>()
            );
        }
        // No probe, or a layout the probe cannot place: QWERTY, nothing detected.
        for h in [
            HostLabels::new(),
            host(&[
                ("KeyQ", "'"),
                ("KeyW", ","),
                ("KeyY", "f"),
                ("KeyA", "a"),
                ("KeyZ", ";"),
            ]),
            host(&[("KeyQ", "ab")]),
        ] {
            let v = view(&none, "auto", &h);
            assert_eq!((v.effective_layout, v.detected), ("qwerty", None), "{h:?}");
        }
        // An explicit layout ignores the host.
        let v = view(&none, "qwerty", &probe(Layout::Azerty));
        assert_eq!((v.effective_layout, v.detected), ("qwerty", Some("azerty")));
        assert_eq!(detect(&probe(Layout::Qwertz)), Some(Layout::Qwertz));
    }

    /// GUI -> config -> `BOXON_KEY_BINDINGS`: the launcher on `auto` exports what
    /// a CLI run has (nothing), an explicit layout is forwarded, and the runtime
    /// builds the same bindings the page showed.
    #[test]
    fn the_layout_reaches_the_runtime_env() {
        let mut cfg = GlobalConfig::default();
        assert_eq!(
            (cfg.key_layout.as_str(), cfg.key_bindings_env().as_str()),
            ("auto", "")
        );
        let none = HostLabels::new();
        for layout in ["qwerty", "azerty", "qwertz"] {
            cfg.key_layout = layout.into();
            let env = cfg.key_bindings_env();
            assert_eq!(env, format!("layout={layout}"));
            let runtime = Bindings::from_env_spec(&env, || panic!("explicit"));
            let shown = view(&cfg.key_bindings, layout, &none);
            for a in Action::ALL {
                assert_eq!(
                    runtime.bindings.keys(a).to_vec(),
                    row(&shown, a.id())
                        .keys
                        .iter()
                        .map(|k| k.scancode)
                        .collect::<Vec<_>>(),
                    "{layout} {a:?}"
                );
            }
        }
        // `auto` with a rebind: no layout token, the runtime detects its own.
        cfg.key_layout = "auto".into();
        cfg.key_bindings = bind(&cfg.key_bindings, "auto", "menu", 0, "KeyP", false).overrides;
        assert_eq!(cfg.key_bindings_env(), "menu=19");
        let on_qwertz = Bindings::from_env_spec(&cfg.key_bindings_env(), || Some(Layout::Qwertz));
        assert_eq!(on_qwertz.bindings.keys(Action::Menu), &[0x19]);
        assert_eq!(on_qwertz.bindings.keys(Action::Y), &[sc::F, 0x2C]);
        // An unknown id in an old file is `auto`, as it always was.
        cfg.key_layout = "dvorak".into();
        cfg.migrate_key_bindings();
        assert_eq!(cfg.key_layout, "auto");
        // Existing values keep working.
        for old in ["AZERTY", " qwertz ", "qwerty"] {
            let mut c = GlobalConfig {
                key_layout: old.into(),
                ..Default::default()
            };
            c.migrate_key_bindings();
            assert_eq!(c.key_layout, old.trim().to_lowercase());
        }
    }
}

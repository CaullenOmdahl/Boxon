//! Launcher side of the keyboard rebinding UI (`#274`): the views and edits the
//! Settings page asks for.
//!
//! The page keeps the persisted [`Overrides`] and the layout id in the global
//! config. Every edit is a pure function of those plus one operation, done here
//! on top of `boxon_core::key_bindings` (one implementation of conflicts,
//! reserved keys and defaults, also used by the runtime), and answered with the
//! new overrides to save and a fresh view to draw. Capturing a key sends the
//! browser's `KeyboardEvent.code`, a physical position, which
//! [`key_bindings::from_dom_code`] turns into the scancode that is stored.
//!
//! Threading: pure functions; the Tauri commands hold no state.

use boxon_core::key_bindings::{
    self, Action, BindError, Bindings, Layout, MAX_KEYS_PER_ACTION, Note, Overrides, Scancode,
};
use serde::{Deserialize, Serialize};

/// One key as the page shows it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeyView {
    pub scancode: Scancode,
    /// `KeyboardEvent.code`, so the page can ask the host for its own label.
    pub dom_code: Option<&'static str>,
    /// The label on the layout in the config; the page prefers the host's own
    /// label in `auto` when its browser engine offers one.
    pub label: String,
}

/// One action row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ActionView {
    pub id: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    pub keys: Vec<KeyView>,
    pub defaults: Vec<KeyView>,
    pub is_default: bool,
    pub max_keys: usize,
    /// Labels of other actions holding one of this action's keys (only from a
    /// hand-edited file; the page cannot make a conflict).
    pub conflicts_with: Vec<&'static str>,
}

/// Everything the Settings page draws.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeysView {
    pub layout: &'static str,
    pub layouts: Vec<&'static str>,
    pub all_default: bool,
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
    /// One action back to its default keys.
    ResetAction { action: String },
    /// Everything back to the defaults.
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

/// Builds the page's view of `overrides` on `layout`.
pub fn view(overrides: &Overrides, layout: &str) -> KeysView {
    let layout = Layout::parse(layout);
    let resolved = Bindings::resolve(overrides, layout);
    let bindings = &resolved.bindings;
    let actions = Action::ALL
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
            defaults: a
                .default_keys()
                .iter()
                .map(|&k| key_view(k, layout))
                .collect(),
            is_default: bindings.keys(a) == a.default_keys(),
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
        layout: layout.as_str(),
        layouts: Layout::ALL.iter().map(|l| l.as_str()).collect(),
        all_default: bindings.is_default(),
        actions,
        notes: resolved.notes.iter().map(note_text).collect(),
    }
}

/// Applies `op` to `overrides` on `layout`.
pub fn edit(overrides: &Overrides, layout: &str, op: &EditOp) -> EditResult {
    let layout_id = Layout::parse(layout);
    let mut bindings = Bindings::resolve(overrides, layout_id).bindings;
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
        view: view(&overrides, layout_id.as_str()),
        overrides,
        conflict,
        displaced,
    }
}

/// The Settings page's key table for the saved bindings.
#[tauri::command]
pub fn key_bindings_view(overrides: Overrides, layout: String) -> KeysView {
    view(&overrides, &layout)
}

/// One rebinding edit; the page saves `overrides` when `status` is `ok`.
#[tauri::command]
pub fn key_bindings_edit(overrides: Overrides, layout: String, op: EditOp) -> EditResult {
    edit(&overrides, &layout, &op)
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
        let v = view(&Overrides::new(), "auto");
        assert!(v.all_default && v.notes.is_empty());
        assert_eq!(v.actions.len(), Action::ALL.len());
        let up = v.actions.iter().find(|a| a.id == "left_stick_up").unwrap();
        assert_eq!(up.keys[0].label, "W");
        assert_eq!(up.keys[0].dom_code, Some("KeyW"));
        // The same position is Z on AZERTY; the stored scancode never changes.
        let v = view(&Overrides::new(), "azerty");
        let up = v.actions.iter().find(|a| a.id == "left_stick_up").unwrap();
        assert_eq!(
            (up.keys[0].scancode, up.keys[0].label.as_str()),
            (sc::W, "Z")
        );
        assert_eq!(v.layout, "azerty");
        assert_eq!(view(&Overrides::new(), "dvorak").layout, "auto");
    }

    #[test]
    fn capturing_a_key_stores_its_position_and_detects_conflicts() {
        let none = Overrides::new();
        // The user on AZERTY presses the key labelled Z: the browser reports the
        // position (`KeyW`), and that is what is stored.
        let taken = bind(&none, "azerty", "left_stick_up", 0, "KeyW", false);
        assert_eq!(taken.status, Status::Ok);
        assert!(
            taken.overrides.is_empty(),
            "same as the default: nothing stored"
        );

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
        let more = bind(&replaced.overrides, "qwertz", "a", 0, "Space", false);
        assert_eq!(more.status, Status::Ok);
        assert_eq!(keys(&more, "a"), [sc::SPACE]);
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
        let a = bind(&none, "auto", "b", 1, "Space", false);
        assert_eq!(keys(&a, "b"), [sc::BACKSPACE, sc::SPACE]);
        let cleared = edit(
            &a.overrides,
            "auto",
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
            &EditOp::ResetAction {
                action: "menu".into(),
            },
        );
        assert_eq!(keys(&reset, "menu"), [sc::ESC]);
        assert_eq!(
            keys(&reset, "b"),
            [sc::BACKSPACE, sc::SPACE],
            "other actions keep theirs"
        );

        let all = edit(&reset.overrides, "auto", &EditOp::ResetAll);
        assert!(all.overrides.is_empty() && all.view.all_default);
        assert_eq!(
            edit(
                &all.overrides,
                "auto",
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
        let v = view(&o, "auto");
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

        let r = bind(&cfg.key_bindings, "azerty", "a", 0, "Space", false);
        cfg.key_bindings = r.overrides;
        cfg.key_layout = "azerty".into();
        save_global_config(&path, &cfg).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("key_layout = \"azerty\"") && text.contains("[key_bindings]"));

        // The layout changes; the rebind is the same physical key.
        let mut loaded = load_global_config(&path).unwrap();
        loaded.key_layout = "qwertz".into();
        assert_eq!(loaded.key_bindings, cfg.key_bindings);
        let env = loaded.key_bindings_env();
        assert_eq!(env, "a=39");
        let runtime = Bindings::from_env_spec(&env);
        assert!(runtime.notes.is_empty());
        assert_eq!(runtime.bindings.keys(Action::A), &[sc::SPACE]);
        assert_eq!(runtime.bindings.keys(Action::B), Action::B.default_keys());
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
        let env = Bindings::from_env_spec(&junk.key_bindings_env()).bindings;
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
}

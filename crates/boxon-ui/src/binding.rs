//! Wiring between a Slint window and its [`NavEngine`] (#339).
//!
//! Ownership: [`NavBinding`] shares one [`NavEngine`] with the Slint callbacks it installs
//! (`Focus.report`, `Focus.pointer-focus`, key forwarding) and mirrors engine focus, hold progress
//! and hints back into Slint. The host keeps owning every other callback (`activate`, `step`, ...):
//! navigation outcomes are delivered through those same Slint callbacks, so pointer, keyboard and
//! gamepad all reach `boxon-gui` through one contract.
//!
//! Threading: UI thread only (`Rc`, Slint handles).

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

use slint::platform::Key;
use slint::{ComponentHandle, Model, ModelRc, SharedString, VecModel};

use crate::nav::{FocusNode, NavEngine, NavInput, NavOutcome};
use crate::{
    ActionHint, AppState, BoxonApp, Focus, Mode, OverlayState, OverlayWindow, SheetKind, UiRoute,
};

/// Navigation engine shared between Slint callbacks and the host.
pub type SharedNav = Rc<RefCell<NavEngine>>;
type Extra = Rc<RefCell<Option<Box<dyn FnMut(&NavOutcome)>>>>;

/// Maps a Slint key event to a logical input.
///
/// `Tab` / `Shift+Tab` switch route tabs, `Delete` is the secondary `X` action, `Escape` is Back,
/// `F1` is Guide. Returns `None` for keys the navigation layer does not own (text entry etc.).
#[must_use]
pub fn nav_input_from_key(text: &str, shift: bool) -> Option<NavInput> {
    let mut chars = text.chars();
    let c = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    let key = |k: Key| char::from(k) == c;
    Some(if key(Key::UpArrow) {
        NavInput::Up
    } else if key(Key::DownArrow) {
        NavInput::Down
    } else if key(Key::LeftArrow) {
        NavInput::Left
    } else if key(Key::RightArrow) {
        NavInput::Right
    } else if key(Key::Return) || c == ' ' {
        NavInput::Confirm
    } else if key(Key::Escape) {
        NavInput::Back
    } else if key(Key::Tab) {
        if shift {
            NavInput::PrevTab
        } else {
            NavInput::NextTab
        }
    } else if key(Key::Delete) {
        NavInput::SecondaryX
    } else if key(Key::F1) {
        NavInput::Guide
    } else {
        return None;
    })
}

/// A Slint window the navigation layer can drive.
pub trait NavHost: ComponentHandle + 'static {
    /// Current `(route, sheet)` context as the host published it.
    fn context(&self) -> (UiRoute, SheetKind);
    /// The window's `Focus` global.
    fn focus(&self) -> Focus<'_>;
    /// The window's `Mode` global.
    fn mode(&self) -> Mode<'_>;
    /// Cheap fingerprint of everything that adds or removes focusable controls (model lengths, open
    /// sections, banner / toast visibility). A change makes the binding rebuild the node set.
    fn structure_signature(&self) -> u64;
    /// Publishes hint bar content.
    fn publish_hints(&self, hints: Vec<ActionHint>);
    /// Delivers an outcome through the window's Slint callbacks.
    fn apply(&self, outcome: &NavOutcome);
    /// Returns Slint keyboard focus to the window's root `FocusScope` (#375).
    fn refocus(&self);
    /// Installs raw key forwarding callbacks.
    fn install_keys(
        &self,
        pressed: impl Fn(&str, bool) -> bool + 'static,
        released: impl Fn(&str) + 'static,
    );
}

impl NavHost for BoxonApp {
    fn context(&self) -> (UiRoute, SheetKind) {
        let s = self.global::<AppState>();
        (s.get_route(), s.get_sheet())
    }
    fn focus(&self) -> Focus<'_> {
        self.global::<Focus>()
    }
    fn mode(&self) -> Mode<'_> {
        self.global::<Mode>()
    }
    fn structure_signature(&self) -> u64 {
        let s = self.global::<AppState>();
        let sections = |m: ModelRc<crate::SettingSection>| -> u64 {
            m.iter()
                .map(|sec| 1 + u64::from(sec.open) * 2 + sec.items.row_count() as u64 * 8)
                .sum()
        };
        sections(s.get_tune_sections())
            .wrapping_mul(31)
            .wrapping_add(sections(s.get_system_sections()))
            .wrapping_mul(31)
            .wrapping_add(sections(s.get_sheet_sections()))
            .wrapping_mul(31)
            .wrapping_add(s.get_presets().row_count() as u64)
            .wrapping_mul(31)
            .wrapping_add(s.get_library_titles().row_count() as u64)
            .wrapping_mul(31)
            .wrapping_add(s.get_saves().row_count() as u64)
            .wrapping_mul(31)
            .wrapping_add(u64::from(s.get_update_visible()))
            .wrapping_add(u64::from(s.get_update_can_restart()) << 1)
            .wrapping_add(u64::from(s.get_preset_modified()) << 2)
            .wrapping_add(u64::from(s.get_toast_undoable() && s.get_toast_shown()) << 3)
            .wrapping_add(u64::from(!s.get_autotune_suggestion().is_empty()) << 4)
            .wrapping_add((s.get_hero_shader() as u64) << 5)
            // INVARIANT (#433): include Linux preflight banner visibility and copy-fix button
            // presence so hiding the banner after background hardware refresh rebuilds NavEngine.
            .wrapping_add(u64::from(s.get_preflight_visible()) << 7)
            .wrapping_add(u64::from(!s.get_preflight_copy_label().is_empty()) << 8)
            // INVARIANT (#373): include managed runtime banner visibility/installing/missing bits
            // so switching between Install/Cancel or hiding the banner rebuilds NavEngine.
            .wrapping_add(u64::from(s.get_runtime_visible()) << 9)
            .wrapping_add(u64::from(s.get_runtime_installing()) << 10)
            .wrapping_add(u64::from(s.get_runtime_missing()) << 11)
    }
    fn publish_hints(&self, hints: Vec<ActionHint>) {
        self.global::<AppState>()
            .set_hints(ModelRc::new(VecModel::from(hints)));
    }
    fn apply(&self, outcome: &NavOutcome) {
        let s = self.global::<AppState>();
        match outcome {
            NavOutcome::Activate(id) => s.invoke_activate(SharedString::from(id.as_str())),
            NavOutcome::Step(id, d) => s.invoke_step(SharedString::from(id.as_str()), *d),
            NavOutcome::HoldConfirmed(id) => {
                s.invoke_hold_confirmed(SharedString::from(id.as_str()))
            }
            NavOutcome::Back => {
                if s.get_sheet() != SheetKind::None {
                    s.invoke_close_sheet();
                }
            }
            NavOutcome::Route(r) => s.invoke_navigate(*r),
            _ => {}
        }
    }
    fn refocus(&self) {
        self.invoke_refocus();
    }
    fn install_keys(
        &self,
        pressed: impl Fn(&str, bool) -> bool + 'static,
        released: impl Fn(&str) + 'static,
    ) {
        let s = self.global::<AppState>();
        s.on_key_pressed(move |t, shift| pressed(&t, shift));
        s.on_key_released(move |t| released(&t));
    }
}

impl NavHost for OverlayWindow {
    fn context(&self) -> (UiRoute, SheetKind) {
        let report = self.global::<OverlayState>().get_report_open();
        (
            UiRoute::Library,
            if report {
                SheetKind::ReportProblem
            } else {
                SheetKind::None
            },
        )
    }
    fn focus(&self) -> Focus<'_> {
        self.global::<Focus>()
    }
    fn mode(&self) -> Mode<'_> {
        self.global::<Mode>()
    }
    fn structure_signature(&self) -> u64 {
        let s = self.global::<OverlayState>();
        (s.get_items().row_count() as u64)
            .wrapping_mul(31)
            .wrapping_add(s.get_saves().row_count() as u64)
    }
    fn publish_hints(&self, hints: Vec<ActionHint>) {
        self.global::<OverlayState>()
            .set_hints(ModelRc::new(VecModel::from(hints)));
    }
    fn apply(&self, outcome: &NavOutcome) {
        let s = self.global::<OverlayState>();
        match outcome {
            NavOutcome::Activate(id) => s.invoke_activate(SharedString::from(id.as_str())),
            NavOutcome::Step(id, d) => s.invoke_step(SharedString::from(id.as_str()), *d),
            NavOutcome::HoldConfirmed(id) => {
                s.invoke_hold_confirmed(SharedString::from(id.as_str()))
            }
            NavOutcome::Back => {
                if s.get_report_open() {
                    s.set_report_open(false);
                } else {
                    s.invoke_resume();
                }
            }
            _ => {}
        }
    }
    fn refocus(&self) {
        self.invoke_refocus();
    }
    fn install_keys(
        &self,
        pressed: impl Fn(&str, bool) -> bool + 'static,
        released: impl Fn(&str) + 'static,
    ) {
        let s = self.global::<OverlayState>();
        s.on_key_pressed(move |t, shift| pressed(&t, shift));
        s.on_key_released(move |t| released(&t));
    }
}

/// Shared state of one binding (also captured by the Slint callbacks it installs).
struct Shared {
    nav: SharedNav,
    extra: Extra,
    /// Fingerprint of the focusable structure at the last `maintain`.
    signature: Cell<u64>,
    /// Phase-2 rebuild pending: Slint destroys removed anchors lazily, after the first re-report.
    resettle: Cell<bool>,
    last_hints: RefCell<Vec<ActionHint>>,
}

/// Live link between a window and its [`NavEngine`].
pub struct NavBinding {
    shared: Rc<Shared>,
    timer: Option<slint::Timer>,
}

fn bump_epoch<H: NavHost>(ui: &H) {
    let focus = ui.focus();
    focus.set_epoch(focus.get_epoch().wrapping_add(1));
}

/// Mirrors engine focus, hold progress and hints into Slint; only writes what changed so a clean
/// window stays clean.
fn mirror<H: NavHost>(shared: &Shared, ui: &H) {
    let mode = ui.mode();
    // INVARIANT (#515): Respect keyboard vs gamepad nav origin inside the in-game Quick Menu
    // overlay (`Mode.overlay`) as well as the main launcher so F10/keyboard navigation shows
    // keycap hints (`Enter`, `Esc`, `‹ ›`) and gamepad navigation flips back to controller glyphs.
    let keyboard = mode.get_keyboard_nav() && !mode.get_gamepad_nav();
    let nav = shared.nav.borrow();
    let focus = ui.focus();
    if let Some(current) = nav.focused()
        && focus.get_current().as_str() != current
    {
        focus.set_current(SharedString::from(current));
    }
    let hold_id = nav.hold().id().unwrap_or_default();
    if focus.get_hold_id().as_str() != hold_id {
        focus.set_hold_id(SharedString::from(hold_id));
    }
    focus.set_hold_progress(nav.hold().progress());
    let hints = nav.hints(keyboard);
    drop(nav);
    if *shared.last_hints.borrow() != hints {
        *shared.last_hints.borrow_mut() = hints.clone();
        ui.publish_hints(hints);
    }
}

fn finish<H: NavHost>(shared: &Shared, ui: &H, outcome: &NavOutcome) {
    if matches!(outcome, NavOutcome::Route(_)) {
        // The engine already switched context and dropped its nodes: have live anchors re-report,
        // then once more after Slint has torn down the previous route's anchors.
        bump_epoch(ui);
        shared.resettle.set(true);
    }
    ui.apply(outcome);
    if let Some(f) = shared.extra.borrow_mut().as_mut() {
        f(outcome);
    }
    mirror(shared, ui);
}

/// Keeps the engine in step with the host: context changes, structural model changes and the
/// second "resettle" pass that evicts anchors Slint destroyed after the first re-report.
///
/// INVARIANT (#500): `allow_resettle` must be `false` inside synchronous input dispatch
/// (`dispatch_with_source`). Clearing `engine` nodes via `begin_rebuild()` right before
/// `engine.handle(input)` leaves the node table empty until Slint's next `draw_if_needed()` pass,
/// silently dropping the user's navigation input immediately after an overlay open or model refresh.
fn maintain<H: NavHost>(shared: &Shared, ui: &H, allow_resettle: bool) {
    let (route, sheet) = ui.context();
    let signature = ui.structure_signature();
    let mut rebuilt = false;
    let context_changed = {
        let mut engine = shared.nav.borrow_mut();
        if allow_resettle && shared.resettle.replace(false) {
            engine.begin_rebuild();
            rebuilt = true;
        }
        let before = engine.context();
        let context_changed = before.0 as u8 != route as u8 || before.1 as u8 != sheet as u8;
        if context_changed {
            engine.set_context(route, sheet);
        }
        if context_changed || shared.signature.get() != signature {
            if !context_changed && !rebuilt {
                engine.begin_rebuild();
            }
            shared.resettle.set(true);
            rebuilt = true;
        }
        context_changed
    };
    shared.signature.set(signature);
    if context_changed {
        let focus = ui.focus();
        focus.set_editing_field(SharedString::default());
        focus.set_edit_target(SharedString::default());
        ui.refocus();
    }
    if rebuilt {
        bump_epoch(ui);
    }
}

impl NavBinding {
    /// Installs `Focus.report`, `Focus.pointer-focus` and key forwarding on `ui`, without a timer.
    ///
    /// Use [`NavBinding::pump`] to advance time deterministically (overlay worker, tests).
    pub fn wire<H: NavHost>(ui: &H, nav: SharedNav) -> Self {
        let shared = Rc::new(Shared {
            nav,
            extra: Rc::new(RefCell::new(None)),
            signature: Cell::new(ui.structure_signature()),
            resettle: Cell::new(false),
            last_hints: RefCell::new(Vec::new()),
        });

        let (weak, sh) = (ui.as_weak(), shared.clone());
        ui.focus().on_report(move |id, x, y, w, h, kind, active| {
            sh.nav
                .borrow_mut()
                .report(FocusNode::from_report(&id, x, y, w, h, kind), active);
            if let Some(ui) = weak.upgrade() {
                mirror(&sh, &ui);
            }
        });

        let (weak, sh) = (ui.as_weak(), shared.clone());
        ui.focus().on_pointer_focus(move |id| {
            sh.nav.borrow_mut().pointer_focus(&id);
            if let Some(ui) = weak.upgrade() {
                ui.mode().set_keyboard_nav(false);
                mirror(&sh, &ui);
            }
        });

        let (wp, sp) = (ui.as_weak(), shared.clone());
        let (wr, sr) = (ui.as_weak(), shared.clone());
        ui.install_keys(
            move |text, shift| {
                let (Some(input), Some(ui)) = (nav_input_from_key(text, shift), wp.upgrade())
                else {
                    return false;
                };
                Self::dispatch_with_source(&sp, &ui, input, false);
                true
            },
            move |text| {
                if nav_input_from_key(text, false) == Some(NavInput::Confirm)
                    && let Some(ui) = wr.upgrade()
                {
                    sr.nav.borrow_mut().handle(NavInput::ReleaseHold);
                    mirror(&sr, &ui);
                }
            },
        );

        Self {
            shared,
            timer: None,
        }
    }

    /// [`NavBinding::wire`] plus a 16 ms timer that advances holds and keeps the engine in sync.
    pub fn wire_with_timer<H: NavHost>(ui: &H, nav: SharedNav) -> Self {
        let mut binding = Self::wire(ui, nav);
        let (weak, shared) = (ui.as_weak(), binding.shared.clone());
        let last = Rc::new(RefCell::new(Instant::now()));
        let timer = slint::Timer::default();
        timer.start(
            slint::TimerMode::Repeated,
            Duration::from_millis(16),
            move || {
                let Some(ui) = weak.upgrade() else { return };
                let now = Instant::now();
                let dt = now.duration_since(std::mem::replace(&mut *last.borrow_mut(), now));
                Self::pump_shared(&shared, &ui, dt);
            },
        );
        binding.timer = Some(timer);
        binding
    }

    fn pump_shared<H: NavHost>(shared: &Shared, ui: &H, dt: Duration) -> NavOutcome {
        maintain(shared, ui, true);
        let outcome = shared.nav.borrow_mut().tick(dt);
        finish(shared, ui, &outcome);
        outcome
    }

    fn dispatch_with_source<H: NavHost>(
        shared: &Shared,
        ui: &H,
        input: NavInput,
        gamepad: bool,
    ) -> NavOutcome {
        let mode = ui.mode();
        mode.set_keyboard_nav(true);
        mode.set_gamepad_nav(gamepad);
        maintain(shared, ui, false);
        // INVARIANT (#375): Back / Escape while a `TextField` owns focus exits text editing
        // and restores root `FocusScope` focus rather than immediately closing the enclosing sheet.
        if input == NavInput::Back && !ui.focus().get_editing_field().is_empty() {
            let focus = ui.focus();
            focus.set_editing_field(SharedString::default());
            focus.set_edit_target(SharedString::default());
            ui.refocus();
            mirror(shared, ui);
            return NavOutcome::Idle;
        }
        let outcome = shared.nav.borrow_mut().handle(input);
        match &outcome {
            NavOutcome::Activate(id)
                if shared
                    .nav
                    .borrow()
                    .node(id)
                    .is_some_and(|node| node.is_field) =>
            {
                let focus = ui.focus();
                focus.set_edit_target(SharedString::from(id.as_str()));
                focus.set_edit_seq(focus.get_edit_seq().wrapping_add(1));
            }
            NavOutcome::Moved(next_id) => {
                let focus = ui.focus();
                let editing = focus.get_editing_field();
                if !editing.is_empty() && editing.as_str() != next_id.as_str() {
                    focus.set_editing_field(SharedString::default());
                    focus.set_edit_target(SharedString::default());
                    ui.refocus();
                }
            }
            _ => {}
        }
        finish(shared, ui, &outcome);
        outcome
    }

    /// Advances time by `dt`: syncs context / structure, ticks the hold timer, applies the outcome.
    pub fn pump<H: NavHost>(&self, ui: &H, dt: Duration) -> NavOutcome {
        Self::pump_shared(&self.shared, ui, dt)
    }

    /// Feeds one logical gamepad input (or overlay nav) and applies the outcome, keeping gamepad glyphs active.
    pub fn input<H: NavHost>(&self, ui: &H, input: NavInput) -> NavOutcome {
        Self::dispatch_with_source(&self.shared, ui, input, true)
    }

    /// Feeds one logical keyboard input and applies the outcome, switching hints to keycaps.
    pub fn keyboard_input<H: NavHost>(&self, ui: &H, input: NavInput) -> NavOutcome {
        Self::dispatch_with_source(&self.shared, ui, input, false)
    }

    /// Updates the active input origin (`keyboard` vs gamepad) and refreshes hints immediately
    /// without dispatching a navigation action (e.g., on `F10` vs `Guide` overlay open, #515).
    pub fn set_input_origin_keyboard<H: NavHost>(&self, ui: &H, keyboard: bool) {
        let mode = ui.mode();
        mode.set_keyboard_nav(true);
        mode.set_gamepad_nav(!keyboard);
        mirror(&self.shared, ui);
    }

    /// Forces a node rebuild on the next pump; call after mutating anything that adds or removes
    /// focusable controls without changing a model length (rare; lengths are tracked automatically).
    pub fn invalidate(&self) {
        self.shared.signature.set(u64::MAX);
    }

    /// The shared engine.
    #[must_use]
    pub fn engine(&self) -> &SharedNav {
        &self.shared.nav
    }

    /// Registers a handler that sees every outcome after the default Slint delivery
    /// (secondary `X` / `Y`, Guide, and the host's own bookkeeping).
    pub fn on_outcome(&self, f: impl FnMut(&NavOutcome) + 'static) {
        *self.shared.extra.borrow_mut() = Some(Box::new(f));
    }
}

/// Wires `BoxonApp` navigation with the real-time timer (Desktop / Leanback).
pub fn bind_app_nav(app: &BoxonApp) -> NavBinding {
    NavBinding::wire_with_timer(app, Rc::new(RefCell::new(NavEngine::new())))
}

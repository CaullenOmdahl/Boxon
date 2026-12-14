//! Deterministic navigation engine for the Pit wall UI (#339, #405).
//!
//! Ownership: one [`NavEngine`] per Slint window (`BoxonApp` or `OverlayWindow`). It owns the focus
//! graph (nodes reported by Slint `FocusAnchor`s), the focused node id, per `(UiRoute, SheetKind)`
//! focus memory, and the 600 ms hold-to-confirm timer. It never touches Slint state itself: callers
//! feed [`NavInput`]s and a fixed `dt`, and apply the returned [`NavOutcome`].
//!
//! Threading: single-threaded (Slint UI thread). There is no wall-clock access; time only advances
//! through [`NavEngine::tick`], so every behaviour is reproducible in unit tests.
//!
//! Dataflow: Slint `Focus.report` -> [`NavEngine::report`] -> node map; input -> [`NavEngine::handle`]
//! -> [`NavOutcome`] -> host (`Focus.current`, `AppState.activate`, ...).

use std::collections::HashMap;
use std::time::Duration;

use slint::SharedString;

use crate::{ActionHint, GlyphKind, NodeKind, SheetKind, UiRoute};

/// Hold-to-confirm duration (600 ms), matching `Motion.hold` in `tokens/motion.slint`.
pub const HOLD_DURATION: Duration = Duration::from_millis(600);

/// Logical navigation input, independent of keyboard, gamepad or pointer origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavInput {
    /// Move focus up (or, with no candidate above, stay put).
    Up,
    /// Move focus down.
    Down,
    /// Move focus left; steps the value of a focused selector instead.
    Left,
    /// Move focus right; steps the value of a focused selector instead.
    Right,
    /// Activate the focused node (starts a hold on hold-to-confirm nodes).
    Confirm,
    /// Back / close the topmost sheet.
    Back,
    /// Previous route tab (LB).
    PrevTab,
    /// Next route tab (RB).
    NextTab,
    /// Secondary action `X` (Export / Delete on cards).
    SecondaryX,
    /// Secondary action `Y`.
    SecondaryY,
    /// Guide button.
    Guide,
    /// Release of the confirm control; cancels an unfinished hold.
    ReleaseHold,
}

/// One focusable control, in window coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct FocusNode {
    /// Stable identifier, shared with the Slint `FocusAnchor` and `AppState.activate(id)`.
    pub id: String,
    /// Left edge.
    pub x: f32,
    /// Top edge.
    pub y: f32,
    /// Width.
    pub w: f32,
    /// Height.
    pub h: f32,
    /// Action hints shown in the `HintBar` while this node is focused (pad glyphs).
    pub actions: Vec<ActionHint>,
    /// `Left` / `Right` step this node instead of moving focus.
    pub is_selector: bool,
    /// Confirm starts a 600 ms hold instead of activating immediately.
    pub hold: bool,
    /// Confirm focuses the underlying `TextInput` for text entry (#375).
    pub is_field: bool,
    /// Focusable (so its disabled reason can be read) but never activates.
    pub disabled: bool,
}

fn hint(glyph: GlyphKind, verb: &str) -> ActionHint {
    ActionHint {
        glyph,
        verb: SharedString::from(verb),
    }
}

impl FocusNode {
    /// Builds a node from a Slint `Focus.report` call.
    #[must_use]
    pub fn from_report(id: &str, x: f32, y: f32, w: f32, h: f32, kind: NodeKind) -> Self {
        let actions = match kind {
            NodeKind::Button => vec![hint(GlyphKind::A, "Select")],
            NodeKind::Selector => vec![hint(GlyphKind::Arrows, "Change"), hint(GlyphKind::A, "Next")],
            NodeKind::Toggle => vec![hint(GlyphKind::A, "Toggle")],
            NodeKind::Hold => vec![hint(GlyphKind::A, "Hold to confirm")],
            NodeKind::Field => vec![hint(GlyphKind::A, "Edit")],
            NodeKind::Disabled => Vec::new(),
        };
        Self {
            id: id.to_owned(),
            x,
            y,
            w,
            h,
            actions,
            is_selector: kind == NodeKind::Selector,
            hold: kind == NodeKind::Hold,
            is_field: kind == NodeKind::Field,
            disabled: kind == NodeKind::Disabled,
        }
    }

    fn center(&self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }
}

/// Hold-to-confirm progress.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HoldState {
    id: Option<String>,
    elapsed: Duration,
    /// Set once the hold fired; stays set until `ReleaseHold` so key repeat cannot re-arm it.
    latched: bool,
}

impl HoldState {
    /// Node currently being held, if any.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Progress in `0.0..=1.0` (0 when idle).
    #[must_use]
    pub fn progress(&self) -> f32 {
        if self.id.is_none() {
            return 0.0;
        }
        (self.elapsed.as_secs_f32() / HOLD_DURATION.as_secs_f32()).clamp(0.0, 1.0)
    }
}

/// What the host must do after a navigation step.
#[derive(Debug, Clone, PartialEq)]
pub enum NavOutcome {
    /// Nothing to apply.
    Idle,
    /// Focus moved to this node id.
    Moved(String),
    /// Activate this node (`AppState.activate(id)`).
    Activate(String),
    /// Step this selector node by `delta` (`AppState.step(id, delta)`).
    Step(String, i32),
    /// A 600 ms hold completed on this node (`AppState.hold-confirmed(id)`).
    HoldConfirmed(String),
    /// Back / close requested.
    Back,
    /// Switch to this route; the engine context was already updated.
    Route(UiRoute),
    /// Secondary `X` action on this node.
    SecondaryX(String),
    /// Secondary `Y` action on this node.
    SecondaryY(String),
    /// Guide button pressed.
    Guide,
}

#[derive(Debug, Clone, Copy)]
enum Dir {
    Up,
    Down,
    Left,
    Right,
}

type MemoryKey = (u8, u8);

fn memory_key(route: UiRoute, sheet: SheetKind) -> MemoryKey {
    (route as u8, sheet as u8)
}

const ROUTES: [UiRoute; 3] = [UiRoute::Library, UiRoute::Tune, UiRoute::System];

/// Deterministic 2D spatial navigation with per-context focus memory and hold-to-confirm.
#[derive(Debug)]
pub struct NavEngine {
    nodes: HashMap<String, FocusNode>,
    focused: Option<String>,
    route: UiRoute,
    sheet: SheetKind,
    memory: HashMap<MemoryKey, String>,
    /// Remembered id waiting for its node to (re)appear after a context change.
    restore: Option<String>,
    /// Focus was chosen by the engine (top-left node), not by the user: it keeps tracking the
    /// top-left node while the layout settles and is never restored across rebuilds.
    auto_focus: bool,
    /// Whether this surface has top-level route tabs (`Library`/`Tune`/`System`); `false` for the
    /// single-column in-game Quick Menu so `LB`/`RB` tab hints are suppressed (#398).
    has_tabs: bool,
    hold: HoldState,
}

impl Default for NavEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl NavEngine {
    /// Creates an empty engine on `Library` with no sheet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            focused: None,
            route: UiRoute::Library,
            sheet: SheetKind::None,
            memory: HashMap::new(),
            restore: None,
            auto_focus: false,
            has_tabs: true,
            hold: HoldState::default(),
        }
    }

    /// Configures whether top-level route tab hints (`LB`/`RB`) are shown (#398).
    pub fn set_has_tabs(&mut self, has_tabs: bool) {
        self.has_tabs = has_tabs;
    }

    /// Currently focused node id.
    #[must_use]
    pub fn focused(&self) -> Option<&str> {
        self.focused.as_deref()
    }

    /// Current `(route, sheet)` context.
    #[must_use]
    pub fn context(&self) -> (UiRoute, SheetKind) {
        (self.route, self.sheet)
    }

    /// Hold-to-confirm state for the `Focus.hold-*` Slint properties.
    #[must_use]
    pub fn hold(&self) -> &HoldState {
        &self.hold
    }

    /// Looks up a node by id.
    #[must_use]
    pub fn node(&self, id: &str) -> Option<&FocusNode> {
        self.nodes.get(id)
    }

    /// Number of live nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Applies a Slint `Focus.report`: inserts / updates the node, or removes it when `active` is false.
    pub fn report(&mut self, node: FocusNode, active: bool) {
        if active {
            self.upsert(node);
        } else {
            self.remove(&node.id);
        }
    }

    /// Inserts or replaces a node and resolves focus.
    pub fn upsert(&mut self, node: FocusNode) {
        let id = node.id.clone();
        self.nodes.insert(id.clone(), node);
        if self.restore.as_deref() == Some(id.as_str()) {
            self.focused = Some(id);
            self.restore = None;
            self.auto_focus = false;
        }
        self.resolve_focus();
    }

    /// Replaces the whole node set (host-driven layouts and tests).
    pub fn set_nodes(&mut self, nodes: Vec<FocusNode>) {
        self.nodes = nodes.into_iter().map(|n| (n.id.clone(), n)).collect();
        if let Some(id) = self.restore.clone()
            && self.nodes.contains_key(&id)
        {
            self.focused = Some(id);
            self.restore = None;
            self.auto_focus = false;
        }
        self.resolve_focus();
    }

    /// Removes a node; focus falls back to the nearest remaining node.
    pub fn remove(&mut self, id: &str) {
        let removed = self.nodes.remove(id);
        if self.focused.as_deref() == Some(id) {
            self.cancel_hold();
            let from = removed.map(|n| n.center());
            self.focused = None;
            if let Some(from) = from {
                self.focused = self.nearest_to(from);
            }
            self.auto_focus = false;
            self.resolve_focus();
        }
    }

    /// Switches the `(route, sheet)` context.
    ///
    /// Stores the current focus under the old context, drops every node (live Slint anchors
    /// re-report after `Focus.epoch` is bumped) and arms restoration of the remembered node for the
    /// new context. Closing a sheet therefore returns to the exact control that opened it, and a
    /// `Desktop <-> Leanback` switch keeps focus because node ids do not change.
    pub fn set_context(&mut self, route: UiRoute, sheet: SheetKind) {
        if (route, sheet) == (self.route, self.sheet) {
            return;
        }
        if let Some(id) = self.focused.take()
            && !self.auto_focus
        {
            self.memory.insert(memory_key(self.route, self.sheet), id);
        }
        self.auto_focus = false;
        self.cancel_hold();
        self.route = route;
        self.sheet = sheet;
        self.nodes.clear();
        self.restore = self.memory.get(&memory_key(route, sheet)).cloned();
    }

    /// Drops every node but keeps focus, to be restored once the node re-reports.
    ///
    /// Used when the set of focusable controls changed without a context change (a section toggled,
    /// a model gained rows): Slint cannot announce destroyed anchors, so the host clears and has every
    /// live anchor re-report via `Focus.epoch`.
    pub fn begin_rebuild(&mut self) {
        if self.restore.is_none() && !self.auto_focus {
            self.restore = self.focused.clone();
        }
        self.cancel_hold();
        self.nodes.clear();
        self.focused = None;
    }

    /// Pointer press moved focus to `id`.
    pub fn pointer_focus(&mut self, id: &str) {
        if self.nodes.contains_key(id) && self.focused.as_deref() != Some(id) {
            self.cancel_hold();
            self.focused = Some(id.to_owned());
        }
        self.restore = None;
        self.auto_focus = false;
    }

    /// Requests focus on `id` immediately if already registered, or as soon as it reports.
    pub fn request_focus(&mut self, id: &str) {
        if self.nodes.contains_key(id) {
            self.cancel_hold();
            self.focused = Some(id.to_owned());
            self.restore = None;
            self.auto_focus = false;
        } else {
            self.restore = Some(id.to_owned());
        }
    }

    /// Focus id remembered for a context.
    #[must_use]
    pub fn remembered(&self, route: UiRoute, sheet: SheetKind) -> Option<&str> {
        self.memory
            .get(&memory_key(route, sheet))
            .map(String::as_str)
    }

    fn cancel_hold(&mut self) {
        self.hold.id = None;
        self.hold.elapsed = Duration::ZERO;
    }

    /// Ensures `focused` points at a live node: user focus is kept; otherwise the top-left node is
    /// chosen and re-chosen as the layout settles.
    fn resolve_focus(&mut self) {
        if let Some(id) = &self.focused
            && self.nodes.contains_key(id)
            && !self.auto_focus
        {
            return;
        }
        self.focused = self
            .nodes
            .values()
            .min_by(|a, b| {
                (a.y, a.x, &a.id)
                    .partial_cmp(&(b.y, b.x, &b.id))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|n| n.id.clone());
        self.auto_focus = self.focused.is_some();
    }

    fn nearest_to(&self, from: (f32, f32)) -> Option<String> {
        self.nodes
            .values()
            .map(|n| {
                let c = n.center();
                let d = (c.0 - from.0).hypot(c.1 - from.1);
                (d, n.id.clone())
            })
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(_, id)| id)
    }

    /// Spatial move: picks the candidate minimising `primary + 2 * orthogonal` distance between
    /// node centres, among nodes strictly in the requested direction.
    fn move_dir(&mut self, dir: Dir) -> Option<String> {
        let current = self.nodes.get(self.focused.as_deref()?)?;
        let (cx, cy) = current.center();
        let mut best: Option<(f32, &str)> = None;
        for node in self.nodes.values() {
            if node.id == current.id {
                continue;
            }
            let (nx, ny) = node.center();
            let (primary, ortho) = match dir {
                Dir::Right => (nx - cx, (ny - cy).abs()),
                Dir::Left => (cx - nx, (ny - cy).abs()),
                Dir::Down => (ny - cy, (nx - cx).abs()),
                Dir::Up => (cy - ny, (nx - cx).abs()),
            };
            if primary <= 0.5 {
                continue;
            }
            let score = primary + 2.0 * ortho;
            let better = match best {
                None => true,
                Some((s, id)) => score < s || (score == s && node.id.as_str() < id),
            };
            if better {
                best = Some((score, node.id.as_str()));
            }
        }
        let id = best?.1.to_owned();
        self.restore = None;
        self.auto_focus = false;
        self.cancel_hold();
        self.focused = Some(id.clone());
        Some(id)
    }

    fn moved(&mut self, dir: Dir) -> NavOutcome {
        self.move_dir(dir)
            .map_or(NavOutcome::Idle, NavOutcome::Moved)
    }

    /// Handles one logical input.
    pub fn handle(&mut self, input: NavInput) -> NavOutcome {
        let focused_node = self
            .focused
            .as_ref()
            .and_then(|id| self.nodes.get(id))
            .cloned();
        match input {
            NavInput::Up => self.moved(Dir::Up),
            NavInput::Down => self.moved(Dir::Down),
            NavInput::Left | NavInput::Right => {
                let delta = if input == NavInput::Left { -1 } else { 1 };
                match focused_node {
                    Some(node) if node.is_selector && !node.disabled => {
                        NavOutcome::Step(node.id, delta)
                    }
                    _ if input == NavInput::Left => self.moved(Dir::Left),
                    _ => self.moved(Dir::Right),
                }
            }
            NavInput::Confirm => match focused_node {
                Some(node) if node.disabled => NavOutcome::Idle,
                Some(node) if node.hold => {
                    if self.hold.latched || self.hold.id.is_some() {
                        return NavOutcome::Idle;
                    }
                    self.hold = HoldState {
                        id: Some(node.id),
                        elapsed: Duration::ZERO,
                        latched: false,
                    };
                    NavOutcome::Idle
                }
                Some(node) if node.is_selector => NavOutcome::Step(node.id, 1),
                Some(node) => NavOutcome::Activate(node.id),
                None => NavOutcome::Idle,
            },
            NavInput::ReleaseHold => {
                self.cancel_hold();
                self.hold.latched = false;
                NavOutcome::Idle
            }
            NavInput::Back => NavOutcome::Back,
            NavInput::PrevTab | NavInput::NextTab => {
                if self.sheet != SheetKind::None {
                    return NavOutcome::Idle;
                }
                let at = ROUTES
                    .iter()
                    .position(|r| *r as u8 == self.route as u8)
                    .unwrap_or(0);
                let next = if input == NavInput::PrevTab {
                    (at + ROUTES.len() - 1) % ROUTES.len()
                } else {
                    (at + 1) % ROUTES.len()
                };
                let route = ROUTES[next];
                self.set_context(route, SheetKind::None);
                NavOutcome::Route(route)
            }
            NavInput::SecondaryX => {
                focused_node.map_or(NavOutcome::Idle, |n| NavOutcome::SecondaryX(n.id))
            }
            NavInput::SecondaryY => {
                focused_node.map_or(NavOutcome::Idle, |n| NavOutcome::SecondaryY(n.id))
            }
            NavInput::Guide => NavOutcome::Guide,
        }
    }

    /// Advances the hold timer by `dt`; returns [`NavOutcome::HoldConfirmed`] once when it completes.
    pub fn tick(&mut self, dt: Duration) -> NavOutcome {
        let Some(id) = self.hold.id.clone() else {
            return NavOutcome::Idle;
        };
        self.hold.elapsed += dt;
        if self.hold.elapsed >= HOLD_DURATION {
            self.hold.id = None;
            self.hold.elapsed = Duration::ZERO;
            self.hold.latched = true;
            return NavOutcome::HoldConfirmed(id);
        }
        NavOutcome::Idle
    }

    /// `HintBar` content for the current focus and context.
    ///
    /// With `keyboard == false` the hints use gamepad glyphs; with `true` they use keycaps
    /// (`A` -> Enter, `B` -> Esc, `X` -> Del) and gamepad-only hints are dropped.
    #[must_use]
    pub fn hints(&self, keyboard: bool) -> Vec<ActionHint> {
        let mut out: Vec<ActionHint> = self
            .focused
            .as_ref()
            .and_then(|id| self.nodes.get(id))
            .map(|n| n.actions.clone())
            .unwrap_or_default();
        if self.sheet == SheetKind::None {
            if self.has_tabs {
                out.push(hint(GlyphKind::Lb, "Previous tab"));
                out.push(hint(GlyphKind::Rb, "Next tab"));
            }
        } else {
            out.push(hint(GlyphKind::B, "Close"));
        }
        out.push(hint(GlyphKind::Guide, "Menu"));
        if !keyboard {
            return out;
        }
        out.into_iter()
            .filter_map(|h| {
                let glyph = match h.glyph {
                    GlyphKind::A => GlyphKind::Enter,
                    GlyphKind::B => GlyphKind::Esc,
                    GlyphKind::X => GlyphKind::Del,
                    GlyphKind::Arrows => GlyphKind::Arrows,
                    _ => return None,
                };
                Some(ActionHint {
                    glyph,
                    verb: h.verb,
                })
            })
            .collect()
    }
}

//! Headless in-game overlay renderer for the Pit wall `OverlayWindow` (#339, #405).
//!
//! Ownership: [`OverlayRenderer`] owns one `OverlayWindow`, its software-rendered window adapter,
//! its [`NavEngine`], and the premultiplied RGBA8 scratch buffers handed to the vkback present pass.
//!
//! Threading: Slint components are `!Send`; create and drive the renderer on one thread. That thread
//! must have installed [`install_headless_platform`] before the first Slint component is created on
//! it (the boxon-gui `--overlay-worker` process does this once at start-up; tests do it per thread).
//! Slint's platform is thread-local, so this never conflicts with the winit-backed `BoxonApp` on the
//! main thread.
//!
//! Dataflow: host calls `set_*` / [`OverlayRenderer::handle_input`], then polls
//! [`OverlayRenderer::render_if_dirty`], which returns `None` (zero work) while nothing changed.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use slint::platform::software_renderer::{
    MinimalSoftwareWindow, PremultipliedRgbaColor, RepaintBufferType,
};
use slint::platform::{Platform, WindowAdapter, WindowEvent};
use slint::{ComponentHandle, ModelRc, PhysicalSize, PlatformError, VecModel};

use crate::binding::{NavBinding, SharedNav};
use crate::nav::{NavEngine, NavInput, NavOutcome};
use crate::{ActionHint, Mode, OverlayState, OverlayWindow, SaveItem, SettingItem, Surface};

thread_local! {
    /// Windows created by [`HeadlessPlatform`] and not yet claimed by a renderer.
    static PENDING_WINDOWS: RefCell<Vec<Rc<MinimalSoftwareWindow>>> = const { RefCell::new(Vec::new()) };
}

struct HeadlessPlatform;

impl Platform for HeadlessPlatform {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
        // NewBuffer: every dirty frame repaints the whole (panel-sized) window into a cleared buffer,
        // which keeps transparent regions exact without relying on retained buffer contents.
        let window = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
        PENDING_WINDOWS.with(|p| p.borrow_mut().push(window.clone()));
        Ok(window)
    }
}

/// Installs the headless software-rendering platform for the current thread.
///
/// Returns `false` when a platform is already installed on this thread (for example the winit
/// backend selected by `BoxonApp`); in that case [`OverlayRenderer::new`] reports
/// [`OverlayError::PlatformNotHeadless`] instead of rendering.
pub fn install_headless_platform() -> bool {
    slint::platform::set_platform(Box::new(HeadlessPlatform)).is_ok()
}

/// Creates a Slint component on the headless platform and returns its software window.
///
/// # Errors
/// [`OverlayError::PlatformNotHeadless`] when the thread's platform did not create a headless window.
pub fn headless_window<C>(
    create: impl FnOnce() -> Result<C, PlatformError>,
) -> Result<(C, Rc<MinimalSoftwareWindow>), OverlayError> {
    PENDING_WINDOWS.with(|p| p.borrow_mut().clear());
    let component = create().map_err(OverlayError::Platform)?;
    let window = PENDING_WINDOWS
        .with(|p| p.borrow_mut().pop())
        .ok_or(OverlayError::PlatformNotHeadless)?;
    Ok((component, window))
}

/// Overlay renderer failure.
#[derive(Debug)]
pub enum OverlayError {
    /// Slint reported a platform error.
    Platform(PlatformError),
    /// The thread's Slint platform is not the headless one; see [`install_headless_platform`].
    PlatformNotHeadless,
}

impl std::fmt::Display for OverlayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Platform(e) => write!(f, "slint platform error: {e}"),
            Self::PlatformNotHeadless => f.write_str(
                "overlay needs the headless Slint platform (install_headless_platform before creating components)",
            ),
        }
    }
}

impl std::error::Error for OverlayError {}

/// One rendered overlay frame, borrowed from the renderer's scratch buffer.
#[derive(Debug, Clone, Copy)]
pub struct OverlayFrame<'a> {
    /// Left edge of the panel in screen pixels.
    pub x: i32,
    /// Top edge of the panel in screen pixels.
    pub y: i32,
    /// Panel width in pixels.
    pub w: u32,
    /// Panel height in pixels.
    pub h: u32,
    /// Linear-light multiplier the present pass applies to the game image (`Surface.game-dim`).
    pub game_dim: f32,
    /// SDR-white luminance of the menu in nits (`Surface.ui-nits`).
    pub ui_nits: f32,
    /// Premultiplied RGBA8 pixels, one `u32` per pixel: `r | g << 8 | b << 16 | a << 24`.
    pub pixels: &'a [u32],
}

impl<'a> OverlayFrame<'a> {
    /// The `(x, y, w, h, game_dim, ui_nits, pixels)` tuple form.
    #[must_use]
    pub fn as_tuple(&self) -> (i32, i32, u32, u32, f32, f32, &'a [u32]) {
        (
            self.x,
            self.y,
            self.w,
            self.h,
            self.game_dim,
            self.ui_nits,
            self.pixels,
        )
    }
}

/// Width of the Quick Menu panel as a share of the screen (percent), matching `Sheet` on Overlay.
const PANEL_PERCENT: u32 = 40;
/// Reference screen height the 1x token scale is designed for.
const REFERENCE_HEIGHT: f32 = 1080.0;

/// Software renderer for the in-game Quick Menu.
pub struct OverlayRenderer {
    ui: OverlayWindow,
    window: Rc<MinimalSoftwareWindow>,
    nav: SharedNav,
    binding: NavBinding,
    screen: (u32, u32),
    panel: (u32, u32),
    scratch: Vec<PremultipliedRgbaColor>,
    packed: Vec<u32>,
    renders: u64,
}

impl OverlayRenderer {
    /// Creates the renderer for a `screen_w` x `screen_h` game surface.
    ///
    /// # Errors
    /// See [`headless_window`].
    pub fn new(screen_w: u32, screen_h: u32) -> Result<Self, OverlayError> {
        let (ui, window) = headless_window(OverlayWindow::new)?;
        ui.global::<Mode>().set_overlay(true);
        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        // INVARIANT (#398): The in-game Quick Menu has no top-level tabs; suppress LB/RB tab hints.
        nav.borrow_mut().set_has_tabs(false);
        let binding = NavBinding::wire(&ui, nav.clone());
        let mut renderer = Self {
            ui,
            window,
            nav,
            binding,
            screen: (0, 0),
            panel: (0, 0),
            scratch: Vec::new(),
            packed: Vec::new(),
            renders: 0,
        };
        renderer.resize(screen_w, screen_h);
        renderer.ui.show().map_err(OverlayError::Platform)?;
        Ok(renderer)
    }

    /// Resizes for a new screen size; the panel is 40% of the width, full height, at the right edge.
    pub fn resize(&mut self, screen_w: u32, screen_h: u32) {
        let screen_w = screen_w.max(1);
        let screen_h = screen_h.max(1);
        let panel_w = (screen_w * PANEL_PERCENT).div_ceil(100).max(1);
        let scale = (screen_h as f32 / REFERENCE_HEIGHT).max(1.0);
        self.window.dispatch_event(WindowEvent::ScaleFactorChanged {
            scale_factor: scale,
        });
        self.window.set_size(PhysicalSize::new(panel_w, screen_h));
        self.screen = (screen_w, screen_h);
        self.panel = (panel_w, screen_h);
        let len = panel_w as usize * screen_h as usize;
        self.scratch.resize(len, PremultipliedRgbaColor::default());
        self.packed.resize(len, 0);
    }

    /// The Slint window, for host wiring (callbacks, globals).
    #[must_use]
    pub fn ui(&self) -> &OverlayWindow {
        &self.ui
    }

    /// The overlay's shared navigation engine.
    #[must_use]
    pub fn nav(&self) -> &SharedNav {
        &self.nav
    }

    /// The Slint <-> engine binding (extra outcome handler, explicit input / time).
    #[must_use]
    pub fn binding(&self) -> &NavBinding {
        &self.binding
    }

    /// Number of frames actually rendered (clean frames do not count).
    #[must_use]
    pub fn render_count(&self) -> u64 {
        self.renders
    }

    /// Switches HDR compositing: solid `0.97` plates and a `0.25` game dim instead of `0.94` / `0.40`.
    pub fn set_hdr(&self, hdr: bool) {
        self.ui.global::<Mode>().set_hdr(hdr);
    }

    /// Sets the menu's SDR-white luminance in nits (`80..=400`).
    pub fn set_ui_nits(&self, nits: f32) {
        self.ui
            .global::<Surface>()
            .set_ui_nits(nits.clamp(80.0, 400.0));
    }

    /// Sets the controller prompt glyph style (Xbox / PlayStation / Nintendo) and Nintendo label swap.
    pub fn set_prompt_style(&self, style: crate::UiPromptStyle, nintendo_labels: bool) {
        let mode = self.ui.global::<Mode>();
        mode.set_prompt_style(style);
        mode.set_nintendo_labels(nintendo_labels);
    }

    /// Publishes the Quick Menu setting rows.
    pub fn set_items(&self, items: Vec<SettingItem>) {
        self.ui
            .global::<OverlayState>()
            .set_items(ModelRc::new(VecModel::from(items)));
    }

    /// Publishes the Quick Saves cards.
    pub fn set_saves(&self, saves: Vec<SaveItem>) {
        self.ui
            .global::<OverlayState>()
            .set_saves(ModelRc::new(VecModel::from(saves)));
    }

    /// Publishes the hint bar content.
    pub fn set_hints(&self, hints: Vec<ActionHint>) {
        self.ui
            .global::<OverlayState>()
            .set_hints(ModelRc::new(VecModel::from(hints)));
    }

    /// Opens / closes the Report a problem sub-sheet.
    pub fn set_report_open(&self, open: bool) {
        self.ui.global::<OverlayState>().set_report_open(open);
    }

    /// Dispatches a gamepad navigation input; focus, hold progress and controller glyphs are mirrored into Slint.
    pub fn handle_input(&mut self, input: NavInput) -> NavOutcome {
        self.binding.input(&self.ui, input)
    }

    /// Dispatches a keyboard navigation input; focus, hold progress and keycap hints are mirrored into Slint (#515).
    pub fn handle_keyboard_input(&mut self, input: NavInput) -> NavOutcome {
        self.binding.keyboard_input(&self.ui, input)
    }

    /// Sets the active input origin (`keyboard` vs gamepad) so opening the Quick Menu via `F10`
    /// displays keyboard keycaps immediately and opening via `Guide` / `View+Menu` displays
    /// controller glyphs (#515).
    pub fn set_input_origin_keyboard(&mut self, keyboard: bool) {
        self.binding.set_input_origin_keyboard(&self.ui, keyboard);
    }

    /// Advances the hold timer; returns [`NavOutcome::HoldConfirmed`] when a hold completes.
    pub fn tick(&mut self, dt: Duration) -> NavOutcome {
        self.binding.pump(&self.ui, dt)
    }

    fn current_frame(&self) -> OverlayFrame<'_> {
        let (panel_w, panel_h) = self.panel;
        let surface = self.ui.global::<Surface>();
        OverlayFrame {
            x: i32::try_from(self.screen.0 - panel_w).unwrap_or(0),
            y: 0,
            w: panel_w,
            h: panel_h,
            game_dim: surface.get_game_dim(),
            ui_nits: surface.get_ui_nits(),
            pixels: &self.packed,
        }
    }

    /// Renders only when Slint reports the window dirty; returns `None` (no work) otherwise.
    ///
    /// The window is exactly the panel, so the frame rect is `(screen_w - panel_w, 0, panel_w, screen_h)`.
    pub fn render_if_dirty(&mut self) -> Option<OverlayFrame<'_>> {
        slint::platform::update_timers_and_animations();
        self.binding.pump(&self.ui, Duration::ZERO);
        let panel_w = self.panel.0;
        let scratch = &mut self.scratch;
        let drew = self.window.draw_if_needed(|renderer| {
            scratch.fill(PremultipliedRgbaColor::default());
            renderer.render(scratch, panel_w as usize);
        });
        if !drew {
            return None;
        }
        self.renders += 1;
        for (dst, px) in self.packed.iter_mut().zip(self.scratch.iter()) {
            *dst = u32::from(px.red)
                | u32::from(px.green) << 8
                | u32::from(px.blue) << 16
                | u32::from(px.alpha) << 24;
        }
        Some(self.current_frame())
    }

    /// Forces an unconditional repaint and returns the rendered frame even when Slint's window
    /// is currently clean (#514).
    ///
    /// INVARIANT (#514): Called by `overlay_worker` whenever an open/reopen `open_epoch` has not
    /// yet published a frame to SHM so startup/reopen at default 1920x1080 SDR never leaves SHM
    /// at `OverlayRead::Empty`.
    pub fn force_redraw(&mut self) -> OverlayFrame<'_> {
        self.window.request_redraw();
        let _ = self.render_if_dirty();
        self.current_frame()
    }

    /// `true` while Slint animations (focus ring fade, sheet slide) still need frames.
    #[must_use]
    pub fn has_active_animations(&self) -> bool {
        self.window.has_active_animations()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slint::Model;

    #[test]
    fn overlay_renderer_hint_bar_suppresses_tab_hints_398() {
        assert!(install_headless_platform());
        let mut renderer = OverlayRenderer::new(1280, 800).expect("overlay renderer");
        let _ = renderer.tick(Duration::from_millis(16));
        let _ = renderer.render_if_dirty();

        let hints = renderer.ui().global::<OverlayState>().get_hints();
        let verbs: Vec<String> = (0..hints.row_count())
            .filter_map(|i| hints.row_data(i))
            .map(|h| h.verb.to_string())
            .collect();
        assert!(
            !verbs.iter().any(|v| v.contains("tab")),
            "overlay hint bar must not advertise LB/RB tab switching (got {verbs:?})"
        );
    }

    #[test]
    fn overlay_hint_bar_fits_inside_1280x800_panel_without_right_edge_clipping_400() {
        use crate::GlyphKind;

        assert!(install_headless_platform());
        let mut renderer = OverlayRenderer::new(1280, 800).expect("overlay renderer");
        // Populate the widest realistic Quick Menu hint set (Change + Close + Menu).
        renderer.set_hints(vec![
            ActionHint {
                glyph: GlyphKind::Arrows,
                verb: "Change".into(),
            },
            ActionHint {
                glyph: GlyphKind::B,
                verb: "Close".into(),
            },
            ActionHint {
                glyph: GlyphKind::Guide,
                verb: "Menu".into(),
            },
        ]);
        let _ = renderer.tick(Duration::from_millis(16));
        let frame = renderer.render_if_dirty().expect("rendered overlay frame");
        assert_eq!((frame.x, frame.y, frame.w, frame.h), (768, 0, 512, 800));

        // HintBar sits at the bottom of the Sheet (padding-bottom = 16px, padding-right = 20px,
        // height = 36px -> y in [748, 784), x in [22, 492)). Inside HintBar, compact right padding
        // is 8px (x in [484, 492)), so pixels at x = 486..490 must remain clean well background
        // (no text clipped past the right padding) while ink appears to the left of x = 484.
        let px = |x: u32, y: u32| frame.pixels[y as usize * frame.w as usize + x as usize];
        let well_bg = px(30, 766);
        let mut ink_inside = 0usize;
        for y in 754..778 {
            for x in 100..484 {
                if px(x, y) != well_bg {
                    ink_inside += 1;
                }
            }
        }
        assert!(
            ink_inside > 80,
            "expected rendered hint bar glyphs/text inside 1280x800 panel, got {ink_inside} ink pixels"
        );
        let mut clipped_right = 0usize;
        for y in 754..778 {
            for x in 486..491 {
                if px(x, y) != well_bg {
                    clipped_right += 1;
                }
            }
        }
        assert_eq!(
            clipped_right, 0,
            "hint bar text/glyphs clipped into right padding at 1280x800 ({clipped_right} pixels)"
        );
    }

    #[test]
    fn input_during_pending_resettle_does_not_drop_focus_move_500() {
        use crate::{SettingItem, SettingKind};
        use slint::{ModelRc, VecModel};

        assert!(install_headless_platform());
        let mut renderer = OverlayRenderer::new(1280, 720).expect("overlay renderer");
        let os = renderer.ui().global::<OverlayState>();
        os.set_items(ModelRc::new(VecModel::from(vec![
            SettingItem {
                id: "overlay.preset".into(),
                label: "Preset".into(),
                kind: SettingKind::Selector,
                ..Default::default()
            },
            SettingItem {
                id: "overlay.fps-limit".into(),
                label: "Frame rate limit".into(),
                kind: SettingKind::Selector,
                ..Default::default()
            },
        ])));
        // Simulate opening the overlay: invalidate() + render_if_dirty() arms the deferred
        // `resettle` pass for the next pump. A synchronous NavInput::Down arriving before the next
        // pump must NOT trigger begin_rebuild() and drop the navigation input.
        renderer.binding().invalidate();
        let _ = renderer.render_if_dirty();
        let outcome = renderer.handle_input(NavInput::Down);
        assert_eq!(
            outcome,
            NavOutcome::Moved("overlay.fps-limit".into()),
            "NavInput::Down during pending resettle must move focus instead of dropping input (#500)"
        );
    }

    #[test]
    fn force_redraw_renders_non_empty_frame_even_when_clean_514() {
        assert!(install_headless_platform());
        let mut renderer = OverlayRenderer::new(1920, 1080).expect("overlay renderer");
        let _ = renderer.tick(Duration::from_millis(16));
        assert!(renderer.render_if_dirty().is_some());
        // Second clean call returns None (no redundant repaint).
        assert!(renderer.render_if_dirty().is_none());
        let before = renderer.render_count();
        // force_redraw repaints unconditionally and returns non-empty pixels.
        let frame = renderer.force_redraw();
        assert_eq!(frame.w, 768);
        assert_eq!(frame.h, 1080);
        assert!(frame.pixels.iter().any(|&px| px != 0));
        assert!(renderer.render_count() > before);
    }

    #[test]
    fn overlay_input_origin_switches_hints_between_keyboard_and_gamepad_515() {
        assert!(install_headless_platform());
        let mut renderer = OverlayRenderer::new(1280, 720).expect("overlay renderer");
        renderer.set_items(crate::model::overlay_items());
        let _ = renderer.tick(Duration::from_millis(16));
        let _ = renderer.render_if_dirty();

        // Opening via F10 / keyboard switches Quick Menu hints to keyboard keycaps.
        renderer.set_input_origin_keyboard(true);
        let kb_kinds: Vec<crate::GlyphKind> = renderer
            .ui()
            .global::<OverlayState>()
            .get_hints()
            .iter()
            .map(|h| h.glyph)
            .collect();
        assert!(
            kb_kinds
                .iter()
                .any(|k| matches!(k, crate::GlyphKind::Enter | crate::GlyphKind::Esc | crate::GlyphKind::Arrows)),
            "keyboard origin must render keycap glyphs in overlay (got {kb_kinds:?})"
        );
        assert!(
            !kb_kinds.iter().any(|k| matches!(k, crate::GlyphKind::A | crate::GlyphKind::B)),
            "keyboard origin must not show Xbox A/B glyphs (got {kb_kinds:?})"
        );

        // Navigating with keyboard preserves keycap hints.
        let _ = renderer.handle_keyboard_input(NavInput::Down);
        assert!(renderer.ui().global::<Mode>().get_keyboard_nav());
        assert!(!renderer.ui().global::<Mode>().get_gamepad_nav());

        // Switching to gamepad flips back to controller glyphs immediately.
        let _ = renderer.handle_input(NavInput::Down);
        assert!(renderer.ui().global::<Mode>().get_gamepad_nav());
        let pad_kinds: Vec<crate::GlyphKind> = renderer
            .ui()
            .global::<OverlayState>()
            .get_hints()
            .iter()
            .map(|h| h.glyph)
            .collect();
        assert!(
            pad_kinds
                .iter()
                .any(|k| matches!(k, crate::GlyphKind::A | crate::GlyphKind::B)),
            "gamepad origin must restore controller A/B glyphs (got {pad_kinds:?})"
        );
    }
}

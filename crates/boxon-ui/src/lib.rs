//! Slint UI crate for Boxon (#339), moving to the Pit wall design system (#405).
//!
//! Owns the shared design tokens (`ui/tokens/`; `palette.slint` is generated from `brand/tokens.json`
//! by `brand/gen_tokens_slint.py`, and `surface.slint` maps it to semantic tokens), bundled OFL UI
//! fonts (`ui/fonts/`), reusable kit primitives (`ui/kit/` with AccessKit accessibility roles,
//! labels, states, and actions — `#386`), the data model (`ui/model/`) and the three surfaces
//! (`ui/shells/`): `BoxonApp` (Desktop and Leanback share one window driven by `Mode.shell`) and
//! `OverlayWindow` (the in-game Quick Menu). Compiled independently of `vkback` so UI features
//! never unify into the Vulkan backend crate.
//!
//! Rust modules:
//! * [`nav`]: deterministic spatial navigation, focus memory and hold-to-confirm (`NavEngine`).
//! * [`binding`]: wires a Slint window to a `NavEngine` (`Focus.report`, keys, hints, hold progress).
//! * [`overlay_host`]: headless software renderer for `OverlayWindow` (`OverlayRenderer`).
//! * [`model`]: default row models for Tune / System / Overlay.
//!
//! `boxon-gui` owns all state: it fills `AppState` / `OverlayState` and implements their callbacks.

slint::include_modules!();

pub mod binding;
pub mod model;
pub mod nav;
pub mod overlay_host;

/// Switches between [`Shell::Desktop`] and [`Shell::Leanback`] while preserving route state.
pub fn toggle_shell_mode(app: &BoxonApp) {
    let mode = app.global::<Mode>();
    let next = match mode.get_shell() {
        Shell::Desktop => Shell::Leanback,
        Shell::Leanback => Shell::Desktop,
    };
    mode.set_shell(next);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::{NavBinding, SharedNav, nav_input_from_key};
    use crate::nav::{FocusNode, HOLD_DURATION, NavEngine, NavInput, NavOutcome};
    use crate::overlay_host::{OverlayRenderer, headless_window, install_headless_platform};
    use slint::platform::Key;
    use slint::platform::software_renderer::PremultipliedRgbaColor;
    use slint::{Model, ModelRc, VecModel};
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::time::Duration;

    fn render_app(
        window: &slint::platform::software_renderer::MinimalSoftwareWindow,
        w: u32,
        h: u32,
    ) -> Vec<PremultipliedRgbaColor> {
        slint::platform::update_timers_and_animations();
        let mut pixels = vec![PremultipliedRgbaColor::default(); (w * h) as usize];
        window.draw_if_needed(|renderer| {
            renderer.render(&mut pixels, w as usize);
        });
        pixels
    }

    fn node(id: &str, x: f32, y: f32, w: f32, h: f32, kind: NodeKind) -> FocusNode {
        FocusNode::from_report(id, x, y, w, h, kind)
    }

    fn model<T: Clone + 'static>(items: Vec<T>) -> ModelRc<T> {
        ModelRc::new(VecModel::from(items))
    }

    #[test]
    fn shell_mode_invariants_and_headless_software_render() {
        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        window.set_size(slint::PhysicalSize::new(960, 600));
        let mode = app.global::<Mode>();
        let surface = app.global::<Surface>();
        let state = app.global::<AppState>();

        // Desktop light mode is honoured only in Desktop.
        mode.set_light(true);
        assert!(!mode.get_dark());
        assert_eq!(mode.get_shell(), Shell::Desktop);

        // Switching to Leanback forces dark mode while preserving route state.
        state.set_route(UiRoute::Tune);
        toggle_shell_mode(&app);
        assert_eq!(mode.get_shell(), Shell::Leanback);
        assert!(mode.get_dark(), "Leanback must always be dark (#339)");
        assert_eq!(state.get_route(), UiRoute::Tune);

        // Overlay mode forces dark mode and sets linear-light game dimming.
        toggle_shell_mode(&app);
        assert_eq!(mode.get_shell(), Shell::Desktop);
        assert!(!mode.get_dark());
        mode.set_overlay(true);
        assert!(
            mode.get_dark(),
            "In-game overlay must always be dark (#339)"
        );
        assert!((surface.get_game_dim() - 0.40).abs() < 1e-4);
        mode.set_hdr(true);
        assert!((surface.get_game_dim() - 0.25).abs() < 1e-4);
        mode.set_overlay(false);
        mode.set_hdr(false);
        mode.set_light(false);

        // Every route renders non-empty premultiplied RGBA8 through the software renderer.
        state.set_hero_title("Sample Title".into());
        state.set_tune_sections(model(model::tune_sections(model::TuneOptions::default())));
        state.set_system_sections(model(model::system_sections(
            model::SystemOptions::default(),
        )));
        app.show().expect("show headless window");
        for route in [UiRoute::Library, UiRoute::Tune, UiRoute::System] {
            state.set_route(route);
            let pixels = render_app(&window, 960, 600);
            assert!(
                pixels.iter().any(|p| p.alpha > 0),
                "{route:?} must render pixels via the headless software renderer"
            );
        }
        // Leanback also renders.
        toggle_shell_mode(&app);
        let pixels = render_app(&window, 960, 600);
        assert!(pixels.iter().any(|p| p.alpha > 0));
    }

    #[test]
    fn overlay_window_renders_solid_premultiplied_panel_only_when_dirty() {
        assert!(install_headless_platform());
        let mut overlay = OverlayRenderer::new(1920, 1080).expect("create overlay renderer");
        overlay.set_items(model::overlay_items());
        overlay.set_saves(vec![SaveItem {
            id: "quick".into(),
            title: "Quick save".into(),
            when: "2 min ago".into(),
            meta: "12 MB · Boxon".into(),
            primary_label: "Load".into(),
            secondary_label: "Save here".into(),
            can_delete: false,
        }]);

        let (x, w, h, dim, nits, min_alpha, premul_ok) = {
            let frame = overlay.render_if_dirty().expect("first frame renders");
            let min_alpha = frame
                .pixels
                .iter()
                .map(|p| (p >> 24) as u8)
                .min()
                .unwrap_or(0);
            let premul_ok = frame.pixels.iter().all(|p| {
                let a = (p >> 24) as u8;
                (*p & 0xff) as u8 <= a
                    && ((*p >> 8) & 0xff) as u8 <= a
                    && ((*p >> 16) & 0xff) as u8 <= a
            });
            assert_eq!(frame.pixels.len(), (frame.w * frame.h) as usize);
            assert_eq!(frame.as_tuple().2, frame.w);
            (
                frame.x,
                frame.w,
                frame.h,
                frame.game_dim,
                frame.ui_nits,
                min_alpha,
                premul_ok,
            )
        };
        // 40% panel, right-aligned, full height.
        assert_eq!((x, w, h), (1920 - 768, 768, 1080));
        assert!((dim - 0.40).abs() < 1e-4);
        assert!((nits - 203.0).abs() < 1e-4);
        // Solid 0.94 plate: every pixel of the panel is covered, never see-through below 0.94.
        assert!(
            min_alpha >= 239,
            "SDR panel alpha {min_alpha} must be >= 0.94"
        );
        assert!(premul_ok, "pixels must be premultiplied (channel <= alpha)");
        assert!(overlay.render_count() >= 1);

        // Start-up settles within Motion.instant (120 ms) plus anchor registration frames;
        // after that clean frames do zero work.
        let mut settled = 0;
        while overlay.render_if_dirty().is_some() {
            settled += 1;
            assert!(settled < 60, "overlay must settle");
            std::thread::sleep(Duration::from_millis(8));
        }
        let after_settle = overlay.render_count();
        assert!(overlay.render_if_dirty().is_none());
        assert_eq!(overlay.render_count(), after_settle);

        // Regression (#339): Resizing the window while Report a problem is closed must keep
        // `report_open == false` without opening or animating the closed sub-sheet.
        assert!(!overlay.ui().global::<OverlayState>().get_report_open());
        overlay.resize(2560, 1440);
        let _ = overlay.render_if_dirty();
        assert!(!overlay.ui().global::<OverlayState>().get_report_open());
        overlay.resize(1920, 1080);
        while overlay.render_if_dirty().is_some() {
            std::thread::sleep(Duration::from_millis(8));
        }
        assert!(!overlay.ui().global::<OverlayState>().get_report_open());

        // HDR: solid 0.97 plates and a 0.25 game dim, only after the property changes. Row backgrounds
        // ease over `Motion.instant`, so keep rendering until the animation finishes.
        overlay.set_hdr(true);
        overlay.set_ui_nits(250.0);
        let mut last: Option<(f32, f32, u8)> = None;
        for _ in 0..100 {
            let Some(frame) = overlay.render_if_dirty() else {
                break;
            };
            let alpha = frame
                .pixels
                .iter()
                .map(|p| (p >> 24) as u8)
                .min()
                .unwrap_or(0);
            last = Some((frame.game_dim, frame.ui_nits, alpha));
            std::thread::sleep(Duration::from_millis(10));
        }
        let (dim, nits, alpha) = last.expect("hdr change repaints");
        assert!((dim - 0.25).abs() < 1e-4);
        assert!((nits - 250.0).abs() < 1e-4);
        assert!(alpha >= 247, "HDR panel alpha {alpha} must be >= 0.97");
        assert!(!overlay.has_active_animations());
        assert!(overlay.render_if_dirty().is_none());

        // Navigation: the engine learned the Quick Menu nodes and focus moves in Slint.
        let first = overlay.nav().borrow().focused().map(str::to_owned);
        assert_eq!(first.as_deref(), Some("overlay.preset"));
        assert!(
            overlay.nav().borrow().node_count() >= 6,
            "rows, saves, report, resume, quit"
        );
        let moved = overlay.handle_input(NavInput::Down);
        assert_eq!(moved, NavOutcome::Moved("overlay.fps-limit".into()));
        assert!(overlay.render_if_dirty().is_some(), "focus change repaints");
        assert_eq!(
            overlay.handle_input(NavInput::Right),
            NavOutcome::Step("overlay.fps-limit".into(), 1)
        );

        // Resizing to 4K scales the panel and repaints once.
        overlay.resize(3840, 2160);
        let frame = overlay.render_if_dirty().expect("resize repaints");
        assert_eq!((frame.x, frame.w, frame.h), (3840 - 1536, 1536, 2160));
    }

    #[test]
    fn nav_engine_spatial_move_focus_memory_and_hold_confirm() {
        let mut nav = NavEngine::new();
        // 2x2 grid of buttons, a selector row below, and a hold button at the bottom.
        nav.set_nodes(vec![
            node("a", 0.0, 0.0, 100.0, 40.0, NodeKind::Button),
            node("b", 110.0, 0.0, 100.0, 40.0, NodeKind::Button),
            node("c", 0.0, 50.0, 100.0, 40.0, NodeKind::Button),
            node("d", 110.0, 50.0, 100.0, 40.0, NodeKind::Button),
            node("sel", 0.0, 100.0, 210.0, 40.0, NodeKind::Selector),
            node("del", 0.0, 150.0, 210.0, 40.0, NodeKind::Hold),
            node("off", 0.0, 200.0, 210.0, 40.0, NodeKind::Disabled),
        ]);
        assert_eq!(nav.focused(), Some("a"), "top-left node is focused first");

        // Weighted primary + 2*orthogonal: from "a", Right reaches "b" and Down reaches "c".
        assert_eq!(nav.handle(NavInput::Right), NavOutcome::Moved("b".into()));
        assert_eq!(nav.handle(NavInput::Down), NavOutcome::Moved("d".into()));
        assert_eq!(nav.handle(NavInput::Left), NavOutcome::Moved("c".into()));
        assert_eq!(nav.handle(NavInput::Up), NavOutcome::Moved("a".into()));
        // No candidate above: stays put.
        assert_eq!(nav.handle(NavInput::Up), NavOutcome::Idle);
        assert_eq!(nav.focused(), Some("a"));
        // Confirm activates; a button never steps.
        assert_eq!(
            nav.handle(NavInput::Confirm),
            NavOutcome::Activate("a".into())
        );

        // Selectors consume Left / Right / Confirm as value steps and still move vertically.
        nav.handle(NavInput::Down);
        nav.handle(NavInput::Down);
        assert_eq!(nav.focused(), Some("sel"));
        assert_eq!(
            nav.handle(NavInput::Right),
            NavOutcome::Step("sel".into(), 1)
        );
        assert_eq!(
            nav.handle(NavInput::Left),
            NavOutcome::Step("sel".into(), -1)
        );
        assert_eq!(
            nav.handle(NavInput::Confirm),
            NavOutcome::Step("sel".into(), 1)
        );
        assert_eq!(nav.focused(), Some("sel"));

        // Hold-to-confirm: Confirm arms, 600 ms completes once, key repeat cannot re-arm.
        assert_eq!(nav.handle(NavInput::Down), NavOutcome::Moved("del".into()));
        assert_eq!(nav.handle(NavInput::Confirm), NavOutcome::Idle);
        assert_eq!(nav.hold().id(), Some("del"));
        assert_eq!(nav.tick(Duration::from_millis(300)), NavOutcome::Idle);
        assert!((nav.hold().progress() - 0.5).abs() < 1e-3);
        // Releasing early cancels.
        nav.handle(NavInput::ReleaseHold);
        assert_eq!(nav.hold().id(), None);
        assert_eq!(nav.hold().progress(), 0.0);
        nav.handle(NavInput::Confirm);
        assert_eq!(
            nav.tick(HOLD_DURATION - Duration::from_millis(1)),
            NavOutcome::Idle
        );
        assert_eq!(
            nav.tick(Duration::from_millis(1)),
            NavOutcome::HoldConfirmed("del".into())
        );
        assert_eq!(
            nav.handle(NavInput::Confirm),
            NavOutcome::Idle,
            "latched until release"
        );
        assert_eq!(nav.tick(Duration::from_secs(1)), NavOutcome::Idle);
        nav.handle(NavInput::ReleaseHold);
        // Moving focus cancels a hold in progress.
        nav.handle(NavInput::Confirm);
        nav.tick(Duration::from_millis(100));
        assert_eq!(nav.handle(NavInput::Down), NavOutcome::Moved("off".into()));
        assert_eq!(nav.hold().id(), None);
        // Disabled nodes are focusable (their reason is readable) but never activate.
        assert_eq!(nav.handle(NavInput::Confirm), NavOutcome::Idle);
        assert!(nav.hints(false).iter().all(|h| h.glyph != GlyphKind::A));

        // Focus memory per (route, sheet): open a sheet from "c", close it, land on "c" again.
        nav.pointer_focus("c");
        nav.set_context(UiRoute::Library, SheetKind::Saves);
        assert_eq!(nav.remembered(UiRoute::Library, SheetKind::None), Some("c"));
        nav.set_nodes(vec![
            node("s1", 400.0, 0.0, 100.0, 40.0, NodeKind::Button),
            node("s2", 400.0, 50.0, 100.0, 40.0, NodeKind::Button),
        ]);
        assert_eq!(nav.focused(), Some("s1"));
        nav.handle(NavInput::Down);
        assert_eq!(nav.focused(), Some("s2"));
        // Tabs are inert while a sheet is open.
        assert_eq!(nav.handle(NavInput::NextTab), NavOutcome::Idle);
        nav.set_context(UiRoute::Library, SheetKind::None);
        // Nodes arrive incrementally after the context switch; the remembered one wins when it appears.
        nav.upsert(node("a", 0.0, 0.0, 100.0, 40.0, NodeKind::Button));
        assert_eq!(nav.focused(), Some("a"));
        nav.upsert(node("c", 0.0, 50.0, 100.0, 40.0, NodeKind::Button));
        assert_eq!(
            nav.focused(),
            Some("c"),
            "closing the sheet restores the exact control"
        );
        // And re-opening the sheet restores s2.
        nav.set_context(UiRoute::Library, SheetKind::Saves);
        nav.set_nodes(vec![
            node("s1", 400.0, 0.0, 100.0, 40.0, NodeKind::Button),
            node("s2", 400.0, 50.0, 100.0, 40.0, NodeKind::Button),
        ]);
        assert_eq!(nav.focused(), Some("s2"));

        // Tabs cycle routes (with memory), and Desktop <-> Leanback keeps focus because ids are stable.
        nav.set_context(UiRoute::Library, SheetKind::None);
        nav.set_nodes(vec![node("c", 0.0, 50.0, 100.0, 40.0, NodeKind::Button)]);
        assert_eq!(
            nav.handle(NavInput::NextTab),
            NavOutcome::Route(UiRoute::Tune)
        );
        assert_eq!(
            nav.handle(NavInput::NextTab),
            NavOutcome::Route(UiRoute::System)
        );
        assert_eq!(
            nav.handle(NavInput::NextTab),
            NavOutcome::Route(UiRoute::Library)
        );
        assert_eq!(
            nav.handle(NavInput::PrevTab),
            NavOutcome::Route(UiRoute::System)
        );
        assert_eq!(nav.handle(NavInput::Back), NavOutcome::Back);
        nav.set_context(UiRoute::Library, SheetKind::None);
        nav.set_nodes(vec![
            node("a", 0.0, 0.0, 100.0, 40.0, NodeKind::Button),
            node("c", 0.0, 50.0, 100.0, 40.0, NodeKind::Button),
        ]);
        assert_eq!(nav.focused(), Some("c"));
        // Leanback relayout: same ids at new sizes, focus stays on "c".
        nav.set_nodes(vec![
            node("a", 0.0, 0.0, 400.0, 120.0, NodeKind::Button),
            node("c", 0.0, 130.0, 400.0, 120.0, NodeKind::Button),
        ]);
        assert_eq!(nav.focused(), Some("c"));
        // Removing the focused node falls back to the nearest remaining one.
        nav.remove("c");
        assert_eq!(nav.focused(), Some("a"));

        // `request_focus` claims focus once the target node reports across rebuilds.
        nav.request_focus("c");
        nav.begin_rebuild();
        nav.upsert(node("a", 0.0, 0.0, 100.0, 40.0, NodeKind::Button));
        assert_eq!(nav.focused(), Some("a"));
        nav.upsert(node("c", 0.0, 50.0, 100.0, 40.0, NodeKind::Button));
        assert_eq!(nav.focused(), Some("c"));

        // Hints: gamepad glyphs by default, keycaps in keyboard mode.
        let pad = nav.hints(false);
        assert!(
            pad.iter()
                .any(|h| h.glyph == GlyphKind::A && h.verb == "Select")
        );
        assert!(pad.iter().any(|h| h.glyph == GlyphKind::Lb));
        assert!(pad.iter().any(|h| h.glyph == GlyphKind::Guide));
        let keys = nav.hints(true);
        assert!(
            keys.iter()
                .any(|h| h.glyph == GlyphKind::Enter && h.verb == "Select")
        );
        assert!(
            keys.iter()
                .all(|h| h.glyph != GlyphKind::A && h.glyph != GlyphKind::Lb)
        );
    }

    #[test]
    fn key_mapping_and_pump_drive_the_desktop_shell_end_to_end() {
        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        window.set_size(slint::PhysicalSize::new(960, 600));
        let state = app.global::<AppState>();
        state.set_hero_title("Sample Title".into());
        state.set_library_titles(model(vec![LibraryTitle {
            id: "t1".into(),
            title: "Sample Title".into(),
            status: "Ready".into(),
            selected: true,
            cover: slint::Image::default(),
            has_cover: false,
        }]));
        state.set_tune_sections(model(model::tune_sections(model::TuneOptions::default())));
        state.set_system_sections(model(model::system_sections(
            model::SystemOptions::default(),
        )));

        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let binding = NavBinding::wire(&app, nav.clone());
        let activated: Rc<RefCell<Vec<String>>> = Rc::default();
        {
            let log = activated.clone();
            state.on_activate(move |id| log.borrow_mut().push(id.to_string()));
        }
        let held: Rc<RefCell<Vec<String>>> = Rc::default();
        {
            let log = held.clone();
            state.on_hold_confirmed(move |id| log.borrow_mut().push(id.to_string()));
        }
        app.show().expect("show");
        render_app(&window, 960, 600);

        // Key mapping.
        assert_eq!(
            nav_input_from_key(&char::from(Key::UpArrow).to_string(), false),
            Some(NavInput::Up)
        );
        assert_eq!(
            nav_input_from_key(&char::from(Key::Tab).to_string(), true),
            Some(NavInput::PrevTab)
        );
        assert_eq!(
            nav_input_from_key(&char::from(Key::Escape).to_string(), false),
            Some(NavInput::Back)
        );
        assert_eq!(nav_input_from_key("q", false), None);

        // Anchors registered themselves; the focus ring follows engine focus into Slint.
        let engine = binding.engine();
        assert!(
            engine.borrow().node_count() >= 8,
            "tabs and Library buttons registered"
        );
        let first = engine
            .borrow()
            .focused()
            .map(str::to_owned)
            .expect("something focused");
        assert_eq!(app.global::<Focus>().get_current().as_str(), first);

        // Confirm on the hero primary button reaches the host's `activate` callback.
        engine.borrow_mut().pointer_focus("library.primary");
        let outcome = binding.input(&app, NavInput::Confirm);
        assert_eq!(outcome, NavOutcome::Activate("library.primary".into()));
        assert_eq!(activated.borrow().as_slice(), ["library.primary"]);
        assert!(app.global::<Mode>().get_keyboard_nav());

        // PrevTab/NextTab switch the route in Slint and re-register the new view's nodes.
        assert_eq!(
            binding.input(&app, NavInput::NextTab),
            NavOutcome::Route(UiRoute::Tune)
        );
        assert_eq!(state.get_route(), UiRoute::Tune);
        render_app(&window, 960, 600);
        slint::platform::update_timers_and_animations();
        binding.pump(&app, Duration::from_millis(16));
        render_app(&window, 960, 600);
        assert!(
            engine.borrow().node("tune.fps-limit").is_some(),
            "Tune rows registered after the route switch"
        );
        assert!(
            engine.borrow().node("library.primary").is_none(),
            "Library nodes dropped"
        );

        // Hold progress is mirrored into Focus.hold-* for the HoldButton fill.
        engine.borrow_mut().pointer_focus("tab.tune");
        engine
            .borrow_mut()
            .upsert(node("hold-demo", 0.0, 500.0, 10.0, 10.0, NodeKind::Hold));
        engine.borrow_mut().pointer_focus("hold-demo");
        binding.input(&app, NavInput::Confirm);
        binding.pump(&app, Duration::from_millis(300));
        let focus = app.global::<Focus>();
        assert_eq!(focus.get_hold_id().as_str(), "hold-demo");
        assert!((focus.get_hold_progress() - 0.5).abs() < 1e-3);
        binding.pump(&app, Duration::from_millis(300));
        assert_eq!(held.borrow().as_slice(), ["hold-demo"]);
        assert_eq!(focus.get_hold_id().as_str(), "");
    }

    #[test]
    fn gamepad_vs_keyboard_prompt_mode_and_adaptive_glyph_styles_render() {
        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        window.set_size(slint::PhysicalSize::new(960, 600));
        let state = app.global::<AppState>();
        state.set_hero_title("Sample Title".into());
        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let binding = NavBinding::wire(&app, nav);
        app.show().expect("show");
        render_app(&window, 960, 600);

        // Gamepad input activates keyboard_nav AND gamepad_nav, keeping gamepad glyphs (A/LB/Guide).
        binding.input(&app, NavInput::Down);
        assert!(app.global::<Mode>().get_keyboard_nav());
        assert!(app.global::<Mode>().get_gamepad_nav());
        let pad_hints: Vec<ActionHint> = state.get_hints().iter().collect();
        assert!(
            pad_hints.iter().any(|h| h.glyph == GlyphKind::Lb),
            "gamepad hints must include shoulder/bumper glyph"
        );
        assert!(
            pad_hints.iter().any(|h| h.glyph == GlyphKind::Guide),
            "gamepad hints must include Guide glyph"
        );
        assert!(
            pad_hints.iter().all(|h| h.glyph != GlyphKind::Enter),
            "gamepad hints must not fall back to Enter keycap"
        );

        // Keyboard input switches gamepad_nav off and renders keycaps.
        binding.keyboard_input(&app, NavInput::Up);
        assert!(app.global::<Mode>().get_keyboard_nav());
        assert!(!app.global::<Mode>().get_gamepad_nav());
        let key_hints: Vec<ActionHint> = state.get_hints().iter().collect();
        assert!(key_hints.iter().all(|h| h.glyph != GlyphKind::Lb));

        // Adaptive PlayStation & Nintendo glyph styles render cleanly without Slint errors.
        let mut xbox_pixels: Vec<[u8; 4]> = Vec::new();
        let mut ps_pixels: Vec<[u8; 4]> = Vec::new();
        for style in [
            UiPromptStyle::Xbox,
            UiPromptStyle::Playstation,
            UiPromptStyle::Nintendo,
        ] {
            app.global::<Mode>().set_prompt_style(style);
            app.global::<Mode>().set_gamepad_nav(true);
            binding.input(&app, NavInput::Down);
            let pixels = render_app(&window, 960, 600);
            assert!(pixels.iter().any(|p| p.alpha > 0));
            let raw = || pixels.iter().map(|p| [p.red, p.green, p.blue, p.alpha]).collect();
            if style == UiPromptStyle::Xbox {
                xbox_pixels = raw();
            } else if style == UiPromptStyle::Playstation {
                ps_pixels = raw();
            }
        }
        assert_ne!(
            xbox_pixels, ps_pixels,
            "PlayStation vector glyphs must render visibly different pixels from Xbox glyphs"
        );

        let mut overlay = OverlayRenderer::new(1280, 720).expect("overlay");
        overlay.set_items(model::overlay_items());
        overlay.set_prompt_style(UiPromptStyle::Playstation, false);
        assert!(overlay.render_if_dirty().is_some());
    }

    #[test]
    fn below_the_fold_scroll_places_focus_ring_on_focused_row_and_settles_animations() {
        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        let (w, h) = (1280u32, 720u32);
        window.set_size(slint::PhysicalSize::new(w, h));
        let mode = app.global::<Mode>();
        mode.set_shell(Shell::Leanback);
        mode.set_prompt_style(UiPromptStyle::Playstation);
        mode.set_gamepad_nav(true);
        mode.set_keyboard_nav(true);

        let state = app.global::<AppState>();
        state.set_tune_sections(model(model::tune_sections(model::TuneOptions::default())));
        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let binding = NavBinding::wire(&app, nav);
        app.show().expect("show");
        let _ = render_app(&window, w, h);

        binding.input(&app, NavInput::NextTab);
        assert_eq!(state.get_route(), UiRoute::Tune);
        for _ in 0..10 {
            let _ = render_app(&window, w, h);
            binding.pump(&app, Duration::from_millis(20));
        }

        binding.engine().borrow_mut().request_focus("tune.fps-limit");
        let mut last_pixels = Vec::new();
        for _ in 0..30 {
            let px = render_app(&window, w, h);
            if px.iter().any(|p| p.alpha > 0) {
                last_pixels = px;
            }
            binding.pump(&app, Duration::from_millis(20));
            std::thread::sleep(Duration::from_millis(16));
        }

        assert!(
            !window.has_active_animations(),
            "scroller + focus ring must settle without an infinite Focus.y feedback loop"
        );
        let focus = app.global::<Focus>();
        assert_eq!(focus.get_current().as_str(), "tune.fps-limit");
        assert!(focus.get_visible());
        // Leanback ring: `focus-w` 3px at `focus-offset` 3px, so its top edge spans y-6 ..= y-4.
        let ring_y = focus.get_y().round() as usize - 5;
        let is_amber_row = |y: usize| -> usize {
            (0..w as usize)
                .filter(|&x| {
                    let p = last_pixels[y * w as usize + x];
                    p.red > 200 && p.green >= 120 && p.blue < 40
                })
                .count()
        };
        assert!(
            is_amber_row(ring_y) >= (w as usize / 2),
            "amber focus ring must be drawn around tune.fps-limit at y={ring_y}"
        );
        assert!(
            is_amber_row(21) < 100,
            "focus ring must not remain stalled at the top spine y=21"
        );
    }

    #[test]
    fn default_row_models_cover_the_specified_controls() {
        let ids = |sections: &[SettingSection]| -> Vec<String> {
            sections
                .iter()
                .flat_map(|s| s.items.iter().map(|i| i.id.to_string()).collect::<Vec<_>>())
                .collect()
        };
        let find = |sections: &[SettingSection], id: &str| -> SettingItem {
            sections
                .iter()
                .flat_map(|s| s.items.iter())
                .find(|i| i.id == id)
                .unwrap_or_else(|| panic!("missing row {id}"))
        };

        let tune = model::tune_sections(model::TuneOptions::default());
        let tune_ids = ids(&tune);
        for id in [
            "tune.display-mode",
            "tune.window-resolution",
            "tune.fps-limit",
            "tune.hdr",
            "tune.peak-brightness",
            "tune.performance",
            "tune.shaders",
            "tune.render-scale",
            "tune.scaling-filter",
            "tune.dynamic-governor",
            "tune.ray-tracing",
            "tune.vsync",
            "tune.anisotropic",
            "tune.sharpening",
            "tune.shadow-quality",
            "tune.vrs",
        ] {
            assert!(tune_ids.iter().any(|i| i == id), "tune row {id}");
        }
        assert!(
            !tune[0].collapsible && tune[1].collapsible && !tune[1].open,
            "Advanced is collapsed"
        );
        let res = find(&tune, "tune.window-resolution");
        assert!(
            res.disabled && !res.disabled_reason.is_empty(),
            "disabled rows always explain themselves"
        );
        let windowed = model::tune_sections(model::TuneOptions {
            windowed: true,
            hdr: true,
        });
        assert!(!find(&windowed, "tune.window-resolution").disabled);
        assert!(!find(&windowed, "tune.peak-brightness").disabled);

        let system = model::system_sections(model::SystemOptions {
            leanback: true,
            system_package: true,
            developer: false,
        });
        assert!(
            !ids(&system).iter().any(|i| i == "system.sounds"),
            "#382: no-op system.sounds toggle must remain absent (Rule 15)"
        );
        let appearance = find(&system, "system.appearance");
        assert!(appearance.disabled && !appearance.disabled_reason.is_empty());
        let rollback = find(&system, "updates.rollback");
        assert!(
            rollback.disabled
                && rollback.kind == SettingKind::Hold
                && !rollback.disabled_reason.is_empty()
        );
        let system_ids = ids(&system);
        assert!(
            !system_ids
                .iter()
                .any(|i| i.starts_with("dev.") && i != "dev.enabled"),
            "developer hidden by default"
        );
        let dev = model::system_sections(model::SystemOptions {
            developer: true,
            ..Default::default()
        });
        let dev_ids = ids(&dev);
        for id in [
            "dev.launch-mode",
            "dev.live-log",
            "dev.session-log",
            "dev.frame-trace",
            "dev.copy-diagnostics",
            "dev.streaming-pool",
            "dev.extra-args",
        ] {
            assert!(dev_ids.iter().any(|i| i == id), "developer row {id}");
        }
        assert_eq!(model::overlay_items().len(), 11);
        // Row ids double as focus node ids, so each model must not repeat one.
        for (name, mut list) in [("tune", tune_ids), ("developer", dev_ids)] {
            let before = list.len();
            list.sort();
            list.dedup();
            assert_eq!(list.len(), before, "{name} row ids are unique");
        }
    }

    fn slint_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read ui dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                slint_files(&path, out);
            } else {
                out.push(path);
            }
        }
    }

    /// INVARIANT (#339, #405): Pit wall token discipline. Colours live only in the generated palette,
    /// no gradients or shadows, corners no rounder than `radius-control` (4px), and the only non-Slint
    /// files under `ui/` are the bundled OFL brand fonts with their licences.
    #[test]
    fn pit_wall_slint_token_policy_enforced() {
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let ui_root = crate_root.join("ui");
        let mut files = Vec::new();
        slint_files(&ui_root, &mut files);
        assert!(
            files.len() > 25,
            "scans every kit / model / shells file, found {}",
            files.len()
        );

        let tokens = ui_root.join("tokens");
        let fonts = ui_root.join("fonts");
        let mut hex_in_palette = false;
        let mut font_files = 0;
        for path in &files {
            let rel = path
                .strip_prefix(crate_root)
                .expect("relative")
                .display()
                .to_string();
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if path.starts_with(&fonts) {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if ext == "ttf" {
                    let family = name.split('-').next().unwrap_or("");
                    assert!(
                        fonts.join(format!("{family}-OFL.txt")).is_file(),
                        "{rel}: a bundled font needs its OFL licence beside it"
                    );
                    font_files += 1;
                } else {
                    assert!(
                        name.ends_with("-OFL.txt"),
                        "{rel}: ui/fonts holds fonts and their licences only"
                    );
                }
                continue;
            }
            assert!(
                !matches!(ext, "ttf" | "otf" | "woff" | "woff2"),
                "{rel}: fonts live in ui/fonts only"
            );
            assert_eq!(ext, "slint", "{rel}: ui/ holds only .slint sources");
            let text = std::fs::read_to_string(path).expect("read slint file");
            let in_tokens = path.starts_with(&tokens);
            for (idx, raw_line) in text.lines().enumerate() {
                let code = raw_line.split("//").next().unwrap_or("");
                let at = format!("{rel}:{}", idx + 1);
                if in_tokens {
                    hex_in_palette |= code.contains('#') && rel.ends_with("palette.slint");
                    assert!(
                        !code.contains('#') || rel.ends_with("palette.slint"),
                        "{at}: only tokens/palette.slint may hold #hex colours"
                    );
                } else {
                    assert!(
                        !code.contains('#'),
                        "{at}: raw #hex colour outside tokens/ (use Surface tokens)"
                    );
                }
                assert!(
                    !code.contains("@linear-gradient"),
                    "{at}: gradients are banned"
                );
                assert!(
                    !code.contains("@radial-gradient"),
                    "{at}: gradients are banned"
                );
                assert!(
                    !code.contains("drop-shadow"),
                    "{at}: drop-shadow is banned (panels are flat, bordered with `line`)"
                );
                if let Some(after) = code.split("border-radius:").nth(1) {
                    let token = after.split([';', '}']).next().unwrap_or("").trim();
                    if let Some(px) = token.strip_suffix("px") {
                        let px: f32 = px
                            .trim()
                            .parse()
                            .unwrap_or_else(|_| panic!("{at}: border-radius must be a literal px"));
                        assert!(
                            px <= 4.0,
                            "{at}: border-radius {px}px exceeds the 4px `radius-control` cap"
                        );
                    } else {
                        panic!("{at}: border-radius must be a literal 0px..=4px, found `{token}`");
                    }
                }
            }
        }
        assert!(hex_in_palette, "palette.slint defines the colours");
        assert_eq!(font_files, 7, "the seven bundled brand faces");
    }

    /// INVARIANT (#405): `ui/tokens/palette.slint` is generated from `brand/tokens.json`, the single
    /// source of the Boxon design system. A hand edit or a token change without regeneration fails here.
    #[test]
    fn palette_matches_brand_tokens() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let out = std::process::Command::new("python3")
            .arg(repo.join("brand/gen_tokens_slint.py"))
            .arg("--check")
            .output()
            .expect("python3 runs brand/gen_tokens_slint.py");
        assert!(
            out.status.success(),
            "palette.slint is stale: run `python3 brand/gen_tokens_slint.py` ({})",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }

    #[test]
    /// INVARIANT (#405): amber fills mark the one primary action (`button.slint`) and the mark's top
    /// face (`mark.slint`); the amber `focus` ring is drawn only by `focus.slint` (and a TextField's
    /// editing border); scarlet `brand-x` only by the wordmark. Never a warning or status colour.
    fn amber_is_limited_to_primary_action_focus_and_brand() {
        let allowed = ["button.slint", "mark.slint"];
        let focus_allowed = ["focus.slint", "text_field.slint"];
        let ui_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("ui");
        let mut files = Vec::new();
        slint_files(&ui_root.join("kit"), &mut files);
        slint_files(&ui_root.join("shells"), &mut files);
        slint_files(&ui_root.join("model"), &mut files);
        for path in files {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let text = std::fs::read_to_string(&path).expect("read slint file");
            let uses = |needle: &str| {
                text.lines()
                    .any(|l| l.split("//").next().unwrap_or("").contains(needle))
            };
            assert!(
                !(uses("Surface.signal") || uses("Palette.signal")) || allowed.contains(&name),
                "{name}: amber outside the allowed set"
            );
            assert!(
                !uses("Surface.focus") || focus_allowed.contains(&name),
                "{name}: the focus colour outside the focus ring"
            );
            assert!(
                !uses("Surface.brand-x") || name == "wordmark.slint",
                "{name}: scarlet is only the wordmark's X"
            );
        }
    }

    #[test]
    fn gamepad_nav_startup_with_compact_layout_does_not_oscillate_or_drop_nodes() {
        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        let state = app.global::<AppState>();
        state.set_hero_title("Sample Title".into());
        state.set_library_titles(model(vec![LibraryTitle {
            id: "t1".into(),
            title: "Sample Title".into(),
            status: "Ready".into(),
            selected: true,
            cover: slint::Image::default(),
            has_cover: false,
        }]));
        state.set_tune_sections(model(model::tune_sections(model::TuneOptions::default())));
        state.set_system_sections(model(model::system_sections(
            model::SystemOptions::default(),
        )));

        // Mirror live startup with a connected controller: gamepad/keyboard nav active BEFORE show.
        let mode = app.global::<Mode>();
        mode.set_gamepad_nav(true);
        mode.set_keyboard_nav(true);

        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let binding = NavBinding::wire(&app, nav.clone());
        binding.engine().borrow_mut().request_focus("library.primary");
        binding.invalidate();

        // Start at a compact height where Scroller.height < 2*pad + Focus.height (initial layout
        // transient on Wayland/winit), then resize to normal 960x600.
        window.set_size(slint::PhysicalSize::new(960, 100));
        app.show().expect("show");
        render_app(&window, 960, 100);
        binding.pump(&app, Duration::from_millis(16));
        render_app(&window, 960, 100);

        window.set_size(slint::PhysicalSize::new(960, 600));
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 960, 600);
        }

        // All Library anchors must remain registered after phase-2 epoch resettle.
        assert!(
            binding.engine().borrow().node_count() >= 8,
            "Library anchors must survive compact startup + epoch rebuilds"
        );
        assert_eq!(binding.engine().borrow().focused(), Some("library.primary"));
        assert!(app.global::<Focus>().get_visible());

        // Directional and tab navigation must work cleanly.
        let moved = binding.input(&app, NavInput::Right);
        assert!(
            matches!(moved, NavOutcome::Moved(_)),
            "Right from library.primary must move focus, got {moved:?}"
        );
        assert_eq!(
            binding.input(&app, NavInput::NextTab),
            NavOutcome::Route(UiRoute::Tune)
        );
        for _ in 0..2 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 960, 600);
        }
        assert!(binding.engine().borrow().node("tune.fps-limit").is_some());
    }

    #[test]
    fn initial_keyboard_focus_field_editing_and_sheet_close_refocus_375() {
        use slint::platform::WindowEvent;

        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        let state = app.global::<AppState>();
        state.set_hero_title("Sample Title".into());
        state.set_library_titles(model(vec![LibraryTitle {
            id: "t1".into(),
            title: "Sample Title".into(),
            status: "Ready".into(),
            selected: true,
            cover: slint::Image::default(),
            has_cover: false,
        }]));
        state.set_tune_sections(model(model::tune_sections(model::TuneOptions::default())));
        state.set_system_sections(model(model::system_sections(
            model::SystemOptions::default(),
        )));

        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let binding = NavBinding::wire(&app, nav.clone());

        window.set_size(slint::PhysicalSize::new(960, 600));
        app.show().expect("show");
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 960, 600);
        }

        // (1) First key press right after launch must move focus without Tab or click.
        let initial = app.global::<Focus>().get_current().to_string();
        assert!(!initial.is_empty(), "initial focus node must be populated");
        window.dispatch_event(WindowEvent::KeyPressed {
            text: Key::DownArrow.into(),
        });
        window.dispatch_event(WindowEvent::KeyReleased {
            text: Key::DownArrow.into(),
        });
        let after_down = app.global::<Focus>().get_current().to_string();
        assert_ne!(
            after_down, initial,
            "first DownArrow after launch must move Focus.current without Tab or click"
        );

        // (2) Open preset-save sheet, focus TextField, Confirm lets us type, Escape leaves field.
        state.set_sheet(SheetKind::PresetSave);
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 960, 600);
        }
        binding
            .engine()
            .borrow_mut()
            .request_focus("preset.save.name");
        binding.pump(&app, Duration::from_millis(16));
        render_app(&window, 960, 600);
        assert_eq!(app.global::<Focus>().get_current().as_str(), "preset.save.name");

        window.dispatch_event(WindowEvent::KeyPressed {
            text: Key::Return.into(),
        });
        window.dispatch_event(WindowEvent::KeyReleased {
            text: Key::Return.into(),
        });
        render_app(&window, 960, 600);

        for ch in ["a", "b", "c"] {
            window.dispatch_event(WindowEvent::KeyPressed { text: ch.into() });
            window.dispatch_event(WindowEvent::KeyReleased { text: ch.into() });
        }
        render_app(&window, 960, 600);
        assert_eq!(
            state.get_input_text().as_str(),
            "abc",
            "Confirm on a field node must focus its TextInput so typing updates input-text"
        );

        // First Escape leaves the field without closing the sheet.
        window.dispatch_event(WindowEvent::KeyPressed {
            text: Key::Escape.into(),
        });
        window.dispatch_event(WindowEvent::KeyReleased {
            text: Key::Escape.into(),
        });
        render_app(&window, 960, 600);
        assert_eq!(
            state.get_sheet(),
            SheetKind::PresetSave,
            "first Escape from a focused TextField must leave the field, not close the sheet"
        );

        // After leaving the field, arrow keys navigate the sheet again.
        window.dispatch_event(WindowEvent::KeyPressed {
            text: Key::DownArrow.into(),
        });
        window.dispatch_event(WindowEvent::KeyReleased {
            text: Key::DownArrow.into(),
        });
        assert_eq!(
            app.global::<Focus>().get_current().as_str(),
            "preset.save.submit"
        );

        // (3) Re-enter each text-field sheet (preset-save, preset-import, report-problem),
        // focus its TextInput, then close the sheet; keyboard nav must keep working immediately.
        for (sheet_kind, field_id) in [
            (SheetKind::PresetSave, "preset.save.name"),
            (SheetKind::PresetImport, "import.path"),
            (SheetKind::ReportProblem, "report.text"),
            (SheetKind::ExtraArgs, "dev.extra-args.input"),
        ] {
            state.set_sheet(sheet_kind);
            for _ in 0..3 {
                binding.pump(&app, Duration::from_millis(16));
                render_app(&window, 960, 600);
            }
            binding.engine().borrow_mut().request_focus(field_id);
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 960, 600);
            window.dispatch_event(WindowEvent::KeyPressed {
                text: Key::Return.into(),
            });
            window.dispatch_event(WindowEvent::KeyReleased {
                text: Key::Return.into(),
            });
            render_app(&window, 960, 600);
            assert_eq!(
                app.global::<Focus>().get_editing_field().as_str(),
                field_id,
                "{sheet_kind:?} field {field_id} must own text focus after Confirm"
            );

            state.set_sheet(SheetKind::None);
            for _ in 0..3 {
                binding.pump(&app, Duration::from_millis(16));
                render_app(&window, 960, 600);
            }
            let after_close = app.global::<Focus>().get_current().to_string();
            window.dispatch_event(WindowEvent::KeyPressed {
                text: Key::RightArrow.into(),
            });
            window.dispatch_event(WindowEvent::KeyReleased {
                text: Key::RightArrow.into(),
            });
            if app.global::<Focus>().get_current().as_str() == after_close.as_str() {
                window.dispatch_event(WindowEvent::KeyPressed {
                    text: Key::DownArrow.into(),
                });
                window.dispatch_event(WindowEvent::KeyReleased {
                    text: Key::DownArrow.into(),
                });
            }
            assert_ne!(
                app.global::<Focus>().get_current().as_str(),
                after_close.as_str(),
                "keyboard nav must work immediately after closing {sheet_kind:?}"
            );
        }

        // (4) OverlayWindow also has initial keyboard focus on its root FocusScope.
        let (overlay, ov_window) =
            headless_window(OverlayWindow::new).expect("instantiate OverlayWindow headless");
        overlay.global::<Mode>().set_overlay(true);
        overlay.global::<OverlayState>().set_items(model(model::overlay_items()));
        let ov_nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let ov_binding = NavBinding::wire(&overlay, ov_nav);
        ov_window.set_size(slint::PhysicalSize::new(520, 1080));
        overlay.show().expect("show overlay");
        for _ in 0..3 {
            ov_binding.pump(&overlay, Duration::from_millis(16));
            render_app(&ov_window, 520, 1080);
        }
        let ov_initial = overlay.global::<Focus>().get_current().to_string();
        ov_window.dispatch_event(WindowEvent::KeyPressed {
            text: Key::DownArrow.into(),
        });
        ov_window.dispatch_event(WindowEvent::KeyReleased {
            text: Key::DownArrow.into(),
        });
        assert_ne!(
            overlay.global::<Focus>().get_current().as_str(),
            ov_initial.as_str(),
            "OverlayWindow first DownArrow must move focus without Tab or click"
        );
    }

    #[test]
    fn toast_renders_above_open_sheet_scrim_and_undo_is_clickable_383() {
        use slint::platform::{PointerEventButton, WindowEvent};
        use slint::LogicalPosition;

        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        window.set_size(slint::PhysicalSize::new(960, 600));
        let state = app.global::<AppState>();
        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let binding = NavBinding::wire(&app, nav.clone());

        let undo_clicks: Rc<RefCell<u32>> = Rc::default();
        {
            let undo_clicks = undo_clicks.clone();
            state.on_toast_undo(move || *undo_clicks.borrow_mut() += 1);
        }

        // Open a sheet (which draws a 72% full-window scrim) and show an undoable toast.
        state.set_sheet(SheetKind::Saves);
        state.set_toast_message("Deleted preset.".into());
        state.set_toast_undoable(true);
        state.set_toast_shown(true);
        app.show().expect("show app");
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 960, 600);
        }

        // Locate the reported `toast.undo` node; it must remain active while the sheet is open.
        let click_pos = {
            let nav_ref = nav.borrow();
            let n = nav_ref
                .node("toast.undo")
                .expect("toast.undo node must be active while sheet is open");
            LogicalPosition::new(n.x + n.w * 0.5, n.y + n.h * 0.5)
        };
        window.dispatch_event(WindowEvent::PointerMoved {
            position: click_pos,
        });
        window.dispatch_event(WindowEvent::PointerPressed {
            position: click_pos,
            button: PointerEventButton::Left,
        });
        window.dispatch_event(WindowEvent::PointerReleased {
            position: click_pos,
            button: PointerEventButton::Left,
        });
        render_app(&window, 960, 600);

        assert_eq!(
            *undo_clicks.borrow(),
            1,
            "clicking Toast Undo above an open sheet must trigger toast-undo"
        );
        assert_eq!(
            state.get_sheet(),
            SheetKind::Saves,
            "clicking Toast Undo must not hit the sheet scrim and close the sheet"
        );
    }

    #[test]
    fn setting_row_hold_forwards_node_id_and_selector_arrows_meet_hit_min_385() {
        let setting_row = include_str!("../ui/kit/setting_row.slint");
        assert!(
            setting_row.contains("if root.kind == SettingKind.hold: HoldButton")
                && setting_row.contains("node-id: root.node-id;"),
            "SettingRow HoldButton must forward root.node-id so hold fill mirrors Focus.hold-progress"
        );
        let selector = include_str!("../ui/kit/selector.slint");
        assert!(
            !selector.contains("width: Scale.u * 6"),
            "Selector arrow TouchAreas must not be narrower than Scale.hit-min"
        );
        // Both arrows are instances of the one `Arrow` TouchArea component (#405), so the width
        // rule is checked on that component and on its two uses.
        let arrow = selector
            .split("component Arrow inherits TouchArea {")
            .nth(1)
            .and_then(|rest| rest.split("\n}").next())
            .expect("Selector defines its Arrow TouchArea component");
        assert!(
            arrow.contains("width: Scale.hit-min;"),
            "Selector arrow TouchAreas must use Scale.hit-min"
        );
        assert_eq!(
            selector.matches("        Arrow {").count(),
            2,
            "Both Selector arrows must be Arrow TouchAreas"
        );
        let dev_ids: Vec<String> = model::system_sections(model::SystemOptions {
            developer: true,
            ..Default::default()
        })
        .into_iter()
        .flat_map(|s| s.items.iter().map(|i| i.id.to_string()).collect::<Vec<_>>())
        .collect();
        assert!(
            !dev_ids.iter().any(|id| id == "dev.raw-gpu"),
            "duplicate dev.raw-gpu control must stay removed (#385)"
        );
    }

    #[test]
    fn library_hero_and_title_tile_render_synthetic_cover_artwork_358() {
        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        window.set_size(slint::PhysicalSize::new(960, 600));
        let state = app.global::<AppState>();
        state.set_hero_title("Sample Title".into());

        // Synthesize a distinct magenta-cyan test cover image (no binary asset fixture on disk).
        let mut buf = slint::SharedPixelBuffer::<slint::Rgba8Pixel>::new(32, 32);
        for px in buf.make_mut_slice() {
            *px = slint::Rgba8Pixel::new(0x12, 0xd4, 0xee, 0xff);
        }
        let img = slint::Image::from_rgba8(buf);

        // Baseline render without artwork.
        state.set_hero_has_cover(false);
        state.set_library_titles(model(vec![LibraryTitle {
            id: "t1".into(),
            title: "Sample Title".into(),
            status: "Shaders ready".into(),
            selected: true,
            cover: slint::Image::default(),
            has_cover: false,
        }]));
        app.show().expect("show app");
        let without_art = render_app(&window, 960, 600);

        // Render with synthetic artwork in both hero and TitleTile.
        state.set_hero_cover(img.clone());
        state.set_hero_has_cover(true);
        state.set_library_titles(model(vec![LibraryTitle {
            id: "t1".into(),
            title: "Sample Title".into(),
            status: "Shaders ready".into(),
            selected: true,
            cover: img,
            has_cover: true,
        }]));
        let with_art = render_app(&window, 960, 600);

        let count_cyan = |pixels: &[slint::platform::software_renderer::PremultipliedRgbaColor]| {
            pixels
                .iter()
                .filter(|p| p.red < 0x40 && p.green > 0xb0 && p.blue > 0xc0)
                .count()
        };
        assert_eq!(count_cyan(&without_art), 0, "baseline render must not have synthetic cyan");
        let art_pixels = count_cyan(&with_art);
        // Hero slot (~144x144) + TitleTile slot (~64x64) should contribute thousands of cyan pixels.
        assert!(
            art_pixels > 10_000,
            "expected synthetic cover artwork to render in hero and TitleTile slots, got {art_pixels} cyan pixels"
        );
    }

    #[test]
    fn accessibility_tree_exposes_roles_labels_and_actions_for_kit_controls_386() {
        use slint::ComponentHandle;
        use slint::private_unstable_api::re_exports::{
            AccessibilityAction, AccessibleRole, AccessibleStringProperty, ItemTreeNode,
            ItemTreeRc, ItemTreeWeak, SharedString, WindowInner, vtable,
        };

        #[derive(Clone)]
        struct A11yNode {
            tree: ItemTreeRc,
            index: u32,
            role: AccessibleRole,
            label: Option<String>,
            value: Option<String>,
            checked: Option<String>,
            selected: Option<String>,
            live: Option<String>,
            id: Option<String>,
        }

        fn str_prop(
            tree: &ItemTreeRc,
            index: u32,
            prop: AccessibleStringProperty,
        ) -> Option<String> {
            let mut out = SharedString::new();
            let ok = vtable::VRc::borrow_pin(tree)
                .as_ref()
                .accessible_string_property(index, prop, &mut out);
            ok.then(|| out.to_string())
        }

        fn walk_a11y(tree: &ItemTreeRc, out: &mut Vec<A11yNode>) {
            let comp = vtable::VRc::borrow_pin(tree);
            let nodes = comp.as_ref().get_item_tree();
            for (idx, node) in nodes.iter().enumerate() {
                match node {
                    ItemTreeNode::Item { is_accessible, .. } => {
                        if *is_accessible {
                            let i = idx as u32;
                            let role = comp.as_ref().accessible_role(i);
                            if role != AccessibleRole::None {
                                out.push(A11yNode {
                                    tree: tree.clone(),
                                    index: i,
                                    role,
                                    label: str_prop(tree, i, AccessibleStringProperty::Label),
                                    value: str_prop(tree, i, AccessibleStringProperty::Value),
                                    checked: str_prop(tree, i, AccessibleStringProperty::Checked),
                                    selected: str_prop(
                                        tree,
                                        i,
                                        AccessibleStringProperty::ItemSelected,
                                    ),
                                    live: str_prop(tree, i, AccessibleStringProperty::LiveRegion),
                                    id: str_prop(tree, i, AccessibleStringProperty::Id),
                                });
                            }
                        }
                    }
                    ItemTreeNode::DynamicTree { index, .. } => {
                        let range = comp.as_ref().get_subtree_range(*index);
                        for sub in range.start..range.end {
                            let mut child = ItemTreeWeak::default();
                            comp.as_ref().get_subtree(*index, sub, &mut child);
                            if let Some(child_rc) = child.upgrade() {
                                walk_a11y(&child_rc, out);
                            }
                        }
                    }
                }
            }
        }

        fn invoke_action(node: &A11yNode, action: AccessibilityAction) {
            vtable::VRc::borrow_pin(&node.tree)
                .as_ref()
                .accessibility_action(node.index, &action);
        }

        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        window.set_size(slint::PhysicalSize::new(1280, 800));
        let state = app.global::<AppState>();

        let navigated = Rc::new(RefCell::new(Vec::<UiRoute>::new()));
        let activated = Rc::new(RefCell::new(Vec::<String>::new()));
        let stepped = Rc::new(RefCell::new(Vec::<(String, i32)>::new()));
        let held = Rc::new(RefCell::new(Vec::<String>::new()));
        {
            let navigated = navigated.clone();
            state.on_route_changed(move |r| navigated.borrow_mut().push(r));
        }
        {
            let activated = activated.clone();
            state.on_activate(move |id| activated.borrow_mut().push(id.to_string()));
        }
        {
            let stepped = stepped.clone();
            state.on_step(move |id, d| stepped.borrow_mut().push((id.to_string(), d)));
        }
        {
            let held = held.clone();
            state.on_hold_confirmed(move |id| held.borrow_mut().push(id.to_string()));
        }

        // Populate Library + Toast + Tune controls.
        state.set_route(UiRoute::Library);
        state.set_hero_title("Sample Title".into());
        state.set_library_titles(model(vec![LibraryTitle {
            id: "t1".into(),
            title: "Sample Title".into(),
            status: "Shaders ready".into(),
            selected: true,
            cover: slint::Image::default(),
            has_cover: false,
        }]));
        state.set_toast_shown(true);
        state.set_toast_message("Saved".into());
        state.set_toast_undoable(true);
        app.show().expect("show app");
        render_app(&window, 1280, 800);

        let root_tree = WindowInner::from_pub(app.window()).component();
        let mut nodes = Vec::new();
        walk_a11y(&root_tree, &mut nodes);

        // Spine Tabs + Library TitleTile + Toast.
        let tune_tab = nodes
            .iter()
            .find(|n| n.role == AccessibleRole::Tab && n.label.as_deref() == Some("Tune"))
            .expect("Spine Tune tab must expose AccessibleRole::Tab");
        let library_tab = nodes
            .iter()
            .find(|n| n.role == AccessibleRole::Tab && n.label.as_deref() == Some("Library"))
            .expect("Spine Library tab must expose AccessibleRole::Tab");
        assert_eq!(library_tab.selected.as_deref(), Some("true"));
        invoke_action(tune_tab, AccessibilityAction::Default);
        assert_eq!(navigated.borrow().as_slice(), &[UiRoute::Tune]);

        let title_tile = nodes
            .iter()
            .find(|n| n.role == AccessibleRole::Button && n.id.as_deref() == Some("title.t1"))
            .expect("Library TitleTile must expose AccessibleRole::Button");
        assert_eq!(title_tile.label.as_deref(), Some("Sample Title"));
        invoke_action(title_tile, AccessibilityAction::Default);
        assert_eq!(activated.borrow().as_slice(), &["title.t1"]);

        let toast_node = nodes
            .iter()
            .find(|n| n.role == AccessibleRole::Text && n.live.as_deref() == Some("polite"))
            .expect("Toast must expose a polite live region");
        assert_eq!(toast_node.label.as_deref(), Some("Saved"));

        // Switch to Tune route with Selector, Toggle, and Hold rows.
        state.set_route(UiRoute::Tune);
        state.set_tune_sections(model(vec![SettingSection {
            id: "display".into(),
            title: "Display".into(),
            collapsible: false,
            open: true,
            items: model(vec![
                SettingItem {
                    id: "tune.fps".into(),
                    label: "Frame rate limit".into(),
                    consequence: "Caps frame pacing".into(),
                    kind: SettingKind::Selector,
                    value_label: "60 fps".into(),
                    index: 1,
                    count: 3,
                    checked: false,
                    disabled: false,
                    disabled_reason: "".into(),
                    action_label: "".into(),
                    tone: StatusTone::None,
                },
                SettingItem {
                    id: "tune.vsync".into(),
                    label: "VSync".into(),
                    consequence: "Prevents tearing".into(),
                    kind: SettingKind::Toggle,
                    value_label: "".into(),
                    index: 0,
                    count: 0,
                    checked: true,
                    disabled: false,
                    disabled_reason: "".into(),
                    action_label: "".into(),
                    tone: StatusTone::None,
                },
                SettingItem {
                    id: "tune.reset".into(),
                    label: "Reset defaults".into(),
                    consequence: "Restores stock values".into(),
                    kind: SettingKind::Hold,
                    value_label: "".into(),
                    index: 0,
                    count: 0,
                    checked: false,
                    disabled: false,
                    disabled_reason: "".into(),
                    action_label: "Reset".into(),
                    tone: StatusTone::None,
                },
            ]),
        }]));
        render_app(&window, 1280, 800);

        nodes.clear();
        walk_a11y(&root_tree, &mut nodes);

        let selector = nodes
            .iter()
            .find(|n| {
                n.role == AccessibleRole::Spinbox && n.label.as_deref() == Some("Frame rate limit")
            })
            .expect("Selector must expose AccessibleRole::Spinbox with row label");
        assert_eq!(selector.value.as_deref(), Some("60 fps"));
        invoke_action(selector, AccessibilityAction::Increment);
        invoke_action(selector, AccessibilityAction::Decrement);
        assert_eq!(
            stepped.borrow().as_slice(),
            &[("tune.fps".to_string(), 1), ("tune.fps".to_string(), -1)]
        );

        let toggle = nodes
            .iter()
            .find(|n| n.role == AccessibleRole::Switch && n.label.as_deref() == Some("VSync"))
            .expect("Toggle must expose AccessibleRole::Switch with row label");
        assert_eq!(toggle.checked.as_deref(), Some("true"));
        invoke_action(toggle, AccessibilityAction::Default);
        assert!(
            activated.borrow().iter().any(|id| id == "tune.vsync"),
            "Toggle default action must fire AppState.activate(tune.vsync)"
        );

        let hold_btn = nodes
            .iter()
            .find(|n| {
                n.role == AccessibleRole::Button
                    && n.label.as_deref() == Some("Reset defaults: Hold to Reset")
            })
            .expect("HoldButton must expose AccessibleRole::Button with contextual hold label");
        invoke_action(hold_btn, AccessibilityAction::Default);
        assert_eq!(held.borrow().as_slice(), &["tune.reset"]);

        // Bundled UI fonts and OFL licenses are imported in both app.slint and overlay.slint (#386, #405).
        let app_slint = include_str!("../ui/shells/app.slint");
        let overlay_slint = include_str!("../ui/shells/overlay.slint");
        for font in [
            "Inter-Medium.ttf",
            "Inter-SemiBold.ttf",
            "Inter-Bold.ttf",
            "BarlowCondensed-Bold.ttf",
            "BarlowCondensed-ExtraBold.ttf",
            "JetBrainsMono-SemiBold.ttf",
            "JetBrainsMono-Bold.ttf",
        ] {
            assert!(
                app_slint.contains(font) && overlay_slint.contains(font),
                "bundled font {font} must be imported in both app.slint and overlay.slint"
            );
        }
    }

    #[test]
    fn save_card_hides_empty_secondary_button_preflight_rebuilds_nav_and_hold_ids_unique_433() {
        use slint::ComponentHandle;
        use slint::private_unstable_api::re_exports::{
            AccessibleStringProperty, ItemRc, WindowInner,
        };

        assert!(install_headless_platform());
        let (app, window) = headless_window(BoxonApp::new).expect("instantiate BoxonApp headless");
        let state = app.global::<AppState>();
        state.set_hero_title("Sample Title".into());
        state.set_library_titles(model(vec![LibraryTitle {
            id: "t1".into(),
            title: "Sample Title".into(),
            status: "Ready".into(),
            selected: true,
            cover: slint::Image::default(),
            has_cover: false,
        }]));
        state.set_system_sections(model(model::system_sections(
            model::SystemOptions::default(),
        )));

        let nav: SharedNav = Rc::new(RefCell::new(NavEngine::new()));
        let binding = NavBinding::wire(&app, nav.clone());
        window.set_size(slint::PhysicalSize::new(1280, 720));
        app.show().expect("show");

        // (1) Preflight banner visibility changes must trigger a NavEngine rebuild via
        // `BoxonApp::structure_signature` so hidden banner nodes never remain orphaned.
        state.set_preflight_visible(true);
        state.set_preflight_title("Low map count".into());
        state.set_preflight_copy_label("Copy fix".into());
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 1280, 720);
        }
        assert!(binding.engine().borrow().node("preflight.dismiss").is_some());
        assert!(binding.engine().borrow().node("preflight.copy-fix").is_some());

        state.set_preflight_visible(false);
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 1280, 720);
        }
        assert!(
            binding.engine().borrow().node("preflight.dismiss").is_none(),
            "hiding preflight banner must rebuild NavEngine and drop preflight.dismiss (#433)"
        );

        // (2) Backup SaveCards with empty secondary_label must not mount a ghost `.secondary` node.
        state.set_saves(model(vec![
            SaveItem {
                id: "slot:s1".into(),
                title: "Slot 1".into(),
                when: "Just now".into(),
                meta: "10 KB".into(),
                primary_label: "Back up".into(),
                secondary_label: "Export".into(),
                can_delete: true,
            },
            SaveItem {
                id: "bak:b1".into(),
                title: "Backup 1".into(),
                when: "Just now".into(),
                meta: "1 slot".into(),
                primary_label: "Restore".into(),
                secondary_label: "".into(),
                can_delete: true,
            },
        ]));
        state.set_sheet(SheetKind::Saves);
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 1280, 720);
        }
        assert!(
            binding.engine().borrow().node("saves.save.slot:s1.secondary").is_some(),
            "slot card with secondary_label must expose .secondary node"
        );
        assert!(
            binding.engine().borrow().node("saves.save.bak:b1.secondary").is_none(),
            "backup card with empty secondary_label must not mount ghost .secondary node (#433)"
        );

        // (3) SettingRow + embedded HoldButton must never emit duplicate non-empty accessible-id.
        state.set_sheet(SheetKind::None);
        state.set_route(UiRoute::System);
        for _ in 0..3 {
            binding.pump(&app, Duration::from_millis(16));
            render_app(&window, 1280, 720);
        }
        let mut seen_ids = std::collections::HashSet::new();
        let mut duplicates = Vec::new();
        let mut visit = |item: ItemRc| {
            let mut stack = vec![item];
            while let Some(cur) = stack.pop() {
                if let Some(id) = cur.accessible_string_property(AccessibleStringProperty::Id)
                    && !id.is_empty()
                    && !seen_ids.insert(id.to_string())
                {
                    duplicates.push(id.to_string());
                }
                let mut child = cur.first_child();
                while let Some(c) = child {
                    let next = c.next_sibling();
                    stack.push(c);
                    child = next;
                }
            }
        };
        let root_tree = WindowInner::from_pub(app.window()).component();
        visit(ItemRc::new(root_tree, 0));
        assert!(
            duplicates.is_empty(),
            "AccessKit tree must not contain duplicate non-empty accessible-ids, got {duplicates:?} (#433)"
        );
    }
}

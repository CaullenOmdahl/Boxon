//! Boxon Revision 3 design tokens, palette, and custom widgets matching `brand/tokens.json` & `boards/ui.css`.

use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, Response, RichText, Stroke, Vec2,
};

/// Active visual palette resolved for either Pit Wall (dark) or Daylight (light).
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub dark: bool,
    pub ground: Color32,
    pub panel: Color32,
    pub well: Color32,
    pub line: Color32,
    pub line_control: Color32,
    pub ink: Color32,
    pub ink_muted: Color32,
    pub signal: Color32,
    pub signal_text: Color32,
    pub on_signal: Color32,
    pub brand_x: Color32,
    pub mark_left: Color32,
    pub mark_right: Color32,
    pub series_cpu: Color32,
    pub series_gpu: Color32,
    pub series_sync: Color32,
    pub status_ok: Color32,
    pub status_fault: Color32,
}

impl Palette {
    pub fn from_dark(dark: bool) -> Self {
        if dark {
            Self {
                dark: true,
                ground: Color32::from_rgb(0x0b, 0x0d, 0x12),
                panel: Color32::from_rgb(0x14, 0x17, 0x1f),
                well: Color32::from_rgb(0x0b, 0x0d, 0x12),
                line: Color32::from_rgb(0x26, 0x2c, 0x3a),
                line_control: Color32::from_rgb(0x5b, 0x65, 0x79),
                ink: Color32::from_rgb(0xf6, 0xf8, 0xfa),
                ink_muted: Color32::from_rgb(0xb8, 0xc1, 0xd1),
                signal: Color32::from_rgb(0xf5, 0x9e, 0x0b),
                signal_text: Color32::from_rgb(0xf5, 0x9e, 0x0b),
                on_signal: Color32::from_rgb(0x0b, 0x0d, 0x12),
                brand_x: Color32::from_rgb(0xff, 0x24, 0x00),
                mark_left: Color32::from_rgb(0xb8, 0xc1, 0xd1),
                mark_right: Color32::from_rgb(0x5b, 0x65, 0x79),
                series_cpu: Color32::from_rgb(0x60, 0xa5, 0xfa),
                series_gpu: Color32::from_rgb(0x2d, 0xd4, 0xbf),
                series_sync: Color32::from_rgb(0xc0, 0x84, 0xfc),
                status_ok: Color32::from_rgb(0x4a, 0xde, 0x80),
                status_fault: Color32::from_rgb(0xfb, 0x71, 0x85),
            }
        } else {
            Self {
                dark: false,
                ground: Color32::from_rgb(0xf3, 0xf5, 0xf8),
                panel: Color32::WHITE,
                well: Color32::from_rgb(0xec, 0xef, 0xf4),
                line: Color32::from_rgb(0xd5, 0xda, 0xe3),
                line_control: Color32::from_rgb(0x7a, 0x85, 0x99),
                ink: Color32::from_rgb(0x0b, 0x0d, 0x12),
                ink_muted: Color32::from_rgb(0x4a, 0x54, 0x66),
                signal: Color32::from_rgb(0xf5, 0x9e, 0x0b),
                signal_text: Color32::from_rgb(0xb4, 0x53, 0x09),
                on_signal: Color32::from_rgb(0x0b, 0x0d, 0x12),
                brand_x: Color32::from_rgb(0xe0, 0x20, 0x1b),
                mark_left: Color32::from_rgb(0x4a, 0x54, 0x66),
                mark_right: Color32::from_rgb(0x0b, 0x0d, 0x12),
                series_cpu: Color32::from_rgb(0x1d, 0x4e, 0xd8),
                series_gpu: Color32::from_rgb(0x0f, 0x76, 0x6e),
                series_sync: Color32::from_rgb(0x7e, 0x22, 0xce),
                status_ok: Color32::from_rgb(0x15, 0x80, 0x3d),
                status_fault: Color32::from_rgb(0xbe, 0x12, 0x3c),
            }
        }
    }
}

/// Applies Boxon tokens onto `egui::Context` style and visuals.
pub fn apply_theme(ctx: &egui::Context, p: &Palette) {
    let egui_theme = if p.dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    };
    ctx.set_theme(egui_theme);
    let mut style = (*ctx.style_of(egui_theme)).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(14.0, 9.0);
    style.spacing.interact_size = Vec2::new(40.0, 32.0);

    let mut visuals = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    visuals.panel_fill = p.ground;
    visuals.window_fill = p.panel;
    visuals.extreme_bg_color = p.well;
    visuals.faint_bg_color = p.well;
    visuals.override_text_color = Some(p.ink);
    visuals.selection.bg_fill = p.signal;
    visuals.selection.stroke = Stroke::new(1.0, p.on_signal);

    let r = CornerRadius::same(4);
    visuals.widgets.noninteractive.bg_fill = p.panel;
    visuals.widgets.noninteractive.weak_bg_fill = p.panel;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.noninteractive.corner_radius = r;

    visuals.widgets.inactive.bg_fill = p.well;
    visuals.widgets.inactive.weak_bg_fill = p.well;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.line_control);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.inactive.corner_radius = r;

    visuals.widgets.hovered.bg_fill = p.panel;
    visuals.widgets.hovered.weak_bg_fill = p.panel;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.5, p.ink);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.ink);
    visuals.widgets.hovered.corner_radius = r;

    visuals.widgets.active.bg_fill = p.signal;
    visuals.widgets.active.weak_bg_fill = p.signal;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5, p.signal);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, p.on_signal);
    visuals.widgets.active.corner_radius = r;

    style.visuals = visuals;
    ctx.set_style_of(egui_theme, style);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Info,
    Ok,
    Warn,
    Fault,
    Signal,
}

impl Tone {
    fn color(self, p: &Palette) -> Color32 {
        match self {
            Self::Info => p.series_cpu,
            Self::Ok => p.status_ok,
            Self::Warn => p.signal_text,
            Self::Fault => p.status_fault,
            Self::Signal => p.signal,
        }
    }
}

/// Paints the isometric Boxon cube mark + `BO[X]ON` wordmark (`brand/logos/boxon-mark.svg`).
pub fn paint_boxon_brand(ui: &mut egui::Ui, p: &Palette) {
    ui.horizontal(|ui| {
        let size = Vec2::splat(28.0);
        let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
        let pt = |x: f32, y: f32| {
            Pos2::new(
                rect.left() + (x / 48.0) * rect.width(),
                rect.top() + (y / 48.0) * rect.height(),
            )
        };
        let painter = ui.painter();
        painter.add(egui::Shape::convex_polygon(
            vec![pt(24.0, 1.0), pt(44.0, 12.0), pt(24.0, 23.0), pt(4.0, 12.0)],
            p.signal,
            Stroke::NONE,
        ));
        painter.add(egui::Shape::convex_polygon(
            vec![pt(4.0, 17.0), pt(24.0, 28.0), pt(24.0, 47.0), pt(4.0, 36.0)],
            p.mark_left,
            Stroke::NONE,
        ));
        painter.add(egui::Shape::convex_polygon(
            vec![
                pt(24.0, 28.0),
                pt(44.0, 17.0),
                pt(44.0, 36.0),
                pt(24.0, 47.0),
            ],
            p.mark_right,
            Stroke::NONE,
        ));

        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(
            RichText::new("BO")
                .size(22.0)
                .strong()
                .color(p.ink),
        );
        ui.label(
            RichText::new("X")
                .size(22.0)
                .strong()
                .color(p.brand_x),
        );
        ui.label(
            RichText::new("ON")
                .size(22.0)
                .strong()
                .color(p.ink),
        );
    });
}

/// Renders a high-contrast square-corner panel matching `.panel` in `ui.css`.
pub fn panel_frame(p: &Palette) -> Frame {
    Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.0, p.line))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::same(16))
}

/// Renders a status pill (`bx-pill--ok` / `--signal` / `--fault`).
pub fn status_pill(ui: &mut egui::Ui, p: &Palette, tone: Tone, text: &str) -> Response {
    let accent = tone.color(p);
    let bg = accent.gamma_multiply(if p.dark { 0.16 } else { 0.12 });
    let frame = Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, accent))
        .corner_radius(CornerRadius::ZERO)
        .inner_margin(Margin::symmetric(8, 3));
    frame
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let (dot_rect, _) =
                    ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
                ui.painter().rect_filled(dot_rect, 0.0, accent);
                ui.label(
                    RichText::new(text)
                        .size(12.0)
                        .strong()
                        .color(if tone == Tone::Fault {
                            accent
                        } else {
                            p.ink
                        }),
                )
            })
            .inner
        })
        .inner
}

/// Circular `i` tooltip button implementing "plain language first; technical context on hover".
pub fn info_tip(ui: &mut egui::Ui, p: &Palette, tip_text: &str) {
    let btn = egui::Button::new(
        RichText::new("i")
            .monospace()
            .strong()
            .size(11.0)
            .color(p.ink_muted),
    )
    .fill(Color32::TRANSPARENT)
    .stroke(Stroke::new(1.0, p.line_control))
    .corner_radius(CornerRadius::same(12))
    .min_size(Vec2::splat(22.0));
    ui.add(btn).on_hover_text(tip_text);
}

/// Prominent primary button (`.btn-primary`: `ink` fill, `ground` ink).
pub fn primary_button(ui: &mut egui::Ui, p: &Palette, text: &str) -> Response {
    let btn = egui::Button::new(
        RichText::new(text)
            .size(15.0)
            .strong()
            .color(p.ground),
    )
    .fill(p.ink)
    .stroke(Stroke::new(1.0, p.ink))
    .corner_radius(CornerRadius::same(4))
    .min_size(Vec2::new(112.0, 38.0));
    ui.add(btn)
}

/// Secondary button (`.btn-secondary`).
pub fn secondary_button(ui: &mut egui::Ui, p: &Palette, text: &str) -> Response {
    let btn = egui::Button::new(RichText::new(text).size(13.0).strong().color(p.ink))
        .fill(p.well)
        .stroke(Stroke::new(1.0, p.line_control))
        .corner_radius(CornerRadius::same(4))
        .min_size(Vec2::new(44.0, 34.0));
    ui.add(btn)
}

/// Accent danger/stop button for cancelling an active launch or warm task.
pub fn stop_button(ui: &mut egui::Ui, p: &Palette, text: &str) -> Response {
    let btn = egui::Button::new(
        RichText::new(text)
            .size(14.0)
            .strong()
            .color(Color32::WHITE),
    )
    .fill(p.status_fault)
    .stroke(Stroke::new(1.0, p.status_fault))
    .corner_radius(CornerRadius::same(4))
    .min_size(Vec2::new(84.0, 38.0));
    ui.add(btn)
}

/// Renders a notice strip with a 3 px colored left stripe (`.notice`).
pub fn notice_banner(ui: &mut egui::Ui, p: &Palette, tone: Tone, prefix: &str, body: &str) {
    let accent = tone.color(p);
    let inner = Frame::new()
        .fill(p.well)
        .stroke(Stroke::new(1.0, p.line))
        .inner_margin(Margin {
            left: 16,
            right: 12,
            top: 10,
            bottom: 10,
        })
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(prefix)
                        .strong()
                        .size(13.0)
                        .color(if tone == Tone::Fault {
                            accent
                        } else {
                            p.ink
                        }),
                );
                ui.label(RichText::new(body).size(13.0).color(p.ink));
            });
        })
        .response
        .rect;
    let stripe = Rect::from_min_max(
        inner.left_top(),
        Pos2::new(inner.left() + 3.0, inner.bottom()),
    );
    ui.painter().rect_filled(stripe, 0.0, accent);
}

/// Visual keyboard cap badge (`.keycap`).
pub fn keycap(ui: &mut egui::Ui, p: &Palette, label: &str) {
    Frame::new()
        .fill(p.panel)
        .stroke(Stroke::new(1.2, p.ink_muted))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(label)
                    .monospace()
                    .strong()
                    .size(11.0)
                    .color(p.ink),
            );
        });
}

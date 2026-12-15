//! Rasterization for the F10 / View+Menu configuration overlay and corner Mini-HUD.
//!
//! Renders into a caller-owned `Vec<u32>` scratch buffer (premultiplied RGBA8) so hot frames when
//! closed do zero work and zero allocations, and open/Mini-HUD frames reuse the same buffer.

use super::overlay::{draw_text, fill_rect, premul, scale, stroke_rect};
use crate::config_overlay::{MenuSnapshot, MiniHudMode, Tab, VISIBLE_ROWS};

/// Telemetry snapshot displayed in the corner Mini-HUD.
#[derive(Clone, Copy, Default)]
pub struct HudStats {
    pub fps: f32,
    pub avg_fps: f32,
    pub p99_fps: f32,
    pub frame_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
    pub vram_used_mb: u64,
    pub vram_budget_mb: u64,
    pub vram_peak_mb: u64,
}

/// Renders the corner Mini-HUD into `px` (cleared and resized as needed), returning
/// `(x, y, width, height)` in window coordinates, or `None` if `Off` or window too small.
pub fn render_mini_hud(
    mode: MiniHudMode,
    stats: HudStats,
    frame_hist: &[f32],
    ew: u32,
    eh: u32,
    px: &mut Vec<u32>,
) -> Option<(u32, u32, u32, u32)> {
    if mode == MiniHudMode::Off {
        return None;
    }
    let s = scale(eh);
    let pad = 4 * s;
    let line_h = 9 * s;
    let margin = eh / 40;

    if mode == MiniHudMode::Compact {
        let mut line = format!(
            "{:.1} FPS  {:.1}ms  P99 {:.1}ms  VRAM {:.1}/{:.1}G",
            stats.fps,
            stats.frame_ms,
            stats.p99_ms,
            stats.vram_used_mb as f32 / 1024.0,
            stats.vram_budget_mb as f32 / 1024.0,
        );
        if let Some(gov) = crate::config_overlay::governor_hud_summary() {
            line.push_str("  ");
            line.push_str(&gov);
        }
        let pw = line.chars().count() as u32 * 6 * s + 2 * pad;
        let ph = line_h + 2 * pad;
        if pw + margin > ew || ph + margin > eh {
            return None;
        }
        px.clear();
        px.resize((pw * ph) as usize, premul(12, 15, 22, 205));
        stroke_rect(px, pw, ph, 0, 0, pw, ph, s, premul(90, 145, 220, 210));
        draw_text(px, pw, ph, pad, pad, s, &line, premul(236, 242, 250, 245));
        return Some((margin, margin, pw, ph));
    }

    // Detailed live telemetry card: FPS/1% lows, 120-frame frametime graph, VRAM bar, active settings.
    let gov_line = crate::config_overlay::governor_hud_summary();
    let cols = 42u32;
    let header_h = 12 * s;
    let graph_h = 28 * s;
    let vram_bar_h = 4 * s;
    let extra_gov_h = if gov_line.is_some() { line_h } else { 0 };
    let pw = (cols * 6 * s + 2 * pad).min(ew.saturating_sub(margin));
    let ph = (header_h + pad + line_h * 2 + 2 * s + graph_h + 4 * s + line_h + vram_bar_h + 4 * s + line_h + extra_gov_h + pad)
        .min(eh.saturating_sub(margin));
    if pw < 24 * s || ph < header_h + graph_h + 20 * s || pw + margin > ew || ph + margin > eh {
        return None;
    }

    let bg = premul(12, 15, 22, 215);
    let border = premul(90, 145, 220, 220);
    let header_bg = premul(22, 28, 40, 235);
    let text_col = premul(236, 242, 250, 245);
    let dim_col = premul(160, 174, 196, 225);
    let accent_col = premul(130, 210, 255, 250);
    let green = premul(74, 222, 128, 245);
    let amber = premul(251, 191, 36, 245);
    let red = premul(251, 113, 133, 245);

    px.clear();
    px.resize((pw * ph) as usize, bg);
    fill_rect(px, pw, ph, 0, 0, pw, header_h, header_bg);
    stroke_rect(px, pw, ph, 0, 0, pw, ph, s, border);

    // Header
    draw_text(px, pw, ph, pad, 2 * s, s, "BOXON LIVE", accent_col);
    let mode_tag = format!(
        "{}x{} {}",
        ew,
        eh,
        crate::config_overlay::present_mode().label().to_ascii_uppercase()
    );
    let tag_w = (mode_tag.chars().count() as u32) * 6 * s;
    let tag_x = pw.saturating_sub(pad + tag_w);
    if tag_x > pad + 11 * 6 * s {
        draw_text(px, pw, ph, tag_x, 2 * s, s, &mode_tag, dim_col);
    }

    // FPS / Avg / 1% Low + MS / P99 / Max
    let mut y = header_h + pad;
    let fps_col = if stats.fps >= 55.0 {
        green
    } else if stats.fps >= 30.0 {
        amber
    } else {
        red
    };
    let fps_line = format!(
        "FPS {:5.1}  AVG {:5.1}  1% {:5.1}",
        stats.fps, stats.avg_fps, stats.p99_fps
    );
    draw_text(px, pw, ph, pad, y, s, &fps_line, fps_col);
    y += line_h;

    let ms_line = format!(
        "MS {:5.2}   P99 {:5.1}  MAX {:5.1}",
        stats.frame_ms, stats.p99_ms, stats.max_ms
    );
    draw_text(px, pw, ph, pad, y, s, &ms_line, text_col);
    y += line_h + 2 * s;

    // 120-frame rolling frametime graph with 16.7 ms (60 FPS) & 33.3 ms (30 FPS) reference lines
    let graph_w = pw.saturating_sub(2 * pad);
    if graph_w > 4 * s && graph_h > 4 * s {
        let gx = pad;
        let gy = y;
        fill_rect(px, pw, ph, gx, gy, graph_w, graph_h, premul(8, 10, 15, 230));
        stroke_rect(px, pw, ph, gx, gy, graph_w, graph_h, 1, premul(55, 70, 95, 210));

        let inner_x = gx + 1;
        let inner_y = gy + 1;
        let inner_w = graph_w.saturating_sub(2);
        let inner_h = graph_h.saturating_sub(2);
        let ceil_ms = stats.max_ms.clamp(50.0, 100.0);

        for (ref_ms, ref_col) in [
            (16.67f32, premul(74, 222, 128, 70)),
            (33.33f32, premul(251, 191, 36, 70)),
        ] {
            if ref_ms < ceil_ms && inner_h > 2 {
                let h_px = ((ref_ms / ceil_ms) * inner_h as f32).round() as u32;
                let ry = inner_y + inner_h.saturating_sub(h_px.max(1));
                fill_rect(px, pw, ph, inner_x, ry, inner_w, 1, ref_col);
            }
        }

        if !frame_hist.is_empty() && inner_w > 0 && inner_h > 0 {
            let bar_w = (inner_w / 120).max(1);
            let max_bars = (inner_w / bar_w) as usize;
            let take_n = frame_hist.len().min(max_bars);
            let slice = &frame_hist[frame_hist.len() - take_n..];
            let start_x = inner_x + inner_w.saturating_sub(take_n as u32 * bar_w);
            let fill_w = if bar_w > 1 { bar_w - 1 } else { 1 };
            for (i, &dt) in slice.iter().enumerate() {
                let frac = (dt / ceil_ms).clamp(0.0, 1.0);
                let bh = ((frac * inner_h as f32).round() as u32).max(1);
                let bx = start_x + i as u32 * bar_w;
                let by = inner_y + inner_h.saturating_sub(bh);
                let bar_col = if dt <= 16.7 {
                    green
                } else if dt <= 33.3 {
                    amber
                } else {
                    red
                };
                fill_rect(px, pw, ph, bx, by, fill_w, bh, bar_col);
            }
        }
    }
    y += graph_h + 4 * s;

    // VRAM usage + bar
    let vram_line = format!(
        "VRAM {} / {} MiB  PK {}",
        stats.vram_used_mb, stats.vram_budget_mb, stats.vram_peak_mb
    );
    draw_text(px, pw, ph, pad, y, s, &vram_line, text_col);
    y += line_h;

    if graph_w > 4 * s {
        fill_rect(px, pw, ph, pad, y, graph_w, vram_bar_h, premul(24, 30, 44, 230));
        if stats.vram_budget_mb > 0 {
            let frac = (stats.vram_used_mb as f32 / stats.vram_budget_mb as f32).clamp(0.0, 1.0);
            let fill_w = ((frac * graph_w as f32).round() as u32).min(graph_w);
            let vram_col = if frac > 0.92 {
                red
            } else if frac > 0.80 {
                amber
            } else {
                premul(96, 165, 250, 240)
            };
            if fill_w > 0 {
                fill_rect(px, pw, ph, pad, y, fill_w, vram_bar_h, vram_col);
            }
        }
    }
    y += vram_bar_h + 4 * s;

    // Renderer settings footer
    let aniso = match crate::config_overlay::aniso_override() {
        4 => "4X",
        8 => "8X",
        16 => "16X",
        _ => "OFF",
    };
    let sh = crate::config_overlay::sharpen();
    let sharp = if sh <= 0.05 {
        "OFF".to_owned()
    } else {
        format!("{sh:.1}")
    };
    let footer = format!(
        "AF {}  SHARP {}  DETILE {}M",
        aniso,
        sharp,
        crate::config_overlay::refresh_mb()
    );
    draw_text(px, pw, ph, pad, y, s, &footer, dim_col);
    if let Some(gov) = gov_line {
        y += line_h;
        draw_text(px, pw, ph, pad, y, s, &gov, accent_col);
    }

    Some((margin, margin, pw, ph))
}

/// Renders the 3-tab configuration overlay into `px` (reusing allocation), returning
/// `(x, y, width, height)` centered in `(ew, eh)`.
pub fn render_menu(
    snap: &MenuSnapshot,
    ew: u32,
    eh: u32,
    px: &mut Vec<u32>,
) -> Option<(u32, u32, u32, u32)> {
    if !snap.open {
        return None;
    }
    let s = scale(eh);
    let cols = 64u32;
    let pw = (cols * 6 * s + 16 * s).min(ew.saturating_sub(8));
    let header_h = 26 * s;
    let tab_h = 14 * s;
    let row_h = 11 * s;
    let visible = snap.rows.len().clamp(1, VISIBLE_ROWS);
    let footer_h = 22 * s;
    let ph = (header_h + tab_h + visible as u32 * row_h + footer_h + 8 * s).min(eh.saturating_sub(8));
    if pw < 120 || ph < 80 {
        return None;
    }

    let bg = premul(15, 18, 25, 225);
    let border = premul(95, 155, 235, 235);
    let header_bg = premul(24, 30, 44, 240);
    let tab_active = premul(52, 92, 152, 240);
    let tab_idle = premul(26, 32, 46, 220);
    let sel_bg = premul(46, 82, 136, 230);
    let fg = premul(236, 242, 250, 250);
    let dim = premul(165, 178, 198, 220);
    let accent = premul(130, 210, 255, 250);
    let restart_col = premul(245, 185, 85, 245);

    px.clear();
    px.resize((pw * ph) as usize, bg);

    fill_rect(px, pw, ph, 0, 0, pw, header_h, header_bg);
    draw_text(
        px,
        pw,
        ph,
        8 * s,
        6 * s,
        s,
        "BOXON QUALITY & GRAPHICS OVERLAY",
        accent,
    );
    let header_hint = if snap.last_input_keyboard {
        "F10 / Esc: Close   Tab: Switch Tab   F8: Controls"
    } else {
        "View+Menu / F10: Close   LB/RB: Switch Tab"
    };
    draw_text(
        px,
        pw,
        ph,
        8 * s,
        16 * s,
        s,
        header_hint,
        dim,
    );

    // Tabs bar
    let tab_y = header_h + 2 * s;
    let tab_w = (pw - 16 * s) / 3;
    for (idx, tab) in [Tab::Renderer, Tab::Display, Tab::ExternalConfig].iter().enumerate() {
        let tx = 8 * s + idx as u32 * tab_w;
        let bg_c = if *tab == snap.tab { tab_active } else { tab_idle };
        fill_rect(px, pw, ph, tx, tab_y, tab_w.saturating_sub(2 * s), tab_h, bg_c);
        draw_text(
            px,
            pw,
            ph,
            tx + 4 * s,
            tab_y + 3 * s,
            s,
            tab.title(),
            if *tab == snap.tab { fg } else { dim },
        );
    }

    // Visible rows
    let list_y = tab_y + tab_h + 4 * s;
    let end = (snap.scroll + VISIBLE_ROWS).min(snap.rows.len());
    for (vis_idx, row_idx) in (snap.scroll..end).enumerate() {
        let row = &snap.rows[row_idx];
        let ry = list_y + vis_idx as u32 * row_h;
        let is_sel = row_idx == snap.selected;
        if is_sel {
            fill_rect(px, pw, ph, 6 * s, ry, pw - 12 * s, row_h - s, sel_bg);
        }
        let prefix = if is_sel { "> " } else { "  " };
        let label = format!("{prefix}{}", row.label);
        draw_text(px, pw, ph, 8 * s, ry + 2 * s, s, &label, if is_sel { fg } else { dim });

        let val_str = if row.restart_required {
            format!("< {} > [Restart]", row.value)
        } else {
            format!("< {} >", row.value)
        };
        let val_w = val_str.chars().count() as u32 * 6 * s;
        let vx = pw.saturating_sub(val_w + 10 * s);
        let vcol = if row.restart_required { restart_col } else { accent };
        draw_text(px, pw, ph, vx, ry + 2 * s, s, &val_str, vcol);
    }

    // Footer / status
    let fy = ph.saturating_sub(footer_h);
    fill_rect(px, pw, ph, 0, fy, pw, footer_h, header_bg);
    let scroll_hint = if snap.last_input_keyboard {
        if snap.rows.len() > VISIBLE_ROWS {
            format!(
                "Row {}/{}  Arrows:Nav  Left/Right:Adjust  Enter:Apply  Esc:Close",
                snap.selected + 1,
                snap.rows.len()
            )
        } else {
            "Arrows:Nav  Left/Right:Adjust  Enter:Apply  Esc:Close".to_owned()
        }
    } else if snap.rows.len() > VISIBLE_ROWS {
        format!(
            "Row {}/{}  D-Pad:Nav  Left/Right:Adjust  A:Apply",
            snap.selected + 1,
            snap.rows.len()
        )
    } else {
        "D-Pad:Nav  Left/Right:Adjust  A:Apply  B:Close".to_owned()
    };
    draw_text(px, pw, ph, 8 * s, fy + 3 * s, s, &scroll_hint, dim);
    if let Some(status) = &snap.status {
        draw_text(px, pw, ph, 8 * s, fy + 12 * s, s, status, restart_col);
    }

    stroke_rect(px, pw, ph, 0, 0, pw, ph, s, border);
    let x = (ew - pw) / 2;
    let y = (eh - ph) / 2;
    Some((x, y, pw, ph))
}

/// Live keycap labels shown in the toggleable Control Legend HUD (`F8`, #515).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlLegendLabels {
    pub mv: String,
    pub look: String,
    pub rt: String,
    pub lt: String,
    pub a: String,
    pub b: String,
    pub x: String,
    pub y: String,
    pub l3: String,
    pub r3: String,
    pub lb: String,
    pub rb: String,
    pub menu: String,
    pub view: String,
}

impl Default for ControlLegendLabels {
    fn default() -> Self {
        Self {
            mv: "W/A/S/D".into(),
            look: "Mouse".into(),
            rt: "LMB".into(),
            lt: "RMB".into(),
            a: "Space".into(),
            b: "C".into(),
            x: "R".into(),
            y: "F".into(),
            l3: "LShift".into(),
            r3: "V".into(),
            lb: "Q".into(),
            rb: "E".into(),
            menu: "Esc".into(),
            view: "Tab".into(),
        }
    }
}

/// Parses per-button keycap labels published in `BOXON_PROMPT_STYLE_FILE` (`key=value` lines),
/// falling back to Universal PC defaults for any omitted key (#515).
pub fn parse_legend_labels_from_prompt_file(content: &str) -> ControlLegendLabels {
    let mut out = ControlLegendLabels::default();
    for line in content.lines() {
        let Some((k, v)) = line.trim().split_once('=') else {
            continue;
        };
        let v = v.trim();
        if v.is_empty() {
            continue;
        }
        match k.trim() {
            "Move" => out.mv = v.to_owned(),
            "Look" => out.look = v.to_owned(),
            "RT" => out.rt = v.to_owned(),
            "LT" => out.lt = v.to_owned(),
            "A" => out.a = v.to_owned(),
            "B" => out.b = v.to_owned(),
            "X" => out.x = v.to_owned(),
            "Y" => out.y = v.to_owned(),
            "L3" => out.l3 = v.to_owned(),
            "R3" => out.r3 = v.to_owned(),
            "LB" => out.lb = v.to_owned(),
            "RB" => out.rb = v.to_owned(),
            "Menu" => out.menu = v.to_owned(),
            "View" => out.view = v.to_owned(),
            _ => {}
        }
    }
    out
}

fn load_control_legend_labels() -> ControlLegendLabels {
    let Some(path) = std::env::var_os("BOXON_PROMPT_STYLE_FILE").filter(|p| !p.is_empty()) else {
        return ControlLegendLabels::default();
    };
    match std::fs::read_to_string(path) {
        Ok(text) => parse_legend_labels_from_prompt_file(&text),
        Err(_) => ControlLegendLabels::default(),
    }
}

/// Renders the compact toggleable on-screen KB+M Control Legend card (`F8`, #515) anchored at the
/// bottom-left corner so it never overlaps the top-left Mini-HUD or right-edge Quick Menu.
pub fn render_control_legend(
    ew: u32,
    eh: u32,
    px: &mut Vec<u32>,
) -> Option<(u32, u32, u32, u32)> {
    let labels = load_control_legend_labels();
    render_control_legend_with(&labels, ew, eh, px)
}

/// Deterministic variant of [`render_control_legend`] taking explicit keycap labels.
pub fn render_control_legend_with(
    labels: &ControlLegendLabels,
    ew: u32,
    eh: u32,
    px: &mut Vec<u32>,
) -> Option<(u32, u32, u32, u32)> {
    let s = scale(eh);
    let lines = [
        "KB+M CONTROLS   (F8:Hide  F6:Cursor  [/]:Sens  F10:Menu)".to_owned(),
        format!(
            "[MOVE] {}  [LOOK] {}  [RT] {}  [LT] {}",
            labels.mv, labels.look, labels.rt, labels.lt
        ),
        format!(
            "[A] {}  [B] {}  [X] {}  [Y] {}  [L3] {}  [R3] {}",
            labels.a, labels.b, labels.x, labels.y, labels.l3, labels.r3
        ),
        format!(
            "[LB] {}  [RB] {}  [MENU] {}  [VIEW] {}",
            labels.lb, labels.rb, labels.menu, labels.view
        ),
    ];
    let max_cols = lines
        .iter()
        .map(|l| l.chars().count() as u32)
        .max()
        .unwrap_or(48);
    let pad = 6 * s;
    let line_h = 10 * s;
    let pw = (max_cols * 6 * s + pad * 2).min(ew.saturating_sub(16));
    let ph = (lines.len() as u32 * line_h + pad * 2).min(eh.saturating_sub(16));
    if pw < 80 || ph < 32 {
        return None;
    }

    let bg = premul(12, 16, 22, 208);
    let border = premul(80, 140, 215, 220);
    let accent = premul(130, 210, 255, 250);
    let fg = premul(236, 242, 250, 245);

    px.clear();
    px.resize((pw * ph) as usize, bg);
    stroke_rect(px, pw, ph, 0, 0, pw, ph, s, border);

    for (idx, line) in lines.iter().enumerate() {
        let col = if idx == 0 { accent } else { fg };
        draw_text(px, pw, ph, pad, pad + idx as u32 * line_h, s, line, col);
    }

    let margin = 12 * s;
    let x = margin.min(ew.saturating_sub(pw));
    let y = eh.saturating_sub(ph + margin);
    Some((x, y, pw, ph))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config_overlay::{MenuRow, Tab};

    #[test]
    fn renders_menu_and_mini_hud_without_overflow() {
        let snap = MenuSnapshot {
            open: true,
            tab: Tab::Renderer,
            selected: 0,
            scroll: 0,
            rows: vec![
                MenuRow { label: "Present Mode".into(), value: "Immediate".into(), restart_required: false },
                MenuRow { label: "Output Res".into(), value: "1920x1080".into(), restart_required: true },
            ],
            status: Some("No external config schema loaded".into()),
            epoch: 1,
            last_input_keyboard: true,
        };
        let mut px = Vec::new();
        let rect = render_menu(&snap, 1920, 1080, &mut px).unwrap();
        assert_eq!(px.len(), (rect.2 * rect.3) as usize);
        assert!(rect.0 + rect.2 <= 1920);
        assert!(rect.1 + rect.3 <= 1080);

        let hist = [14.2f32, 16.6, 22.4, 38.0, 15.1];
        let stats = HudStats {
            fps: 60.0,
            avg_fps: 56.2,
            p99_fps: 26.3,
            frame_ms: 16.7,
            p99_ms: 38.0,
            max_ms: 38.0,
            vram_used_mb: 4096,
            vram_budget_mb: 16384,
            vram_peak_mb: 4608,
        };
        let hud = render_mini_hud(MiniHudMode::Detailed, stats, &hist, 1920, 1080, &mut px).unwrap();
        assert_eq!(px.len(), (hud.2 * hud.3) as usize);
        let compact = render_mini_hud(MiniHudMode::Compact, stats, &hist, 1920, 1080, &mut px).unwrap();
        assert_eq!(px.len(), (compact.2 * compact.3) as usize);
        assert!(render_mini_hud(MiniHudMode::Off, HudStats::default(), &hist, 1920, 1080, &mut px).is_none());
    }

    #[test]
    fn control_legend_parses_prompt_file_and_renders_within_bounds_515() {
        let parsed = parse_legend_labels_from_prompt_file(
            "style=kbm\npreference=auto\nslot0=kbm\nMove=Z/Q/S/D\nRT=LMB\nLT=RMB\nA=Space\nB=LCtrl\n",
        );
        assert_eq!(parsed.mv, "Z/Q/S/D");
        assert_eq!(parsed.b, "LCtrl");
        assert_eq!(parsed.x, "R"); // untouched default

        let mut px = Vec::new();
        let rect = render_control_legend_with(&parsed, 1920, 1080, &mut px).unwrap();
        assert_eq!(px.len(), (rect.2 * rect.3) as usize);
        assert!(rect.0 + rect.2 <= 1920);
        assert!(rect.1 + rect.3 <= 1080);
        assert!(rect.1 > 540, "control legend should anchor at bottom-left");
    }
}

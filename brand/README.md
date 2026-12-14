# Boxon brand

Boxon's design system: colors, type, spacing, the mark, the telemetry
components used by status pages, docs and the HUD, and the app components of
the launcher, Leanback and the in-game Quick Menu (#405). The full brand book with
live previews is the Boxon design system artifact (private; ask the owner for
access).

## Files

| File | What |
| --- | --- |
| `tokens.json` | The single source: color (dark and light themes), type, spacing, radius, sizes, shell metrics and Quick Menu overlay values. |
| `tokens.css` | CSS custom properties and type classes, **generated** from `tokens.json`. |
| `gen_tokens_css.py` | Regenerates `tokens.css`. |
| `gen_tokens_slint.py` | Regenerates the app palette `crates/boxon-ui/ui/tokens/palette.slint`; `--check` fails if it is stale (the boxon-ui test `palette_matches_brand_tokens` runs it). |
| `gen_readme_assets.py` | Regenerates the dark (`Pit wall`) and light (`Daylight`) SVG panels in `brand/readme/` from `tokens.json`. |
| `readme/` | Self-contained SVG hero, split-telemetry pit wall, and divider rules embedded in `README.md` via `<picture>`. |
| `components.css` | Component classes (`bx-` prefix): telemetry (Panel, Readout, BudgetBar, RangeBand, FilterTab, StatusPill) and app (Button, HoldButton, Selector, Toggle, SettingRow, TextField, Sheet, Toast, HintBar, ProgressBar, TitleTile, SaveCard, Quick Menu). Loads Google Fonts; uses only token variables. The Slint kit follows the same specs. |
| `logos/` | Mark, wordmark, lockups and icons (see Logos). |

After editing `tokens.json`, run both generators:

```bash
python3 brand/gen_tokens_css.py && python3 brand/gen_tokens_slint.py
```

## Using it on a web page

```html
<link rel="stylesheet" href="brand/tokens.css">
<link rel="stylesheet" href="brand/components.css">
<body class="bx-page">
  <img class="bx-lockup__mark" src="brand/logos/boxon-mark.svg" alt="">
  <span class="bx-wordmark">BO<span class="bx-wordmark__x">X</span>ON</span>
</body>
```

Dark is the default theme. Set `data-theme="light"` on `<html>` for Daylight;
with no attribute, the viewer's `prefers-color-scheme` decides.

## Rules in brief

- Amber (`--signal`) is for the mark's top face, the frame-time target line
  and the selected filter. Use `--signal-text` for amber text.
- Series colors are fixed: `--series-cpu`, `--series-sync`, `--series-gpu`.
- Panels and tiles are square (`--radius-0`), bordered with `--line`, no shadows.
  Controls round to `--radius-control`.
- Titles: Barlow Condensed 800, uppercase. Values: JetBrains Mono, tabular figures.
- Status colors always come with words (`0 GPUVM faults`).
- One primary (amber) action per app view. Every control shows the same 2px
  `--focus` ring for mouse, keyboard and controller.
- Leanback and the Quick Menu are always dark.

## Logos

The mark is a thin amber layer floating above a box: the compatibility layer
on top of the console. The wordmark is BOXON in Barlow Condensed Bold, tracked
0.22em, with the X in scarlet (`--brand-x`). Letters are outlined, so the SVGs
need no font.

| File | Use |
| --- | --- |
| `logos/boxon-mark.svg` | The mark on dark grounds. Default. |
| `logos/boxon-mark-light.svg` | The mark on light grounds. |
| `logos/boxon-mark-mono-ink.svg` / `-mono-ground.svg` | One-color mark (light / dark ink), side faces split by a seam. Print, engraving, single-color overlays. |
| `logos/boxon-wordmark-dark.svg` / `-light.svg` | Name alone, for dark / light grounds. |
| `logos/boxon-lockup-horizontal-dark.svg` / `-light.svg` | Mark + name in a row. README banners, headers. |
| `logos/boxon-lockup-stacked-dark.svg` / `-light.svg` | Mark over name. Splash screens, square spaces. |
| `logos/boxon-icon-256.svg` | App icon: mark on a `panel` tile. Install as the hicolor scalable icon. |
| `logos/boxon-icon-32.svg` | 32 px app icon. |
| `logos/boxon-icon-16.svg` | 16 px icon drawn on its own pixel grid, no tile. |
| `logos/boxon-symbolic.svg` | Tray / panel icon, GTK symbolic (`#2e3436`, recolored by the theme). |

Rules:

- Scarlet is only ever the X. It is not a UI, data or status color; failures
  use the rose `--status-fault`.
- Minimum size: mark 16 px, wordmark 12 px cap height. Clear space: half the
  mark's width on every side.
- Don't rotate, recolor single faces, add gradients or shadows, or set the
  wordmark in another face.
- Never use console-maker logos, their controller glyph artwork or other
  third-party artwork. The app's input hints use Boxon's own drawn glyphs.

The wordmark is outlined from Barlow Condensed Bold (SIL Open Font License 1.1,
The Barlow Project Authors).

# Boxon Visual & Interaction Design Philosophy — "Pit wall"

Boxon has one design system for everything it draws: the website and README, the Desktop launcher, the 10-foot Leanback shell and the in-game Quick Menu (`#339`, `#405`). Its look comes from a race engineer's pit wall: dark instrument panels, condensed uppercase headings, monospaced numbers, and one amber signal color.

## 1. Visual Language: Pit wall

**One source.** `brand/tokens.json` holds every color, type style, spacing, size and overlay value.
- `brand/gen_tokens_css.py` generates `brand/tokens.css` for the web.
- `brand/gen_tokens_slint.py` generates `crates/boxon-ui/ui/tokens/palette.slint` for the app.

The boxon-ui unit test `palette_matches_brand_tokens` fails when the palette is stale. `surface.slint` maps the generated palette onto the app's semantic `Surface` tokens and picks the theme. Never write a color anywhere else. The browsable reference, with a live preview of every component, is the Boxon design system artifact.

- **Surfaces.**
  - `ground` is the page.
  - `panel` is a bordered view: 1px `line`, square corners, no shadows or gradients.
  - `well` is a recessed track or field.
  - `control-fill` is the resting fill of a secondary control.

  Desktop has a dark theme (default) and a light theme. **Leanback and the Quick Menu are always dark**, so bright TV and game scenes never blow out.
- **Color restraint.**
  - **Signal amber** marks one thing per screen: the primary action. Elsewhere it marks the mark's top face, the target line and the selected filter.
  - **Scarlet** (`brand-x`) is only ever the X in BOXON.
  - **Status** colors (`status-ok` green, `status-fault` rose) always come with words, and have separate light-theme values that pass 4.5:1.
  - Amber is never a warning color.
- **Type.**
  - Barlow Condensed 800, uppercase, for titles and panel headers.
  - Inter for labels and prose.
  - JetBrains Mono with tabular figures for every value.
- **One focus grammar.** Mouse, keyboard and controller all focus with the same visible indicator, and focus never shifts layout. It is a 2px `focus` ring at `focus-offset`.
- **Corners.** Panels and tiles are square (`radius-0`). Controls round to `radius-control` (4px).
- **Input glyphs.** The glyphs (`glyph.slint`) are Boxon's own drawn shapes, never a console maker's logo or artwork.
  - `Mode.gamepad-nav` stays separate from `Mode.keyboard-nav`. Gamepad navigation shows controller glyphs; keyboard navigation shows `Enter` / `Esc` / `Del` keycaps.
  - With `prompt_style = "auto"`, the glyph family follows the connected controller: PlayStation-style symbols, Nintendo positional or labelled `A/B/X/Y/L/R`, or `A/B/X/Y/LB/RB`.
- **Motion.** Motion is functional only: a sheet slides and the hold-to-confirm fill grows. Reduced motion removes slides but keeps progress visible.

### In the Slint app (#405)

The Slint UI (`crates/boxon-ui/ui/`) follows every rule above:

- **Colours** come only from `tokens/palette.slint`, which `brand/gen_tokens_slint.py` generates from `brand/tokens.json`. The test `palette_matches_brand_tokens` fails if the two drift.
- **Type** uses the bundled faces in `ui/fonts/` (Inter, Barlow Condensed, JetBrains Mono, all SIL OFL 1.1), compiled into the binary so the launcher and the headless Quick Menu renderer never depend on installed fonts. See [asset-policy.md](asset-policy.md#brand-typefaces).
- **Surfaces.** `Panel` (`kit/panel.slint`) is the one surface: `panel` fill, 1px `line` border, square corners, no shadow. Settings render as one bordered list with `line` dividers between rows.
- **Focus.** `FocusRing` (`kit/focus.slint`) is drawn once at the window root, around whichever control holds `Focus`. It is `focus-width` wide at `focus-offset` (2px on Desktop, scaled by 1.75 in Leanback), shows only during keyboard or controller use, and never moves layout. Hold progress is the HoldButton's own `status-fault` fill, not part of the ring.
- **Brand.** The Spine draws the real mark (`kit/mark.slint`) and the outlined wordmark (`kit/wordmark.slint`) from `brand/logos/`; the X is the only scarlet in the UI.
- **Scale.** Desktop controls are `control-height` (44px); Leanback multiplies every size by `lean-scale` and uses the TV safe area.

The crate test `pit_wall_slint_token_policy_enforced` keeps colours in the palette, bans gradients and shadows, caps `border-radius` at 4px and allows no file under `ui/` except Slint sources and the licensed fonts. `amber_is_limited_to_primary_action_focus_and_brand` keeps amber to the primary action, the focus ring and the mark, and scarlet to the wordmark. `xtask policy` applies the same rules to staged changes.

## 2. Three Shells, One Contract

| Shell | Trigger / Context | Navigation |
| --- | --- | --- |
| **Desktop** | Windowed desktop monitor (`--desktop` or `shell_mode = "desktop"`) | Mouse pointer + keyboard (`Tab`, arrows, `Enter`, `Esc`, `F1`) + optional controller |
| **Leanback** | 10-foot TV / Gamescope / handheld (`--leanback`, `--bigscreen`, `GAMESCOPE_WAYLAND_DISPLAY`, `STEAM_GAMEPADUI=1`) | Overscan safe zone (`safe-x`), larger scale ramp, gamepad bottom `HintBar`, automatic dark surface |
| **In-Game Quick Menu** | Guide button, 250 ms `View + Menu`, or `F10` during active gameplay | Offscreen headless Slint renderer (`overlay_worker.rs`) composited in linear light by `vkback` over `OverlayShm` |

- **One State Contract:** `AppState` and `OverlayState` (`crates/boxon-ui/ui/model/state.slint`) mirror Rust state outward and funnel pointer, keyboard, and gamepad events through a single `(activate, step, hold-confirmed)` path (`crates/boxon-ui/src/binding.rs`).
- **HDR Overlay Compositing:** `vkback` applies highlight roll-off clamped to `ui_nits / 10000.0` (PQ) and multiplies the underlying scene by `game_dim` (`0.25` HDR / `0.40` SDR) in `present_scale.comp` before blending the premultiplied menu plane (`blend.rs`), keeping menu typography crisp against specular peaks.
- **Process Supervision & Controller Hand-off:** When a game starts, `HostGamepad::set_suspended(true)` releases host controller handles exclusively to the title, and `ProcessSupervisor` (Unix `process_group(0)` + `PR_SET_PDEATHSIG(SIGKILL)`, Windows `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) guarantees zero orphan guest processes.

## 3. Simplicity & Safe Defaults

- **Progressive Disclosure ("5-Year-Old Test"):** Library opens directly on a single featured hero panel (`Prepare shaders`, `Continue`, `Presets`, `Saves`, `Title overrides`) and clean title shelf. Deep options stay behind explicit progressive disclosure (`Tune -> Advanced graphics`, `System -> Developer tools`, and right-edge `AppSheetHost` slide-overs).
- **Measured Auto-Tune:** Replaces arbitrary VRAM heuristics with a short headless Vulkan compute + copy throughput benchmark (`gpu::probe_gpu_throughput`) paired with `Smoothness (60 FPS)` or `Visuals (30 FPS)` goals and per-setting consequence readouts.
- **Portable Presets (`.boxon-preset.toml`):** Presets separate tuning fields from host-local paths/updates/bindings, validate compatibility warnings and diffs before import, support instant one-click export, and provide undoable delete/revert toasts.
- **Safe Save Management:** Dated snapshots (`pre-restore`, `pre-import`, `manual`, `overlay`) wrap every destructive save import or restore automatically inside `data/backups/`, with destructive deletes protected by 600 ms hold-to-confirm triggers (`NAV_CONFIRM_RELEASE` cancels mid-hold).
- **Signed Release Channels & Beta Promotion Rule:** Users pick **Stable** (`x.y.0`) or **Beta** (`x.y.z`) update channels backed by Ed25519-signed release manifests, SHA-256 verification, and 1-click rollback. Releases promote tested artifacts from Beta rather than rebuilding separately for production.
- **Private-Only Opt-In Screenshot Reporting:** Screenshot capture in `Report a problem` resets to **OFF** on every open (`SheetKind::ReportProblem` and `OverlayState.report_open`), triggers only on explicit user opt-in, stays strictly on encrypted private telemetry intake uploads (`submit_report_pure`), and is never written into offline `.tar.gz` bundles or public GitHub issue links.

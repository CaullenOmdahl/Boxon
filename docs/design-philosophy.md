# Boxon Visual & Interaction Design Philosophy — "Machined Case"

Boxon uses one unified visual and interaction language across its Desktop launcher, 10-foot Leanback shell, and in-game Quick Menu (`#339`), built natively in Rust and Slint (`crates/boxon-ui/` + `apps/boxon-gui/`).

## 1. Visual Language: Machined Case

- **Material & Surface Hierarchy:** Four neutral graphite levels (`ground`, `well`, `plate`, `raised`) plus hairline seams (`edge`). Light mode on Desktop swaps cleanly through semantic surface tokens (`crates/boxon-ui/ui/tokens/surface.slint`) while **Leanback and the In-Game Overlay are always dark** so bright TV/game scenes never blow out.
- **Cut-Corner Geometry (`NotchedPlate`):** Primary plates and interactive cards chamfer two opposing corners consistently, connecting the physical isometric cube mark directly to every surface without soft chrome gradients or glass blur.
- **Semantic Color Restraint:**
  - **Signal Amber** is reserved strictly for the primary action, the focused perimeter, the brand mark accent cube, and active Slider/Lid highlights.
  - **Silver Steel** marks active toggles, hardware-capability tags, and shader-preparing badges.
  - **Jade (`ok`) / Coral (`fault`)** indicate ready status and critical/destructive hold confirmations.
- **One Focus Grammar (`Lid`):** Whether driven by mouse hover, keyboard arrows, or D-pad/left-stick, focus draws an outward steel bracket/seam (`Lid`) around the active element without shifting layout geometry (`crates/boxon-ui/ui/kit/lid.slint`).
- **Adaptive Monochrome Input Glyphs (`glyph.slint`):** `Mode.gamepad-nav` stays separate from `Mode.keyboard-nav` so gamepad navigation renders controller glyphs while keyboard keys switch cleanly to `Enter` / `Esc` / `Del` keycaps. When `prompt_style = "auto"`, `BoxonApp` and `OverlayWindow` inspect the connected controller family (PlayStation monochrome `✕/○/□/△/L1/R1`, Nintendo positional or labeled `A/B/X/Y/L/R`, or Xbox `A/B/X/Y/LB/RB`).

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

- **Progressive Disclosure ("5-Year-Old Test"):** Library opens directly on a single featured hero plate (`Prepare shaders`, `Continue`, `Presets`, `Saves`, `Title overrides`) and clean title shelf. Deep options stay behind explicit progressive disclosure (`Tune -> Advanced graphics`, `System -> Developer tools`, and right-edge `AppSheetHost` slide-overs).
- **Measured Auto-Tune:** Replaces arbitrary VRAM heuristics with a short headless Vulkan compute + copy throughput benchmark (`gpu::probe_gpu_throughput`) paired with `Smoothness (60 FPS)` or `Visuals (30 FPS)` goals and per-setting consequence readouts.
- **Portable Presets (`.boxon-preset.toml`):** Presets separate tuning fields from host-local paths/updates/bindings, validate compatibility warnings and diffs before import, support instant one-click export, and provide undoable delete/revert toasts.
- **Safe Save Management:** Dated snapshots (`pre-restore`, `pre-import`, `manual`, `overlay`) wrap every destructive save import or restore automatically inside `data/backups/`, with destructive deletes protected by 600 ms hold-to-confirm triggers (`NAV_CONFIRM_RELEASE` cancels mid-hold).
- **Signed Release Channels & Beta Promotion Rule:** Users pick **Stable** (`x.y.0`) or **Beta** (`x.y.z`) update channels backed by Ed25519-signed release manifests, SHA-256 verification, and 1-click rollback. Releases promote tested artifacts from Beta rather than rebuilding separately for production.
- **Private-Only Opt-In Screenshot Reporting:** Screenshot capture in `Report a problem` resets to **OFF** on every open (`SheetKind::ReportProblem` and `OverlayState.report_open`), triggers only on explicit user opt-in, stays strictly on encrypted private telemetry intake uploads (`submit_report_pure`), and is never written into offline `.tar.gz` bundles or public GitHub issue links.

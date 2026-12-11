---
name: boxon-fast-loop
description: >-
  Accelerated build, visual validation, bisect, and benchmarking workflow for
  Boxon (`vkback`, `umem`, `boxon`, `vkshader`). Load whenever running
  iterative optimization loops, patchwork, visual/texture debugging, regression
  bisection, or benchmark sweeps.
---

# Boxon Fast Iteration & Visual Verification Loop

Follow this workflow during optimization loops, bug fixes, and regression triage
to avoid unnecessary rebuilds, blind counter-only runs, and shader-cache invalidation.

## 1. Component-Only Builds (Protect the Shader Cache)

Do **not** run `./tools/build-boxon-vulkan.sh` in the inner loop. Rebuilding
`translate-dir` changes its build fingerprint (`tr-<hash>.sqlite`), invalidating
cached shader translations (~25.8k shaders) and forcing a multi-minute
`vk-store warm` + `vk-store bake-pipelines` rebuild.

Each key's database is several GB, so `vk-store warm` keeps only the 4 most
recently used (`--keep N`, `--no-prune`); `vk-store prune --dry-run` previews.

Rebuild only the crate you changed:

- **`greenfield/vkback` or `greenfield/umem` only**:
  ```bash
  ./tools/build-boxon-vulkan.sh --vkback-only --fast   # inner-loop [profile.fast] (incremental opt-level 2)
  ./tools/build-boxon-vulkan.sh --vkback-only          # final --release build before benchmarks/PR
  ```
- **Windows PE / HLE / `crates/boxon-gpu-vk` only**:
  ```bash
  ./tools/build-boxon-vulkan.sh --boxon-only
  ```
- **`greenfield/vkshader` / translator changes only**:
  ```bash
  ./tools/build-boxon-vulkan.sh --shader-only
  VKB_TRANSLATE_DIR="$HOME/.cache/boxon-vulkan/bin/translate-dir" \
  VKB_DXIL_PROBE="$HOME/.cache/boxon-vulkan/bin/dxil-probe" \
    "$HOME/.cache/boxon-vulkan/bin/vk-store" warm
  VKB_TRANSLATE_DIR="$HOME/.cache/boxon-vulkan/bin/translate-dir" \
  VKB_DXIL_PROBE="$HOME/.cache/boxon-vulkan/bin/dxil-probe" \
    "$HOME/.cache/boxon-vulkan/bin/vk-store" bake-pipelines
  ```

### Fast Pre-Build Checks

`vkback`, `umem`, `frame`, `boxon-vkshader`, `vkback-unix`, and `translate-dir` are all members of the root `Cargo.toml` workspace:

```bash
cargo check -p vkback -p umem --locked
cargo test -p vkback --locked --test policy
cargo test -p vkback --locked --lib <filter>
```

Watch the non-test line caps enforced by `--test policy` (`lib.rs` <= 3310,
`live/execpar.rs` <= 1500). Put new helpers in focused modules or submodules.

## 2. Mandatory Visual + Log Smoke Gate (`./tools/smoke-gate.sh`)

Never stack multiple `vkback` slot, residency, fill, or descriptor PRs using
`vk.log` counters alone. Validate every change with the 1-command smoke gate:

```bash
./tools/smoke-gate.sh --fast                       # inner-loop incremental build + shot + texcheck (64)
./tools/smoke-gate.sh                              # final --release build + shot + texcheck (64)
./tools/smoke-gate.sh --no-build --rt-off          # skip rebuild, test RT off
./tools/smoke-gate.sh --fast --max-texcheck-diff 0 # fail on any non-dirty stale texture
```

`tools/smoke-gate.sh` boots headless, detects 3D world entry via
`pipelines built [3456][0-9]{3}`, captures a live screenshot via `shot.req`
(`world+25s` by default), runs `shot.texcheck` with `VKB_TEXCHECK_LIMIT=64`,
converts `.ppm` -> `.png`, and verifies `0` GPUVM faults/`DEVICE LOST`, `0`
dropped lists, `0` unresolved targets, and `texcheck` summary presence. Inspect
the resulting PNG (`/tmp/boxon-smoke-gate/shot-1.png`) via `read_file`.

### Validated Tool Caveats

- **`VKB_TEXCHECK_LIMIT` controls `shot.texcheck` speed:** Leaving it unset (`0`)
  reads back *every* shown GPU-filled texture in `256 MiB` batches (>35s in
  large scenes). Use `VKB_TEXCHECK_LIMIT=64` (the `smoke-gate.sh` default) for
  ~1s turnaround in fast loops, or `0` for a full exhaustiveness sweep.
- **Wait past menu/fade-in on custom runs:** Menu sits at `~2339` pipelines
  (`5` lists/frame); match `pipelines built [3456][0-9]{3}` and wait to
  `world+25s`/`+38s` before writing `1` to `shot.req`.
- **Offline `vk-replay` captures:** `BOXON_RECORD` file recording was removed on
  2026-11-29 (`crates/boxon-gpu-vk/src/record.rs`); do not assume `events.bin`
  captures exist unless explicitly created with a compatible capture tool.

## 3. Fast 2-Stage A/B Funnel & Benchmark Window Discipline

- **Avoid full sweeps during triage:** Use a 2-stage funnel to cut iteration time 3–5×:
  1. **Stage 1 (fast T2 kill-switch, ~90–120 s):** Run 1× `outside` with `./tools/bench-scenarios.sh --stage1 --no-build` (`series-x`, `300` settled frames with automatic frame-count early exit) — or `--world-secs 25 --window-frames 0` for cutscene-only streaming fixes — and check target counters (`vk.log` / `gpuprof`). For shader work, gate with offline `vk-xlcost` (`<2 s`) before any live run. If the kill switch fails to move, stop immediately.
  2. **Stage 2 (statistical confirm):** Only run `n=3..6` interleaved runs once Stage 1 shows a real signal. `smoke-gate.sh` automatically exits early once `WINDOW_FRAMES + 15` settled frames are captured (pass `--no-early-exit` to force full `--world-secs`), and `bench-scenarios.sh` reuses `wineserver` across multi-run sweeps (with guaranteed `wineserver -k` cleanup on exit).
  3. **In-session hot-toggle A/B:** For knobs that reload live (`overlay.conf` / runtime toggles like `vrs_mode` or `quad_sample_fades`), boot once and alternate ON/OFF windows in the same session to eliminate ~95 s/run boot overhead and boot-to-boot RNG variance.
- **Fast inner-loop CI:** Use `./tools/ci-local.sh --fast` during iteration (parallel Linux+Windows clippy + policy checks); run full `./tools/ci-local.sh` before merge.
- An empty save storage directory (`cloudcache/` and `cloudpers/` empty) boots
  into an opening **real-time cutscene** for >60s with heavy streaming camera
  cuts (`13.8 GB` texture refills in 60s), not settled gameplay.
- Use a playable checkpoint/save under `$BOXON_DATA_DIR` (or wait past intro
  handover) before timing 60s settled benchmarks.
- Warm any new preset's shaders/pipelines first and confirm
  `0 shaders translated in this run` in `vk.log`.

## 4. Regression Triage & Batching

- **Multi-commit visual or perf regression:** Use `git bisect run` with
  `smoke-gate.sh` (`--fast --no-texcheck --golden <ref.png> --max-diff 5.0`)
  rebuilding only `libvkback_unix.so` (~4–5 steps for ~20 commits) rather than
  reading diffs by hand:
  ```bash
  git bisect run ./tools/smoke-gate.sh --fast --no-texcheck --golden /tmp/good-shot.png --max-diff 5.0
  ```
- **Batch PR ceremony:** Iterate locally with fast checks + component builds +
  visual smoke gates. Run full unit/policy suites, 60s preset sweeps,
  `cargo xtask policy --staged`, and PR/merge only once visually and functionally
  verified.

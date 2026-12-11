# Release Benchmark Policy

Every tagged release (`v*`) must pass a full benchmark sweep across all four standard presets and update [README.md](../README.md) before the release tag is cut.

## Rule

1. **Release build only.** Run all benchmarks against the compiled `--release --locked` binary on Direct Vulkan (`vkback` + `umem`). Debug builds and non-Release optimization profiles do not qualify.
2. **All four presets required.** Measure `Bare`, `Series S`, `Series X`, and `Max` on the reference benchmark rig before cutting a `v*` tag.
3. **Update `README.md` before tagging.** Benchmark table rows and the frame time breakdown in [README.md](../README.md) must be updated and merged to `main` prior to tagging the release.
4. **Preserve asset policy.** Never reference third-party title names, benchmark target names, proprietary assets, or commit/PR harness noise in the policy or `README.md` (see [asset-policy.md](asset-policy.md)).

## Standard Presets

| Preset | Console | Output / `render_scale` | `rt_enabled` | `mip_drop` | `shadow_scale` | `streaming_budget_mb` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bare** | `series-s` | `1920×1080` @ `0.50×` | `false` | `2` | `half` | `1024` |
| **Series S** | `series-s` | `1920×1080` @ `0.67×` | `true` | `0` | `native` | `auto` |
| **Series X** | `series-x` | `3840×2160` @ `0.67×` | `true` | `0` | `native` | `auto` |
| **Max** | `series-x` | `3840×2160` @ `1.00×` | `true` | `0` | `native` | `auto` |

All presets run uncapped (`fps_limit = 0`) on Direct Vulkan (`vkback` + `umem`) with a warmed PSO cache. All presets run Variable Rate Shading `native` (`vrs_mode = native`, `VKB_VRS_MODE`); `off` (force 1x1) is a Custom-profile choice for A/B only.

## Measurement Protocol

0. **Release-gate runs are not testing runs.** Release numbers come only from `tools/bench-scenarios.sh --release --presets bare,series-s,series-x,max`. `--release` fixes the protocol below: `80 s` world, the full world time (no frame-count early exit), the 600-frame window, strict PSO, `--bake-pipelines`, and a fresh wineserver per run. It refuses the fast-loop flags (`--stage1`, `--quick`, `--allow-cold-pso`, `--skip-warm`, `--no-shot`, `--gpuprof`, `--window-frames`, `--world-secs` below 80) and refuses a busy machine (CPU or GPU busy above `BOXON_RELEASE_MAX_BUSY` %, default `10`, sampled over 5 s; not the load average, which still counts a run that just ended: no builds, `vk-xlcost` or other sessions' jobs during a sweep). Without `--release`, a sweep is a testing run. Its defaults (early exit after the window's frames, one wineserver per sweep) are for triage speed only. They measure the first seconds after the world settles and carry wineserver state between runs, and `results.md` / `results.json` say `testing`.
1. **Warm PSO cache first.** Run a warmup pass so steady-state runs record `0.0 s` shader stalls. `tools/bench-scenarios.sh` does this automatically before the first timed run: it builds once, then runs `vk-store warm` once per shader-cache key the plan needs and logs each key (`tr-<hash>.sqlite`), the cached / translated / failed counts and the DB path. The key hashes the translator build plus the switches `translate-dir` reads (`vkback::shader::cache_folder`), so a rebuild starts with an empty database, and ray tracing is the only switch that differs between presets: the `bare` preset and `--rt-off` use a different key than `series-s` / `series-x` / `max`. Warming is skipped when a cold cache is allowed (`--allow-cold-pso`, `--quick`) and can be skipped explicitly with `--skip-warm`; `--bake-pipelines` additionally pre-compiles the recorded pipelines into the device pipeline cache (AGENTS.md Rule 4 after a `vkshader` change). A warm step that fails aborts the sweep.
2. **Steady gameplay capture.** Capture at least `55 s` of steady 3D world gameplay per preset, excluding front-end menus and initial loading screens.
3. **Frame-time percentiles.** Compute `Mean`, `Median (p50)`, `p95`, `p99`, and `1% Low` (mean of the slowest 1% of frames) over the steady 600-frame window, along with steady VRAM usage.
4. **Stage breakdown.** Extract the 60-frame `vk.log` per-stage budget (`GPU / Sync / Title`, `Descriptor Slots`, `List Recording`, `Texture Refills`, `Present / Signal / Other`) and off-thread worker timings (`liststage`, `descjob`, `tape` replay).

## Release Gate Criteria

A release candidate is blocked from tagging if any of the following fail:

- `0` crashes
- `0` GPUVM faults
- `0` dropped command lists
- `0` unresolved targets
- `0.0 s` warm PSO stalls
- No uninvestigated `p50` or `1% Low` regression versus the prior tagged release on the reference rig
- `cargo xtask policy --staged` passes with zero violations

## README Update Checklist

Before merging to `main` and tagging `v*`:

- [ ] Update all preset rows (`Bare`, `Series S`, `Series X`, `Max`) under `## Benchmarks` in [README.md](../README.md) (`Mean`, `Median (p50)`, `p95`, `p99`, `1% Low`, `VRAM`).
- [ ] Update `### Frame Time Breakdown (Series X)` (`xychart-beta` bar chart, stage budget table, and off-thread worker summary).
- [ ] Keep [README.md](../README.md) free of test-harness/loop noise, commit hashes, PR numbers, and third-party benchmark or title names ([asset-policy.md](asset-policy.md)).
- [ ] Merge the updated [README.md](../README.md) to `main` before creating the release tag.

# Release Benchmark Policy

Every tagged **minor (`vX.Y.0`) and major (`vX.0.0`)** release must pass a full benchmark sweep across the standard presets and update [README.md](../README.md) before the release tag is cut. Patch releases (`vX.Y.Z`, `Z > 0`) use the fix-verified gate (`tools/ci-local.sh`, `cargo xtask policy`, and targeted live `smoke-gate.sh` + `VKB_LIVE_SHOT` verification) without requiring a full multi-preset sweep.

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

### `streaming_budget_mb = auto` (#272)

`auto` is the default of every non-Bare preset. It is resolved **at launch from the card's real VRAM heap**, the largest `DEVICE_LOCAL` heap (`umem::gpusel::largest_device_local_heap`, the same rule as the `vram_limit` clamp; `vkback::streambudget`, the heap size, or that heap's `VK_EXT_memory_budget` budget when the extension is present), never from a hard-coded GPU list and never from the ~256 MiB CPU-visible heap a card without resizable BAR also marks device-local, so a ReBAR and a non-ReBAR card of the same VRAM resolve identically; the launcher's own VRAM probe does not feed it. The first resolution writes one `vk.log` line, `vkback streaming budget: ...` (setting, tier, floor, cap, the heap read with its size/budget/extension, and the physical-line heap's size). A number is an explicit override and behaves exactly as before.

| Device-local VRAM `V` | Idle-texture pool floor | Streamed-bytes cap |
| :--- | :--- | :--- |
| below `6200 MiB` (4-6 GB cards) | `min(1800 MiB, V/2)` | none with `VK_EXT_memory_budget`; without it `V` minus the physical-line headroom and RT reserve |
| `6200 MiB` up to `12 GiB` (8-10 GB cards) | `min(2048 MiB, V/2)` | the same |
| `12 GiB` and up (reference 16 GB card) | unchanged (the legacy `V/6` soft cap is already at `2048 MiB`) | none |

`V/2` and the tier floors never exceed the legacy `2048 MiB` soft-cap ceiling, so an integrated GPU whose device-local heap is shared system RAM resolves to the legacy behaviour (`12 GiB` and up) and a small carve-out to at most half of it. Any streamed-bytes cap (explicit or `auto`) is bounded by that same VRAM heap, the heap streamed textures are placed in, and the physical VRAM line, the high-pressure check and the safety floor read that heap's `VK_EXT_memory_budget` usage and budget too (on a card without resizable BAR they used to read the ~256 MiB BAR heap). Never below the legacy `512 MiB` floor. The floor lifts only the idle streamed-texture soft cap (`residency::arena_streamed_cap_bytes_for`); under VRAM pressure the tightened legacy cap still evicts. See Obligation `O55` in [docs/wiki/obligations.md](wiki/obligations.md) and `U32` in [docs/wiki/unknowns.md](wiki/unknowns.md).

## Measurement Protocol

0. **Release-gate runs are not testing runs.** Release numbers come from `tools/bench-scenarios.sh --release`:
   - **Reference preset sweep (4 runs):** `--release --scenarios outside --presets bare,series-s,series-x,max` (populates all 4 `README.md` rows + Series X stage breakdown).
   - **Cross-scenario sanity (3 runs):** `--release --scenarios water,trees,driving --presets series-x` (verifies `0` faults, `0` dropped lists, and healthy 1% lows across all remaining scenarios without multiplying every scenario × every preset into a 16-run / 50-minute sweep).
   - `--release` enforces the 600-frame steady window, strict PSO, `--bake-pipelines`, a fresh wineserver per run, and refuses a busy machine (CPU or GPU busy above `BOXON_RELEASE_MAX_BUSY` %, default `10`, sampled over 5 s). Without `--release`, a sweep is a testing run (`results.md` / `results.json` say `testing`).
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
- No uninvestigated `p50` (`> 3%` or `> 1.0 FPS`) or `1% Low` (`> 8%` or `> 1.5 FPS`) regression versus the prior tagged release on the reference rig. Deltas within these run-to-run noise bounds do **not** block tagging or trigger old-binary A/B reruns.
- `cargo xtask policy --staged` passes with zero violations

## README Update Checklist

Before merging to `main` and tagging `v*`:

- [ ] Update all preset rows (`Bare`, `Series S`, `Series X`, `Max`) under `## Benchmarks` in [README.md](../README.md) (`Mean`, `Median (p50)`, `p95`, `p99`, `1% Low`, `VRAM`).
- [ ] Update `### Frame Time Breakdown (Series X)` (`xychart-beta` bar chart, stage budget table, and off-thread worker summary).
- [ ] Keep [README.md](../README.md) free of test-harness/loop noise, commit hashes, PR numbers, and third-party benchmark or title names ([asset-policy.md](asset-policy.md)).
- [ ] Merge the updated [README.md](../README.md) to `main` before creating the release tag.

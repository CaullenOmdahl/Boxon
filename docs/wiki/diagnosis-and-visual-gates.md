# Diagnosis, Bisection & Visual Gate Playbook

Standard operating procedure for diagnosing rendering, shader, residency, and frame-time defects (`AGENTS.md` Rules 2, 4, 5, 11).

## 1. Before Editing Any Code
1. Check [unknowns.md](unknowns.md) and [obligations.md](obligations.md) so you do not re-test ruled-out hypotheses or violate an existing invariant.
2. **Classify the action by Evidence Tier (T0–T3) — never edit production code at T0:**
   - **T0 (Hypothesis):** Code looks suspicious, no runtime proof. Run a read-only discriminating probe (SQL query on shader DB, `vk.log` / `gpuprof`, `VKB_WATCH_SHADER`, unit test) and log it in [unknowns.md](unknowns.md).
   - **T1 (Static-Proven Bug):** Proven by code + failing unit test or `spirv-val`. May fix as a standalone correctness bug with a regression test, without claiming it solves an unattributed live symptom.
   - **T2 (Runtime-Attributed):** Direct runtime proof linking this exact shader/path to the broken draw call or active bottleneck. Land a single-variable fix and verify live.
   - **T3 (Verified):** Before/after A/B metric or live frame of the exact affected region + unit/policy/`spirv-val` green. Allowed to close.
3. **Mandatory 3-Line Pre-Edit Gate:** Before any non-trivial production edit, state:
   - **Tier:** `T1` / `T2` / `Refactor`
   - **Evidence:** exact `file:line` + query/profiler/test output (no "probably" / "might")
   - **Kill Switch:** exact target-subsystem metric or visual check that must move; if the target metric fails to move or headline metrics regress on a single-variable run, revert immediately (unless keeping a standalone T1 correctness fix with a unit test, in which case log in `unknowns.md` that it did not fix the live symptom). If a clean, low-complexity, zero-regression change clearly improves its target subsystem while headline FPS is masked by a parallel ceiling, bank it per Step 5 / Rule 17 rather than throwing away the gain.
4. Profile top-down first:
   - **A person's session:** `./tools/playtest.sh --preset series-x|series-s|bare` records `VKB_LAT`, per-thread scheduling, maps and (where `perf` is installed) CPU samples without screenshots, texcheck or `gpuprof`, and prints the `greenfield/tools/frec/frames.py <run-dir>` command when the title quits.
   - **CPU / Sync / Residency:** inspect settled 60-frame windows in `vk.log` (`live: call Execute`, `slot_reads`, `RtasBuild`, `present: pipelines`, `VRAM`, `in GTT`, `refused (VRAM budget)`).
   - **GPU Critical Path:** run `./tools/smoke-gate.sh --no-build --preset series-x --gpuprof ...` (default `VKB_GPUPROF_MODE=op` per-op `ALL_COMMANDS` serialized ranking, or `VKB_GPUPROF_MODE=pass` / writing `pass` inside `<shot>.gpuprof` for non-serializing `BOTTOM_OF_PIPE` pass boundaries + `gpuprof sync_frame` / `barrier_pair` / `indirect_census`, `#226`). In `mode=pass`, `active` measures unperturbed in-CB GPU execution (batched graphics-queue setup command buffers show as `setup:` classes by kind — fills, uploads, RT BLAS, RT TLAS, other — summed in the `gpuprof setup_split:` line; async compute fills and `one_shot` submits are not stamped, `#258`. `mode=op` puts a barrier between kinds, so each figure is that kind's own time; `mode=pass` does not, so a figure is the completion time the kind added). `inter_cb_gap` is **not** a steady-frame idle figure: the profiled frame starts on a drained queue (`wait_gpu()`) and records its lists serially (`execpar.rs`), and the gap also holds the unstamped present blit and other queues' work. For steady-frame host-to-GPU bubbles run with `VKB_LAT=<file>` and read the `gpu queue since the last line: ... busy / idle ms/frame` telemetry line (`submitgap.rs`, no drain, parallel recording kept). Set `VKB_DEBUG_LABELS=1` to emit `VK_EXT_debug_utils` pass/clamp/RTAS labels for `RADV_THREAD_TRACE` / RGP captures. Every report with queue traffic also carries the title-queue census (`#264`): `gpuprof queue kind=` (0 direct, 2 compute, 3 copy), `queue_sync`, `async_overlap` and `queue_event` lines ([unknowns U10](unknowns.md)). Both modes also print the render-pass split census `gpuprof passsplit*` (`#265`, [unknowns U11](unknowns.md)). A `<shot>.gpuprof` request also opens the **unread-work census window** (`#276`, `gpuprof/unread.rs`): a lead frame, the profiled frame and an ahead frame, all recorded serially, with the `gpuprof unread *` lines one present after the profiled frame's report (`dead_write` provable vs unproven, `dead_setup`, `rtas_redundant` BLAS/TLAS; `smoke-gate.sh` waits for the last line). It proves *unreadable*, never *unread*: what a dispatch writes and what a draw samples are not observable ([unknowns U13](unknowns.md)).
   - **Texture Integrity:** run `shot.texcheck` (default enabled when `--no-texcheck` is omitted).
5. **Check for Masked / Overlapped Bottlenecks (`AGENTS.md` Rule 17):**
   - If an optimization slashes its target counter (e.g., 10–30× fewer jobs or a major drop in one subsystem's time) while headline frame/hitch time barely moves, do **not** automatically conclude the target was irrelevant. In parallel CPU/GPU/streaming pipelines (`Total = max(A, B)`), cutting `A` can simply expose a co-dominant ceiling `B`.
   - Diff the per-stage breakdown of the slow frames (`off` vs `on`): if a *different* stage now dominates those frames, you exposed `B` (attack `B` next); if the *same* stage dominates at nearly the same duration, `A` was genuinely minor.
   - **Bank clean masked wins:** If a change is low-complexity, zero-regression (tests/policy green, `0` faults, neutral-or-better headline `p50`/`p95`/`1% low`), and reproducibly cuts its target subsystem metric, **keep and commit it** (documenting the subsystem gain and the masking ceiling `B`) rather than throwing away verified efficiency.
   - **Shelve high-cost or trade-off wins:** When shelving, reverting, or closing an issue/experiment because headline gains were within noise or masked by `<B>` (and the maintenance cost or metric trade-off isn't justified yet), apply the **`shelved-masked`** GitHub label (`gh issue edit <N> --add-label shelved-masked`) and record it in [unknowns.md](unknowns.md) under `Shelved / Revisit Queue` (separate from **`Falsified / Do Not Repeat`**), including:
     1. Exact A/B numbers (`n` runs, target counter delta, headline metric delta).
     2. The co-dominant ceiling `B` and concrete reopen trigger.
     3. The minimal reproducible patch, branch, or commit SHA so revisiting it later takes minutes instead of re-deriving it from scratch.

## 2. Rebuild Only What Changed (`AGENTS.md` Rule 4)
- `greenfield/vkback` or `greenfield/umem`: `./tools/build-boxon-vulkan.sh --vkback-only` (~15s).
- `greenfield/vkshader`:
  1. Bump `TRANSLATOR_VERSION` in `greenfield/vkshader/src/lib.rs` if emitted SPIR-V semantics change.
  2. `./tools/build-boxon-vulkan.sh --shader-only && ./tools/build-boxon-vulkan.sh --vkback-only`.
  3. `BOXON_RT=1 ~/.cache/boxon-vulkan/bin/vk-store warm && BOXON_RT=1 ~/.cache/boxon-vulkan/bin/vk-store bake-pipelines`.
- PE / HLE (`crates/boxon-hle`, `crates/boxon-gpu-vk`): rebuild `boxon-release.exe`.

## 3. Mandatory Verification Gates Before Committing
1. **Unit & Policy Tests:**
   - `cargo test -p boxon-vkshader --locked --lib` (includes `spirv-val` validation).
   - `cargo test -p umem --locked --lib`
   - `cargo test -p frame --locked --lib`
   - `cargo test -p vkback --locked --lib`
   - `cargo test -p vkback --locked --test policy`
2. **Staged Asset Policy:**
   - `git add -u` (plus any new tracked files), confirm `git status --short`, and run `cargo xtask policy --staged`.
3. **Visual Gate:**
   - Required for visual bug fixes, rendering/shader/descriptor/present changes that can alter rendered output, and wave/release merges (never close a visual bug on `vk.log` counters or shader DB counts alone).
   - Not required per-commit for pure non-visual perf/sync/queue/tooling/CPU commits (`--no-shot` is allowed on fast perf probes; still capture a visual sanity check at wave/release merge).
   - **Deterministic capture default is SDR (`#217`):** `tools/run-env.sh` (smoke-gate, playtest, bench) exports an explicit `BOXON_HDR=sdr`, the same as the launcher's PortWatch mode, so `VKB_LIVE_SHOT` frames are 8-bit sRGB on every host and the Gamescope run gets no `--hdr-enabled`; a stale shell `BOXON_HDR*` never decides it. HDR10 output is checked separately: by hand through the launcher (Series profile, HDR display), or headless with `tools/smoke-gate.sh --hdr auto|hdr10`, which exports that `BOXON_HDR` and starts Gamescope with `--hdr-enabled` as the launcher does for a non-`sdr` mode (default `--hdr sdr`, unchanged; Gamescope's headless backend reports no HDR output, so a headless `--hdr` run checks the SDR fallback only, HDR10 output needs `--gamescope-backend sdl|wayland` on an HDR desktop, U38); an HDR10 swapchain's shots are decoded to sRGB at the fixed 203-nit SDR white.
   - When capturing live frames with `./tools/smoke-gate.sh` (or `--display-index 1` for live monitor validation), inspect the exact affected region in `shot-1.png` and confirm `dropped=0`, `unresolved=0`, `faults=0`, `ERROR rule32 = 0`, and check `VRAM` / `in GTT` / `refused (VRAM budget)`.

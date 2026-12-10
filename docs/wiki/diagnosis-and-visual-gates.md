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
   - **Kill Switch:** exact metric or visual check that must move; if it does not move on a single-variable run, revert immediately (unless keeping a standalone T1 fix with a unit test, in which case log in `unknowns.md` that it did not fix the live symptom).
4. Profile top-down first:
   - **CPU / Sync / Residency:** inspect settled 60-frame windows in `vk.log` (`live: call Execute`, `slot_reads`, `RtasBuild`, `present: pipelines`, `VRAM`, `in GTT`, `refused (VRAM budget)`).
   - **GPU Critical Path:** run `./tools/smoke-gate.sh --no-build --preset series-x --gpuprof ...` (default `VKB_GPUPROF_MODE=op` per-op `ALL_COMMANDS` serialized ranking, or `VKB_GPUPROF_MODE=pass` / writing `pass` inside `<shot>.gpuprof` for non-serializing `BOTTOM_OF_PIPE` pass boundaries + `gpuprof sync_frame` / `barrier_pair` / `indirect_census`, `#226`). In `mode=pass`, `active` measures unperturbed in-CB GPU execution while `inter_cb_gap` reflects host submission gaps from `wait_gpu()` and serial list recording (`execpar.rs`) on the profiled frame. Set `VKB_DEBUG_LABELS=1` to emit `VK_EXT_debug_utils` pass/clamp/RTAS labels for `RADV_THREAD_TRACE` / RGP captures.
   - **Texture Integrity:** run `shot.texcheck` (default enabled when `--no-texcheck` is omitted).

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
   - Never close a visual bug on `vk.log` counters or shader DB counts alone.
   - Capture live frames with `./tools/smoke-gate.sh` (or `--display-index 1` for live monitor validation) and inspect the exact affected region in `shot-1.png`.
   - Confirm `dropped=0`, `unresolved=0`, `faults=0`, `ERROR rule32 = 0`, and check `VRAM` / `in GTT` / `refused (VRAM budget)`.

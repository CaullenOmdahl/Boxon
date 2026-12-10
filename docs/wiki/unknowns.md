# Active Unknowns Ledger

Tracks unresolved defects with verified observations, ruled-out hypotheses (do not repeat), and falsifiable experiments gated by evidence tier (`AGENTS.md` Rule 11). Update this file before and after every diagnostic pass.

### Evidence Tiers (T0–T3)
- **T0 (Hypothesis):** Plausible from code reading, no runtime proof. **Read-only probes only — no production edits.**
- **T1 (Static-Proven Bug):** Real defect proven by code + failing unit test / `spirv-val`. May fix as a standalone correctness bug with a regression test; **cannot claim to fix a live symptom** until runtime-attributed.
- **T2 (Runtime-Attributed):** Direct runtime link proving this exact path/shader executes on the broken draw call or active bottleneck. Allowed to land a single-variable symptom fix + live verify.
- **T3 (Verified):** Confirmed via before/after A/B metric or live frame of the exact affected region + unit/policy/`spirv-val` green. Allowed to close.

---

## U1 — Character Mouth / Jaw Deformation (`#207`, `#154`) — **RESOLVED (T3 Verified)**

- **Observed Symptom (Historical):** Character mouth/jaw was stuck in a smooth, intact "O"-shaped open pose on live `series-x` monitor validation (`eefd629`, `6c81f57`).
- **Resolution (T3 Verified):**
  1. `halves::find` uses `ir::operand_reads`, handles `v_fma_mix*` (`opsel_hi` checked before `ends_with("_f16")`), wave broadcasts/permutes, SDWA `src_sel <= 5`, and float-modifier disqualification (`b78f9a3`, `6c81f57`).
  2. `fmt::raw_u16_twin` excludes `_UNORM`/`_SNORM`; `SLOT_STRIDES` bit 28 (`VIEW_RAW_TWIN`) branches `half_views` loads to `bufferLoad.f32` + `legacyF32ToF16` for normalized formats (`6c81f57`).
  3. Non-`d16` typed integer branching (`VIEW_INTEGER`/`VIEW_SIGNED`), `bufview::exact_texel` `texel_align`, and `debug_ops(true)` `aside_join` flush (`e0a7435`).
  4. **Final Root Cause Fix (`2d5352d`):** In `coherency.rs`, `s_barrier` compute shaders with both buffer UAV writes and reads now mark all `buf_written` and `buf_read` buffer UAVs coherent across aliased table slots (plus `heap_written`), and in `buffer.rs`, coherent `VIEW_RAW_TWIN` `half_view` typed UAV loads route through binding-5 `rawBufferLoad.f32` (`RWByteAddressBuffer`, `emit_coherent_raw_half_load`), bypassing RADV's typed texel L0/L1 barrier coherency hazard (`0aa7934094794dbfa434f553d66c3037` validated with `spirv-val`, `spirv-dis` confirmed `OpLoad ... MakePointerVisible|NonPrivatePointer` on Binding 5, and live monitor-1 run confirmed mouth fixed).
- **Ruled-Out Hypotheses (Historical Reference):**
  - *Disabling `BOXON_HALF_VIEWS=0` globally:* Blows out HDR exposure/tonemapping to solid white, proving `half_views` is required.
  - *Splicing `OpDecorate NonWritable` in `vkback/src/coherent.rs` alone:* Ruled out live because `find_coherent` missed aliased table UAVs and typed `OpImageRead` texel loads remained on RADV's texel cache across `s_barrier`.

---

## U2 — Intermittent Low-Water / Dry-Bay Session State on `water` (`#201`)

- **Observed Symptom:** On the `water` scenario, ~1/5 to ~2/5 boots start in a low-tide / exposed-mudflat bay state (distant horizon ocean and shallow specular tidal pools rendered, foreground bay floor/wrack exposed) that remains constant over 60+ seconds, while ~4/5 boots (`bare`, `series-s`, `series-x`, `max`) render full high-water turquoise waves.
- **Verified Fixes Already Landed (Keep):**
  - Added 1B & 16B `SW_64KB_R_X` XOR tables (Series X & Series S) and `(256, 256, fmt 2/10)` simulation UAVs in `texback` (`689b76e`), dropping `texback: no 4-byte detile runs` from `293–1,058` to `0`.
  - Fixed uncapped frame-clock pacing (`#218`), `poll_held` `report_submitted` fence/timestamp delivery & immediate `WAKE_TX` remap wakeups (`#210`), and the renderer pause (`OP_UMEM_MIGRATE` mode `2`, formerly `MigratePauseGuard`) GPU quiescence during `OP_UMEM_MIGRATE` (`#194`).
- **Ruled-Out Hypotheses (Do Not Repeat):**
  - *Hooking `OMSetRenderTargets` / `CopyTextureRegion` into `texback`:* Corrupts character faces (placed RTVs alias vertex/morph heaps) and drops FPS to ~11.5. Never repeat (see Obligation `O11`).
  - *DirectStorage / `page_list` retry variance:* Controlled 5-boot sweep (`bare`, `series-s`, `series-x` x2, `max`) confirmed identical `116` `dstorage:` opens, `0` failed reads, `0` page-list rewrites, and `0` physical-page retries across both high-water and low-tide boots.
  - *`XMemAllocatePhysicalPages` / `umem` pool page recycling:* `XMemAllocatePhysicalPages` creates a fresh kernel-zeroed `CreateFileMappingW` + `pool_alloc` BO on every call, and `OP_POOL_RELEASE` destroys BOs rather than recycling dirty pages.
  - *`#213` `ClearUnorderedAccessViewUint` (`0x1a8`) / PSO slot `0x58`:* Only invoked by the Xbox FidelityFX upscaler DLL on `bare`, never invoked on `series-x` or `max` (where both high-water and low-tide sessions occur).
  - *12-hour wall-clock lunar tide:* Three consecutive boots inside a 150-second window (`07:17:45` high-water -> `07:19:00` low-tide -> `07:20:15` high-water) flipped and reverted with pixel-identical sun shadow angles.
- **T2 Diagnostic Attribution (2026-12-10):**
  - Across the entire ~18,570-frame boot and save-load sequence, 100% of compute shaders bound, `68` `texback` resources (`~238` writebacks / 60f, `0` detile errors), `315` depth + `1` stencil twins, and `0` blocking fence waits match identically between high-water and low-tide `series-x` / `max` boots.
  - Divergence begins on the **very first 3D world frame** (`frame ~18,571` vs `~18,669`), where the guest CPU itself either binds ocean-surface mesh+pixel PSOs (`1fc487e9f57bd180` / `33298f350b29352f` + `a9c69eaf3ce30956` / `06d3830601dd8413`) or binds exposed tidal-flat seabed mesh+pixel PSOs (`9aec25a956e30f90` / `437f1c94d0cac7d3` + `fc1cab9b70dd327a` / `dc57b2492c5e5bd7`), indicating session-seeded guest ocean/tide state (`BCryptGenRandom` / unserialized tidal phase on save load) rather than a `vkback` / HLE rendering defect.

| Hypothesis / Defect | Tier | Cheapest Discriminating Test | Status |
| :--- | :--- | :--- | :--- |
| **Session-seeded guest RNG (`BCryptGenRandom` / `RtlGenRandom`) tidal state on save load** | **T2** | Optional deterministic RNG seed toggle in `boxon-hle` if reproducible benchmark tide state is desired; do not alter production RNG by default. | Attributed to guest session RNG; keeping `#201` open per Rule 14 |

---

## Verified Translation Facts (Keep)

- **`v_mul_legacy_f32` zero-guard elision is host-independent (`#228`):** The D3D9 rule (`0 × anything = 0`) only differs from a plain product where one factor is 0 and the other an infinity or NaN. A product of a value with itself, of two finite factors, or with a known non-zero finite factor is the same on every host, so `legacy_mul` elides the guard there (`greenfield/vkshader/src/emit/lower/valu.rs`); only the shape of the remaining fallback is RDNA's (`fmin(|a|,|b|)` against 0) or two comparisons. The same-register case is detected through the integer/float bitcasts (`Module::bit_value`); the old `a == b` check missed it because each operand read makes its own bitcast. Regression tests: `legacy_multiplies_*` in `emit/lower.rs`.

## Verified Present-Path Facts (Keep)

## Verified Present-Path Facts (Keep)

- **Present enlargement adds no default sharpening (`#246`):** A title frame smaller than the window used to get a default `0.25` RCAS pass from `default_rcas_sharpness(enlarge=true, sharpen=0.0)`. Series S at `1920×1080` in a 1440p/4K window therefore sharpened every edge even with `sharpen = off`, unlike Scarlett's display scaler. The default is now `0.0`; RCAS runs only when the user sets sharpening. Live A/B on the same cutscene subtitle (`2560×1440` window, `1920×1080` title frame): baseline edge acutance `45.67` vs fixed `39.38` (`-13.8%`), with identical text bbox and mean luminance. Regression test: `present::fsr::tests::finds_fsr_library_in_temp_dir_and_picks_rcas_sharpness`.
- **Locked console profiles split internal render scale from external output (`#246`):** The game's own FSR DLL measures Quality mode as a **1.5× upscale** (`0.67` internal): `1280×720` → `1920×1080` on Series S and `2560×1440` → `3840×2160` on Series X (Leonida `docs/d3d12_vulkan.md` A.3, `runtime/test/fsr_dispatch_test.cpp:716-788`). PresentX supplies the external `1920×1080` or `3840×2160` output plane. `LOCKED_PROFILES` therefore sets Series S `1920×1080` @ `0.67` and Series X `3840×2160` @ `0.67`, with native frame pacing, `sharpen = 0`, `aniso = off`, and native mips/shadows. `max` (`3840×2160` @ `1.00`) is a benchmark preset that over-renders internally, **not** the console mode. `write_overlay_conf` writes `profile_mode = series-s|series-x` plus the internal scale; `runner.rs` exports `BOXON_PROFILE_MODE` and `BOXON_RENDER_SCALE = 0.67`; the in-game Renderer/Display tuning rows are locked while `profile_mode` is a console profile. The title's own unpached `own_scale` path asserts under emulation (`0x80000003`, even at `2560×1440` output), so the loader must drive the console's internal scale explicitly. The RCAS fix above removes the extra present-stage sharpening when the 1080p Series S frame is enlarged to a 1440p/4K window.

---

## Ruled-Out Performance Experiments (Do Not Repeat)

- **`SlotPrepPool` Dekker Spin-Then-Park (`Slice 6B`, `#197`):** Busy-spinning worker threads (`8192` loops across `11` workers) before parking regressed `slots: parallel prep` (`253–268 ms -> 255–330 ms`), `fast_parallel` (`95–113 ms -> 112–148 ms`), and `live: slot_reads` (`535–616 ms -> 528–770 ms`) due to CPU/SMT contention. Reverted cleanly.
- **`spv_pass::flatbda` `PhysicalStorageBuffer` Rewrite for `USER_MEMORY_BASE` Flat Views (`Slice 7C`, `#196`):** Replacing `ResourceHeap[USER_MEMORY_BASE + clamp(slice, 64)]` with BDA loads/stores cut offline `vk-xlcost` waterfalls (`114–339 -> 0–87`) and shaved `-1.18 ms/f` across 7 `mem=True` shaders in `gpuprof`, but per-access 64-bit address + OOB-select arithmetic increased VGPRs (`56->64`, `96->112`) and sacrificed read-only SRV cacheability on binding 4. Live 60s verification regressed on both cold (`p50 19.58 fps`, `p99 407.2 ms`) and warm (`p50 19.54 fps`, `p99 429.3 ms`) caches vs `21.05 fps` / `372.9 ms`. Reverted cleanly.
- **`Tape::take` Round-Robin Worker Dispatch & Lazy `WorkerState::retire` (`Slice 8C`, `#199`):** Rotating small/singleton batches round-robin across `vkback-rec0..7` and raising `WorkerState::retire` high-water threshold from `16` to `128` inflight CBs when `free > 0` failed the kill switch in live 60s verification (`/tmp/boxon-slice8c-taperr`): `submit thread: wait for the taped lists' replay` mean rose (`400.1 -> 437.8 ms/window`, steady peak `907 -> 1,018 ms`), `low1_fps` slipped (`1.69 -> 1.57`), and `p99_ms` rose (`413.6 -> 430.1 ms`). `vkback-rec` replay cost is dominated by RADV command-buffer emission, not singleton worker pinning or `vkGetSemaphoreCounterValue` calls. Reverted cleanly.
- **Bounding/Trimming `Tape` Worker Pools at `WORKER_FREE_CAP = 64` (`Slice 8D`, `#194`, `#199`):** Capping `WorkerState::free` at `64` per worker and running `vkFreeCommandBuffers` + `2s` `vkTrimCommandPool` in `WorkerState::retire` lowered peak VRAM (`14,843 -> 14,660 MB`, `-183 MB`) and `p99_ms` (`413.6 -> 340.6 ms`), **but** freed/re-allocated `30,228` CBs over 60s (`1,462–2,554` CBs per 60f window), regressing `submit thread: wait for the taped lists' replay` (`400.1 -> 550.5 ms/window`, peak `907 -> 1,629 ms`) and `low1_fps` (`1.69 -> 1.40`), failing the kill switch. Calling `free`/`trim` on the `vkback-rec` critical path causes RADV CB alloc+VA unmap churn. Reverted cleanly.
- **`FLAT_VIEW_TAIL` Cross-Slice Fixup Elision & Scalar-Uniform `memory_smem` (`Slice 9A`, `#196`):** Anchoring `memory_loads` at `min(off)`, eliding cross-slice fixup lookups when `delta + 4*n <= 65_536` (`FLAT_VIEW_TAIL`), and emitting `non_uniform = false` handles for `memory_smem` passed Stage 1 offline `vk-xlcost` (`f22a76fc` waterfalls `118 -> 87`, `Code_size -31.9%`, `0` spills), **but** failed Stage 2 live `--gpuprof` (`/tmp/boxon-slice9a-memflat`): `gpuprof` regressed `30.37 -> 37.86 ms/f` (`f22a76fc` `2.27 -> 3.18 ms`), `p50_fps` dropped `20.2 -> 13.2`, `p99_ms` rose `383.7 -> 517.5 ms`, `texcheck_dirty` hit `4`, and `shot-1.png` showed missing character torso geometry in the cutscene. Reverted cleanly (and restored `TRANSLATOR_VERSION = 14`).
- **Sub-Chunk Coalesced Mapping Demotion (`Slice 9B`, `#194`):** Scanning non-pool (`!is_pool`) mixed chunks for whole `umem::Mapping` intervals overlapping `clean_tex` that individually pass `mapping_reject_reason` yielded `sub_elig=0 (0 MB) pool_tex=0` in live 60s telemetry (`/tmp/boxon-slice9b-subdemote` `vk.log:687`: `chunks total=47 (3008 MB) tex_overlap=512 MB direct_pin=1590 MB view_addr=256 MB d3d_buf=64 MB target=768 MB untouched_buf=320 MB`). None of the `512 MB` `tex_overlap` chunks are `PoolState`-backed (`pool_tex=0`), yet every `umem::Mapping` touching a clean placed texture is a large coarse mapping that also overlaps pinned/target/view ranges (`sub_elig=0`), so whole-mapping sub-chunk selection cannot demote without 64 KiB page splitting (and at most 512 MB of the 3,008 MB `umem` VRAM overlaps `clean_tex`). Reverted cleanly.
- **`SyncScopes` Destination-Access Enumeration & Per-Draw Read-Only DSV `att_written` Lookup (`Slice 196-B`, `#196`):** Replacing `MEMORY_READ | MEMORY_WRITE` in `step_to_cs` / `step_to_gfx` / `attachment_barriers` and querying `snap.images.get(&d.resource)` in `WorkerCtx::pre_op` to exclude read-only DSVs from `att_written` moved `attachment_barriers` by only `-2/2,352` (`-0.08%`, because `D32_SFLOAT_S8_UINT` passes leave stencil writable or resolve `cur_depth_fmt` inside `draw_call` after `pre_op`) while adding `+0.7 ms/frame` CPU list-recording time (`5.5 -> 6.2 ms/f`, steady `p50` `21.8 -> 21.5 fps`). Reverted cleanly.

### Diagnostics build logging cap (`#252`)

`boxon-core::logging` installed a `LevelFilter::TRACE` layer **and** the `BOXON_LOG` filter in diagnostics builds. `tracing::enabled!` consults the union of layers, so the default `info` filter still enabled every `DEBUG` callsite and its field formatting. `boxon-diag.exe` therefore booted far slower than the release binary and missed the smoke-gate world window.

`cap_for()` now caps the global maximum at the configured filter (still bounded by the build: `TRACE` for diagnostics, `INFO` otherwise). A diagnostics build at `info` no longer executes debug-only blocks; `BOXON_LOG=debug` still enables them. Unit tests cover both (`info` keeps debug off, `debug` is on only in diagnostics builds). Live verification of `boxon-diag.exe` remains pending a free GPU.

### Demotion migration stalls the title 99-155 ms (`#235`)

- **T2 (runtime-attributed, `9c78dfc` `VKB_LAT`):** `migpause` -> `migend` 110-140 ms per 60-present scan; the first range's fence wait 27-74 ms (queue FIFO and timeline waits for the frame in flight), every later range 1.4-4.7 ms.
- **Change (T1 until the live A/B):** one batch per scan class, so the per-range fixed cost is gone; demotions release the renderer pause after the submit and wait for the fence on the `boxon-demote` thread, off the title's send path. Kill switch: `migpause` -> `migend` `< 30 ms` per scan, and no title stall `> 50 ms` attributable to demotion, in a Series S / Series X outside-save `VKB_LAT` capture.
- **Argument for releasing the pause (not a lock):** the demoted ranges exclude pinned buffers, `view_addr` and D3D12 buffers, are clean placed-texture sources or dead target backings, and take no GPU writes; a GPU write submitted between the copy and the rebind would be lost, which needs a descriptor made after the scan for memory the planner judged dead. Compactions move live buffers and keep the pause.
- **Not resolved by this (hand-off to `#236` / `#231`):** the claim, `title_memory_remapping()` and the frozen CPU views are still held from submit to complete, so a title mapping call or a write to a frozen block waits for the fence; and `vkback-live` waits in `maporder::wait_done` for a remap that waits on that lock. Moving the freeze out of the wait needs a write detector that does not hold `MAPPING`.

## U3 — Variable Rate Shading execution (`#214`) — T0 until a live run

VRS is implemented end to end (device enable, dynamic state, `vkCmdSetFragmentShadingRateKHR` on the serial and parallel paths, Tier-2 `R8_UINT` attachment, `vrs_mode` control) and unit-tested, but nothing was run on a GPU in the implementing session (shared GPU), so these stay **T0** until a live run (`VKB_VRS_MODE=native` vs `off`, 80 s run on a bench save, 3 runs for noisy scenarios):

- **Does the title use VRS at all, and which tier?** The diagnostics census (`RSSetShadingRate` / `RSSetShadingRateImage` counts, combiners, image formats) answers it; `vk.log` prints `vrs: tier ..., mode ...; RSSetShadingRate N, RSSetShadingRateImage N; set_fragment_shading_rate N (coarse N), passes with attachment N, images rejected N, bad values N`. If `coarse` stays 0 and no attachment passes, the title does not use it and the feature is inert (no regression).
- **Attachment texel size vs the title's tile size.** The texel size is derived as `ceil(render / image)` rounded to a power of two and must lie in the device's `[min, max]`; an image whose implied tile is outside is rejected (`images rejected`), not clamped. If the title uses 16x16 tiles on a device with only 8x8, Tier-2 will never attach: a real finding, not a bug.
- **Shading-rate image synchronization.** The image stays `GENERAL` like every backend image, and the existing barriers are assumed to cover `FRAGMENT_SHADING_RATE_ATTACHMENT_READ`. GPUVM or validation errors on the attachment would show otherwise.
- **Dynamic-state placement in graphics pipeline libraries.** `FRAGMENT_SHADING_RATE_KHR` is added to both pre-raster and fragment libraries; a driver that wants it on one only would fail pipeline creation, which would show at start.
- **`Sum` combiner changed to Vulkan `MUL`** (was `MAX`, an approximation). D3D12 `Sum` adds the per-axis log2 rates, which is exactly a multiply of the fragment sizes (vkd3d-proton does the same). Devices without `fragmentShadingRateNonTrivialCombinerOps` degrade to `KEEP`.
- Kill switch: `VKB_VRS_MODE=off` must give a frame identical to a device without the extension (`VKB_LIVE_SHOT` compare), and `native` must show the same frame where the title requests only 1x1; any difference at coarse rates is expected (that is the feature).

# Active Unknowns Ledger

Tracks unresolved defects with verified observations, ruled-out hypotheses (do not repeat), and falsifiable experiments gated by evidence tier (`AGENTS.md` Rule 11). Update this file before and after every diagnostic pass.

### Evidence Tiers (T0–T3)
- **T0 (Hypothesis):** Plausible from code reading, no runtime proof. **Read-only probes only — no production edits.**
- **T1 (Static-Proven Bug):** Real defect proven by code + failing unit test / `spirv-val`. May fix as a standalone correctness bug with a regression test; **cannot claim to fix a live symptom** until runtime-attributed.
- **T2 (Runtime-Attributed):** Direct runtime link proving this exact path/shader executes on the broken draw call or active bottleneck. Allowed to land a single-variable symptom fix + live verify.
- **T3 (Verified):** Confirmed via before/after A/B metric or live frame of the exact affected region + unit/policy/`spirv-val` green. Allowed to close.

### Shelved vs. Ruled-Out Dispositions (`AGENTS.md` Rule 17)
- **Falsified / Do Not Repeat:** The mechanism was disproven or caused a hard correctness/regression failure with no viable path.
- **Shelved — Masked / Revisit After `<B>` (`shelved-masked` label):** The target counter dropped substantially, but headline frame/hitch time was within noise, capped by a parallel ceiling `<B>` (`max(A, B)`), or not yet worth its maintenance cost. Tag the GitHub issue with `shelved-masked` (`gh issue edit <N> --add-label shelved-masked`) and record A/B numbers (`n`), the reopen trigger, and the reproducible patch/commit in the `Shelved / Revisit Queue` below.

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

## U3 — `OMSetSampleMaskX` (list slot `0x470`) Quad Sample Mask Layout & Effect (`#215`)

- **Observed (T2, live census, `series-s`, 30 s world window):** 32,768 calls, 11 distinct 64-bit values; `0xffffffffffffffff` 82.7 %, the rest 16-bit-aligned in complementary groups (one pixel, three pixels, two checkerboards). `a sample mask 0` in every `vk.log` window: the title's masking never comes through PSOs.
- **Bit-layout hypothesis (T1 for the layout, T0 for "these draws are the LOD fades"):** `bit = pixel * 16 + sample`, `pixel = (y & 1) * 2 + (x & 1)`, the console's `PA_SC_AA_MASK_X0Y0_X1Y0` (low dword) / `PA_SC_AA_MASK_X0Y1_X1Y1` (high dword): 16 bits per pixel of a screen-aligned 2x2 quad, one bit per sample (up to 16x). Evidence: the public RDNA register reference and Mesa (`R_028C38` / `R_028C3C`, written all ones when unmasked) define that pair; the census values are exactly the 1/4, 2/4 (both checkerboards) and 3/4 levels of a 2x2 ordered dither, each with its complement, which is what a cross-dissolve needs. `spv_pass::quadmask::decode` is the pure function; its unit tests (`lane_layout_is_pixel_times_16_plus_sample`, `complementary_masks_cover_every_pixel_once`) pin it. Not proven: which pixel of the quad is bit lane 0 relative to the title's viewport origin (a viewport offset by an odd pixel would swap lanes), and that the masked draws are the visible fades.
- **Execution (landed, awaiting live attribution):** pixel-shader prologue reading the mask from push words 62-63, demote (1 sample) or `SampleMask` output (MSAA); design in `abstractions.md` section 10 and Obligation `O29`.
- **Cheapest discriminating test (T2 -> T3):** `VKB_LIVE_SHOT` at a fade location with `VKB_QUAD_SAMPLE_FADES=off` then `on`; the `quad sample masks: ... draws with a partial mask` counter must be non-zero only with `on`, and the dithered pixels must show only with `on`. If the pattern is a flipped checkerboard (lanes swapped), the layout above is wrong in pixel order: change only `decode`'s pixel formula and the prologue's `y`/`x` selection together (one variable).
- **Known limit:** a pixel shader that declares early fragment tests still writes depth/stencil for a demoted pixel (counted as `demote with early tests`); the console masks before the depth test.

---

## Verified Translation Facts (Keep)

- **The `EXTRA` passes could not be switched on from outside (`#261`, T1, fixed):** `parse_shader_opt` masked `BOXON_SHADER_OPT` with `opt::ALL`, which does not contain `opt::EXTRA` (`128`), so `simplify_cfg` and the other `EXTRA`-gated passes ran in unit tests only: no earlier live A/B of `EXTRA` through that variable changed a translation. The mask now keeps the bit when it is asked for (`emit/mod.rs` test `the_clean_up_switch_parses_or_runs_every_pass`); it stays outside `DEFAULT`, and the passes behind it still have no live exposure/visual validation (`#165`).
- **`v_mul_legacy_f32` zero-guard elision is host-independent (`#228`):** The D3D9 rule (`0 × anything = 0`) only differs from a plain product where one factor is 0 and the other an infinity or NaN. A product of a value with itself, of two finite factors, or with a known non-zero finite factor is the same on every host, so `legacy_mul` elides the guard there (`greenfield/vkshader/src/emit/lower/valu.rs`); only the shape of the remaining fallback is RDNA's (`fmin(|a|,|b|)` against 0) or two comparisons. The same-register case is detected through the integer/float bitcasts (`Module::bit_value`); the old `a == b` check missed it because each operand read makes its own bitcast. Regression tests: `legacy_multiplies_*` in `emit/lower.rs`.
- **The heap-picked TLAS guard compared integers with a float predicate (`#228`, T1):** `rayquery::emit_heap_tlas_guard` bounded the RTAS slot with `pred::ULT` (the float "unordered or less" predicate, `12`) instead of `pred::IULT` (`36`). dxil-spirv made `OpFUnordLessThan %bool %uint %uint_2097152` of it, which `spirv-val --target-env vulkan1.3` rejects (`Expected operands to be scalar or vector float`), and RADV ran it as `v_cmp_ge_f32 vcc, s7, 0x200000`: a float compare of two bit patterns, where every slot below `2^23` is a denormal (flushed to zero where the host's fp32 mode flushes, so `0 < 0` is false for every valid slot and the guard of the lifted hardware ray query reads false; a NaN-pattern slot would read true). Static evidence: with `BOXON_HW_RT_LIFT` on (the default), `14` of `2,763` compute shaders (among them `f22a76fc`, `3592426e`, `b58eb3ca`, `ca91c139`) failed `spirv-val`; `14/14` of them fail in each of `16` of the `26` store databases (the lift-on keys), `0` after the fix; the warmed `25,779`-shader database keyed with the lift off (`tr-1bd4b5579557a97b`) was clean before and after (no `OpRayQuery*` in it). `Module::cmp` now `debug_assert`s that a float predicate takes float operands and an integer one integers. `TRANSLATOR_VERSION = 16`. **Tier T1 only:** whether the guard was reading false in a live RT preset (a lifted shader that never traced) has not been measured; the fix can make a path run that did not, so the RT presets need a live frame and GPU-ms A/B before it is claimed to move either. **Live A/B done (T2, 2026-12-11):** `43556c7` vs the same tree with `db92055` reverted (own warmed store), outside / series-x, 3 serialized `--gpuprof` captures each: dispatch `23.47 / 23.39 / 25.29` (mean `24.05`) vs `24.26 / 23.61 / 23.36` ms (mean `23.74`), `f22a76fc` `1.87` vs `1.85` ms mean: **GPU-neutral** within the ~2 ms capture noise; kept as a correctness fix.
- **Lane conditions are joined from their AND/OR parts, oldest first (`#259`; offline and live T2 measured):** `boolean()` built a condition node by node from its decision diagram, `a & (b & (c & x))`, so guards under one parent shared no mask: every outer test stayed in an SGPR and each guard was recomputed from all of them. `Bools::factors` (`greenfield/vkshader/src/structure/factors.rs`) splits a condition into conjuncts or, by De Morgan, disjuncts, and the lowering joins them oldest first (`BOXON_SHADER_OPT` bit `256`, on by default; `63` turns it off; `TRANSLATOR_VERSION = 17`). `vk-xlcost` on RADV NAVI21, off -> on: `2bf91065` SGPR spills `1641 -> 824`, instructions `36851 -> 31653`, SALU `12013 -> 8629`, waterfalls `49 -> 51`; `230256e2` spills `754 -> 675`, instructions `26478 -> 25303`; all `2763` compute shaders of the store: SGPR spills `493840 -> 425798` (`-13.8%`), instructions `-4.8%`, SALU `-14.0%`, VGPRs and VGPR spills not up anywhere, `781` shaders spill less and `12` more (each of those `12` still has fewer instructions and less SALU; worst `221925bf` spills `196 -> 456`, instructions `47896 -> 42930`). All `25779` containers translate both ways; the `19141` whose DXIL changed pass `dxil-probe` + `spirv-val`. The OR half carries most of it: AND parts alone gave `2bf91065` `1518` spills.
  - **Live A/B (RX 6800, `outside`, series-x, 2026-12-11; `BOXON_SHADER_OPT=63` -> `319`, `n=3` interleaved, one `gpuprof mode=op` frame and a 300-frame window per run):** total dispatch `25.20 -> 24.10 ms` (`-4.4%`; `63` runs `24.60-25.64`, `319` runs `23.67-24.49`), frame time `48.32 -> 46.76 ms` (`-3.2%`), p95 `54.5 -> 52.1 ms`, `0` faults / dropped / translated. The two target shaders did **not** move (`2bf91065` `0.116 -> 0.132 ms`, `230256e2` `0.079 -> 0.080 ms`): this scene dispatches them too little to rank (`2bf91065` `1-5` indirect groups). The gain is spread over other pipelines (`f22a76fc` `1.99 -> 1.70 ms`; `91` of `881` lower in all three `319` runs than in all three `63` runs, `17` higher). 1% low is dominated by single outliers in both arms.
  - **Measuring this scene:** `--stage1` early exit can fill the 300-frame window with the fast transition that follows world entry (`90-165 fps` means seen under host load); pass `--no-early-exit`.
  - **What still spills is not only lane masks.** Following each spilled dword of the old translation back through copies and reloads (linear ISA order, approximate): `2bf91065` `45%` boolean algebra, `46%` descriptors and `s_buffer_load` constants; `230256e2` `32%` / `63%`. With every guard deleted (an incorrect what-if) `230256e2` only went `754 -> 689`. The long-lived descriptors and constants (most likely RADV merging the title's repeated loads into one value each; unproven) are the next target.
  - **Measuring without a GPU:** build only `src/amd/drm-shim/libamdgpu_noop_drm_shim.so` from the Mesa release that matches the installed driver (`-Dtools=drm-shim -Dvulkan-drivers=amd -Dllvm=disabled`), then run `vk-xlcost` with `LD_PRELOAD=<shim> AMDGPU_GPU_ID=navi21` (inside `bwrap --dev-bind / / --tmpfs /dev/dri` to be sure). It reproduces the card's `1641` / `754` spills and `36851` instructions exactly.

## Verified Present-Path Facts (Keep)

## Verified Present-Path Facts (Keep)

- **Present enlargement adds no default sharpening (`#246`):** A title frame smaller than the window used to get a default `0.25` RCAS pass from `default_rcas_sharpness(enlarge=true, sharpen=0.0)`. Series S at `1920×1080` in a 1440p/4K window therefore sharpened every edge even with `sharpen = off`, unlike Scarlett's display scaler. The default is now `0.0`; RCAS runs only when the user sets sharpening. Live A/B on the same cutscene subtitle (`2560×1440` window, `1920×1080` title frame): baseline edge acutance `45.67` vs fixed `39.38` (`-13.8%`), with identical text bbox and mean luminance. Regression test: `present::fsr::tests::finds_fsr_library_in_temp_dir_and_picks_rcas_sharpness`.
- **Locked console profiles split internal render scale from external output (`#246`):** The game's own FSR DLL measures Quality mode as a **1.5× upscale** (`0.67` internal): `1280×720` → `1920×1080` on Series S and `2560×1440` → `3840×2160` on Series X (Leonida `docs/d3d12_vulkan.md` A.3, `runtime/test/fsr_dispatch_test.cpp:716-788`). PresentX supplies the external `1920×1080` or `3840×2160` output plane. `LOCKED_PROFILES` therefore sets Series S `1920×1080` @ `0.67` and Series X `3840×2160` @ `0.67`, with native frame pacing, `sharpen = 0`, `aniso = off`, and native mips/shadows. `max` (`3840×2160` @ `1.00`) is a benchmark preset that over-renders internally, **not** the console mode. `write_overlay_conf` writes `profile_mode = series-s|series-x` plus the internal scale; `runner.rs` exports `BOXON_PROFILE_MODE` and `BOXON_RENDER_SCALE = 0.67`; the in-game Renderer/Display tuning rows are locked while `profile_mode` is a console profile. The title's own unpached `own_scale` path asserts under emulation (`0x80000003`, even at `2560×1440` output), so the loader must drive the console's internal scale explicitly. The RCAS fix above removes the extra present-stage sharpening when the 1080p Series S frame is enlarged to a 1440p/4K window.

---

## Ruled-Out Performance Experiments (Do Not Repeat)

- **`amdgpu.vm_update_mode=3` (CPU page-table updates, `#236`, reboot test 2026-12-11):** cutscene `-49–60%`, but in-world 1% low `16.8 → 13.6`, p95 `52.9 → 55.6 ms` (`n=4`), early-world `>80 ms` frames `0 → 29`. The page-table work is real but only moves, onto in-world frames. Not a shipped or recommended setting.
- **Host-to-GPU submission bubbles in steady frames (`#258`, closed):** the `VKB_LAT` GPU queue meter (`3583be0`) measured `46.85 ms/f` busy vs `1.27 ms/f` median idle; the `22.6 ms` `inter_cb_gap` was a `gpuprof` artifact. Do not restructure submission for steady-state frame time (details in U5).
- **Dropping the guard's `select(guard, new, old)` where no lane outside the guard observes the value (`#259`):** a backward lane-demand fixpoint over the SSA program (sound form: only lane-by-lane VALU reads narrow the demand) dropped `175` of `2bf91065`'s `1673` guarded VGPR writes and moved SGPR spills `1641 -> 1649`, `230256e2` `754 -> 747`. Counting memory and image operands by their guard too (unsound as written) dropped `444` and moved no further spill. The rest are real merges of if-converted branches: their values reach unguarded loads, samples and compares. Not committed.
- **`SlotPrepPool` Dekker Spin-Then-Park (`Slice 6B`, `#197`):** Busy-spinning worker threads (`8192` loops across `11` workers) before parking regressed `slots: parallel prep` (`253–268 ms -> 255–330 ms`), `fast_parallel` (`95–113 ms -> 112–148 ms`), and `live: slot_reads` (`535–616 ms -> 528–770 ms`) due to CPU/SMT contention. Reverted cleanly.
- **`spv_pass::flatbda` `PhysicalStorageBuffer` Rewrite for `USER_MEMORY_BASE` Flat Views (`Slice 7C`, `#196`):** Replacing `ResourceHeap[USER_MEMORY_BASE + clamp(slice, 64)]` with BDA loads/stores cut offline `vk-xlcost` waterfalls (`114–339 -> 0–87`) and shaved `-1.18 ms/f` across 7 `mem=True` shaders in `gpuprof`, but per-access 64-bit address + OOB-select arithmetic increased VGPRs (`56->64`, `96->112`) and sacrificed read-only SRV cacheability on binding 4. Live 60s verification regressed on both cold (`p50 19.58 fps`, `p99 407.2 ms`) and warm (`p50 19.54 fps`, `p99 429.3 ms`) caches vs `21.05 fps` / `372.9 ms`. Reverted cleanly.
- **`Tape::take` Round-Robin Worker Dispatch & Lazy `WorkerState::retire` (`Slice 8C`, `#199`):** Rotating small/singleton batches round-robin across `vkback-rec0..7` and raising `WorkerState::retire` high-water threshold from `16` to `128` inflight CBs when `free > 0` failed the kill switch in live 60s verification (`/tmp/boxon-slice8c-taperr`): `submit thread: wait for the taped lists' replay` mean rose (`400.1 -> 437.8 ms/window`, steady peak `907 -> 1,018 ms`), `low1_fps` slipped (`1.69 -> 1.57`), and `p99_ms` rose (`413.6 -> 430.1 ms`). `vkback-rec` replay cost is dominated by RADV command-buffer emission, not singleton worker pinning or `vkGetSemaphoreCounterValue` calls. Reverted cleanly.
- **Bounding/Trimming `Tape` Worker Pools at `WORKER_FREE_CAP = 64` (`Slice 8D`, `#194`, `#199`):** Capping `WorkerState::free` at `64` per worker and running `vkFreeCommandBuffers` + `2s` `vkTrimCommandPool` in `WorkerState::retire` lowered peak VRAM (`14,843 -> 14,660 MB`, `-183 MB`) and `p99_ms` (`413.6 -> 340.6 ms`), **but** freed/re-allocated `30,228` CBs over 60s (`1,462–2,554` CBs per 60f window), regressing `submit thread: wait for the taped lists' replay` (`400.1 -> 550.5 ms/window`, peak `907 -> 1,629 ms`) and `low1_fps` (`1.69 -> 1.40`), failing the kill switch. Calling `free`/`trim` on the `vkback-rec` critical path causes RADV CB alloc+VA unmap churn. Reverted cleanly.
- **`FLAT_VIEW_TAIL` Cross-Slice Fixup Elision & Scalar-Uniform `memory_smem` (`Slice 9A`, `#196`):** Anchoring `memory_loads` at `min(off)`, eliding cross-slice fixup lookups when `delta + 4*n <= 65_536` (`FLAT_VIEW_TAIL`), and emitting `non_uniform = false` handles for `memory_smem` passed Stage 1 offline `vk-xlcost` (`f22a76fc` waterfalls `118 -> 87`, `Code_size -31.9%`, `0` spills), **but** failed Stage 2 live `--gpuprof` (`/tmp/boxon-slice9a-memflat`): `gpuprof` regressed `30.37 -> 37.86 ms/f` (`f22a76fc` `2.27 -> 3.18 ms`), `p50_fps` dropped `20.2 -> 13.2`, `p99_ms` rose `383.7 -> 517.5 ms`, `texcheck_dirty` hit `4`, and `shot-1.png` showed missing character torso geometry in the cutscene. Reverted cleanly (and restored `TRANSLATOR_VERSION = 14`).
- **Sub-Chunk Coalesced Mapping Demotion (`Slice 9B`, `#194`):** Scanning non-pool (`!is_pool`) mixed chunks for whole `umem::Mapping` intervals overlapping `clean_tex` that individually pass `mapping_reject_reason` yielded `sub_elig=0 (0 MB) pool_tex=0` in live 60s telemetry (`/tmp/boxon-slice9b-subdemote` `vk.log:687`: `chunks total=47 (3008 MB) tex_overlap=512 MB direct_pin=1590 MB view_addr=256 MB d3d_buf=64 MB target=768 MB untouched_buf=320 MB`). None of the `512 MB` `tex_overlap` chunks are `PoolState`-backed (`pool_tex=0`), yet every `umem::Mapping` touching a clean placed texture is a large coarse mapping that also overlaps pinned/target/view ranges (`sub_elig=0`), so whole-mapping sub-chunk selection cannot demote without 64 KiB page splitting (and at most 512 MB of the 3,008 MB `umem` VRAM overlaps `clean_tex`). Reverted cleanly.
- **`SyncScopes` Destination-Access Enumeration & Per-Draw Read-Only DSV `att_written` Lookup (`Slice 196-B`, `#196`):** Replacing `MEMORY_READ | MEMORY_WRITE` in `step_to_cs` / `step_to_gfx` / `attachment_barriers` and querying `snap.images.get(&d.resource)` in `WorkerCtx::pre_op` to exclude read-only DSVs from `att_written` moved `attachment_barriers` by only `-2/2,352` (`-0.08%`, because `D32_SFLOAT_S8_UINT` passes leave stencil writable or resolve `cur_depth_fmt` inside `draw_call` after `pre_op`) while adding `+0.7 ms/frame` CPU list-recording time (`5.5 -> 6.2 ms/f`, steady `p50` `21.8 -> 21.5 fps`). Reverted cleanly.
- **Dispatch cost audit of the hottest compute shaders (`#228`, offline `vk-xlcost` on RX 6800 / RADV, T1):** all `20` census shaders re-measured with `vk-xlcost` (`greenfield/tools/xlcost/compare.py` for the tables; `vk-xlcost --wave 32|64` for the what-ifs).
  - **Waterfalls are the console's own, one per descriptor.** `waterfall.compares == reads == loads == handles` in every waterfall shader (`2bf91065` `64`, `82a2ad6d` `68`, `6d7fe774` `54`, `3592426e` `32`, ...): each console `v_readfirstlane` + `v_cmp_eq` + `s_load_dwordx*` loop becomes one non-uniform handle and RADV's one loop, so the count is the console's. The offset each loop reads is `v_readfirstlane_b32` of a per-lane VGPR that neither `made::find` (scalar-derived) nor `alike::find` (greatest fixed point) nor the DXIL `uniformity::group_uniform` (`BOXON_SHADER_OPT=191`, byte-identical DXIL) proves uniform, in every one of the `8` shaders with such loops: it comes from loaded per-lane data. There is nothing to scalarise statically; clearing `nonUniform` would be the Slice 9A hazard. `3592426e`/`f22a76fc`/`6d7fe774`/`36f04a4e` also carry `162/80/203/83` `memory()` lookups (title memory by address, one per distinct pointer of a BVH walk: the pointer-chasing loads of one run already share a view, adjacent runs never share an address). Letting a run reach across up to `48` arithmetic instructions to its next load of the same address pair changed no DXIL byte of the `20`: ruled out.
  - **Wave32 is required, Wave64 is not a gain.** The `11` wave32 shaders keep `[WaveSize(32)]` because of `readlane`/`dpp`/`permlane`/`mbcnt`/mask-as-data/wave-wide branches (`BOXON_WAVE_WHY` lists only the wave64 stays) and their groups are `32` threads (`32x1x1` or `8x4x1`): a 64-lane wave would run half empty and cross-lane code would read the wrong lanes. As a pure what-if (`--wave 64`, not correct) the numbers worsen where they matter: `2bf91065` SGPR spills `1641 -> 3118`, instructions `36851 -> 40274`, `230256e2` spills `754 -> 1949`, VGPRs `144 -> 168`, `6d7fe774` VGPRs `96 -> 120` and `0 -> 92` spills; `3592426e`/`f22a76fc` show VGPRs `128 -> 96`/`88` and subgroups/SIMD `8 -> 10` but at `32` of `64` lanes. The `9` wave64-by-default shaders (`6a04b371`, `0e45e59e`, ...) at `--wave 32`: instructions equal (`+-16`), VGPRs `+0..16`, no spills, no gain offline; `3cea4534` and `e30970f1` (`32`-thread groups, no subgroup ops, so no required size and RADV picks `64`) are the only ones a Wave32 request could help, through lane utilisation that RADV's statistics do not show: unmeasured, not changed.
  - **SGPR spills (`2bf91065` `1641`, `230256e2` `754`) are lane-mask pressure, not a switch.** `~4,400` of `2bf91065`'s `38,000` ISA lines are `s_and/s_andn2/s_or/s_cselect` lane-mask algebra of nested per-lane guards, `355` `s_load_dwordx4` descriptor loads (each followed by RADV's descriptor fix-up), and loop-carried `s_mov` rotations; a linear liveness over the ISA puts the long-lived values at `s_mov_b32/b64` (copies at joins), `s_load_dwordx4`, `v_readlane_b32`. None of these moved with any translator switch: `BOXON_SHADER_OPT=0/55/59/127/191`, `WAVE_WIDE`, `WAVE_DEEP_SKIPS`, `WAVE_OWN_BITS`, `HELPER_OWN`, `FIRSTLANE_OWN`, `WAVE_LOCAL`, `WAVE_PAIRS`, `GROUP_SYNC`, `STRICT_JOINS`, `COHERENT_VIEWS`, `BVH_FENCES` changed the spills by `0`; `HALF_VIEWS=0` `-2`, `BVH_BOUNDS=0` `0`, `HEAP_FIRST_LANE=1` `-61/-51` (`3.7%/6.8%`, instructions `-0.7%/-0.5%`), `RDNA_FLOAT=0` `+140/+75`. Removing the guard algebra means re-deriving guards instead of keeping masks live in `structure`/`lower`: an architectural change, not attempted here. (Done in part by `#259`, which also measured that masks are less than half of these spills: see Verified Translation Facts.)

### Diagnostics build logging cap (`#252`)

`boxon-core::logging` installed a `LevelFilter::TRACE` layer **and** the `BOXON_LOG` filter in diagnostics builds. `tracing::enabled!` consults the union of layers, so the default `info` filter still enabled every `DEBUG` callsite and its field formatting. `boxon-diag.exe` therefore booted far slower than the release binary and missed the smoke-gate world window.

`cap_for()` now caps the global maximum at the configured filter (still bounded by the build: `TRACE` for diagnostics, `INFO` otherwise). A diagnostics build at `info` no longer executes debug-only blocks; `BOXON_LOG=debug` still enables them. Unit tests cover both (`info` keeps debug off, `debug` is on only in diagnostics builds). Live verification of `boxon-diag.exe` remains pending a free GPU.

### Demotion migration stalls the title 99-155 ms (`#235`)

- **T2 (runtime-attributed, `9c78dfc` `VKB_LAT`):** `migpause` -> `migend` 110-140 ms per 60-present scan; the first range's fence wait 27-74 ms (queue FIFO and timeline waits for the frame in flight), every later range 1.4-4.7 ms.
- **Change (T1 until the live A/B):** one batch per scan class, so the per-range fixed cost is gone; demotions release the renderer pause after the submit and wait for the fence on the `boxon-demote` thread, off the title's send path. Kill switch: `migpause` -> `migend` `< 30 ms` per scan, and no title stall `> 50 ms` attributable to demotion, in a Series S / Series X outside-save `VKB_LAT` capture.
- **Argument for releasing the pause (not a lock):** the demoted ranges exclude pinned buffers, `view_addr` and D3D12 buffers, are clean placed-texture sources or dead target backings, and take no GPU writes; a GPU write submitted between the copy and the rebind would be lost, which needs a descriptor made after the scan for memory the planner judged dead. Compactions move live buffers and keep the pause.
- **Not resolved by this (hand-off to `#236` / `#231`):** the claim, `title_memory_remapping()` and the frozen CPU views are still held from submit to complete, so a title mapping call or a write to a frozen block waits for the fence; and `vkback-live` waits in `maporder::wait_done` for a remap that waits on that lock. Moving the freeze out of the wait needs a write detector that does not hold `MAPPING`.

## U4 — Variable Rate Shading execution (`#214`) — T0 until a live run

VRS is implemented end to end (device enable, dynamic state, `vkCmdSetFragmentShadingRateKHR` on the serial and parallel paths, Tier-2 `R8_UINT` attachment, `vrs_mode` control) and unit-tested, but nothing was run on a GPU in the implementing session (shared GPU), so these stay **T0** until a live run (`VKB_VRS_MODE=native` vs `off`, 80 s run on a bench save, 3 runs for noisy scenarios):

- **Does the title use VRS at all, and which tier?** The diagnostics census (`RSSetShadingRate` / `RSSetShadingRateImage` counts, combiners, image formats) answers it; `vk.log` prints `vrs: tier ..., mode ...; RSSetShadingRate N, RSSetShadingRateImage N; set_fragment_shading_rate N (coarse N), passes with attachment N, images rejected N, bad values N`. If `coarse` stays 0 and no attachment passes, the title does not use it and the feature is inert (no regression).
- **Attachment texel size vs the title's tile size.** The texel size is derived as `ceil(render / image)` rounded to a power of two and must lie in the device's `[min, max]`; an image whose implied tile is outside is rejected (`images rejected`), not clamped. If the title uses 16x16 tiles on a device with only 8x8, Tier-2 will never attach: a real finding, not a bug.
- **Shading-rate image synchronization.** The image stays `GENERAL` like every backend image, and the existing barriers are assumed to cover `FRAGMENT_SHADING_RATE_ATTACHMENT_READ`. GPUVM or validation errors on the attachment would show otherwise.
- **Dynamic-state placement in graphics pipeline libraries.** `FRAGMENT_SHADING_RATE_KHR` is added to both pre-raster and fragment libraries; a driver that wants it on one only would fail pipeline creation, which would show at start.
- **`Sum` combiner changed to Vulkan `MUL`** (was `MAX`, an approximation). D3D12 `Sum` adds the per-axis log2 rates, which is exactly a multiply of the fragment sizes (vkd3d-proton does the same). Devices without `fragmentShadingRateNonTrivialCombinerOps` degrade to `KEEP`.
- Kill switch: `VKB_VRS_MODE=off` must give a frame identical to a device without the extension (`VKB_LIVE_SHOT` compare), and `native` must show the same frame where the title requests only 1x1; any difference at coarse rates is expected (that is the feature).

---

## U5 — Host-to-GPU submission bubbles (`#258`, closed) — premise falsified for steady frames (T2, Do Not Repeat)

The `22.6 ms` `inter_cb_gap` (of a `67.2 ms` frame) in `#258` came from a `gpuprof` frame and does not show that steady frames starve the GPU:

- **T1 (code):** that frame starts on a drained queue (`gpuprof.rs` `gpu_prof_start_mode` → `wait_gpu()`), records every list serially (`live/execpar.rs` `can_parallel_lists` is false while `marks_on`), and had no timestamps in the setup command buffers (fills, uploads, RT builds counted as gap; the batched graphics-queue ones are stamped now, async compute fills and `one_shot` submits still are not). `active` therefore now includes setup spans and is **not directly comparable** to the earlier `44.7 ms` active / `22.6 ms` gap captures.
- **Arithmetic from the same capture:** the settled run averaged `21.2 fps` (`47.2 ms/frame`) against `44.7 ms` of stamped GPU work in the profiled frame. If a steady frame does the same work, it has at most `~2.5 ms` of idle, not `22.6 ms`. One capture against a run mean, with `~2 ms` capture noise: a hypothesis, not a measurement.
- **Static, steady live frames:** no `wait_gpu()` caller is on the path (`submit` waits only without batching, with `VKB_PEEK`, or on the staged descriptor ring; `begin_list` only for a recording's CPU writes).
- **Result (RX 6800, `outside`, series-x, `VKB_LAT`, 2026-12-11; two runs, the last five in-world 60-frame windows of each):** median busy `46.85 ms/frame`, median idle `1.27 ms/frame` (mean `2.15`, range `0.79-7.17`). Under the `3 ms` threshold below: no submission-scheduling change for steady-state frame time; steady frames are GPU-bound. Windows above `3 ms` hold single `40-90 ms` gaps (hitches, cause not attributed).
- **Discriminating test (run, see above):** one `--stage1` run with `VKB_LAT=<file>`; read `gpu queue since the last line: ... idle N ms/frame`. `N < 3`: no host bubble worth a scheduling change; close the premise and rank GPU time (`#259`). `N >= 5`: attribute the gaps from the same trace (`submit` / `gpu` / `gpuend` / `present` events) before editing.
- **Transfer-queue offload (evaluated, not implemented):** the RADV device used here (`vulkaninfo`) exposes no transfer-only family with the default driver settings (families: graphics, compute+transfer+sparse, video decode, video encode, sparse), so `umem::Memory::transfer_queue()` is `None`. `#258` names `RADV_EXPERIMENTAL=transfer_queue` as the way to get one; not run here. With it, only `umem`'s migration copies would move (`umem/src/migrate.rs`): nothing in `vkback` submits to `Dev::transfer_queue`. Texture refills already go to the async compute queue (`fill.rs` `submit_async_fills`, `#102`), but they wait for all earlier graphics work and the next graphics batch waits for them, so they do not overlap it. Whether that handoff costs or saves is **T0**: A/B `VKB_ASYNC_QUEUES=0` against default on a streaming scenario, comparing the `gpu queue` idle and the `rec:  setup flush: async queue fills` count.
- **Candidate if `N` is high (T0, not implemented):** `vkback-submit` waits for the tape replay of *every* queued batch before one `vkQueueSubmit` (`submit.rs` `start_submitter`), so a finished batch waits for a later one still replaying. Sending the finished ones first costs extra submits; only worth it if the trace shows the queue empty during `submit thread: wait for the taped lists' replay`.

---

## U6 — Scalar buffer loads under `robustBufferAccess2` (`#263`) — T2 for a small per-shader gain, no frame-time win; default stays off

- **Static observation (from `#263`):** a large share of the hottest shaders' scalar buffer loads sit in contiguous 2-4 dword runs; RADV puts uniform and storage buffers in NIR's `robust_modes` under `robustBufferAccess2`, which blocks merging where the 32-bit offset could wrap.
- **Opt-in, off by default:** `VKB_BUFFER_ROBUSTNESS=1` lowers both classes to `robustBufferAccess` per pipeline (Obligation `O34`).
- **Offline (`vk-xlcost`, RX 6800, Mesa 26.3.2), unset -> `=1`, buffer load instructions:** `f22a76fc` 331 -> 142 (VGPRs 128 -> 96), `6d7fe774` 863 -> 455, `3592426e` 626 -> 290, `36f04a4e` 354 -> 161, `2dc364df` 49 -> 42, `2bf91065` 522 -> 478. Code size shrinks 0-6%, SGPR spills are unchanged, and RADV's latency estimate moves both ways. Shaders with no raw buffer loads (`df11dcd0`, `9938c251`) compile identically.
- **Live (`outside`, series-x, `--stage1 --no-early-exit --gpuprof`, 2026-12-11; one `main` run vs two `=1` runs, one `gpuprof mode=op` frame and a 300-frame window each; `11846`/`11847` pipelines made with level-1, `0` faults, `0` dropped lists):**
  - five hot compute shaders (`f22a76fc`, `6d7fe774`, `2dc364df`, `3592426e`, `36f04a4e`): `6.03 -> 5.78 / 5.42 ms`;
  - pipelines present in all three frames: dispatch (15) `9.67 -> 9.37 / 9.54 ms`, draw (6) `5.90 -> 5.39 / 5.67 ms`; `df11dcd0` (no raw loads) `0.51` in all three;
  - whole-frame totals are noise (periodic passes land in some frames only): dispatch `24.35 -> 23.87 / 26.89 ms`, draw `18.43 -> 17.48 / 18.34 ms`;
  - frame mean `46.87 -> 48.02 / 46.94 ms`, p95 `50.77 -> 55.65 / 51.88 ms`: no headline gain.
- **Bake cost:** the level-1 variants are separate cache entries (`209.6 -> 297.8 MB`, `45.5 s` to bake `7573` recorded pipelines).
- **Bounds check (partial):** a `=1` `shot-1.png` of the settled `outside` view matches `main`'s apart from animation. One view does not prove the end-of-view case: on RDNA2 a raw MUBUF load whose end passes `num_records` may read zero for **all** its dwords, and the title's own exact-range views have no tail (`FLAT_VIEW_TAIL` covers flat views only).
- **Flip the default only if:** an interleaved `n>=3` shows a frame-time or total GPU win, and the other bench scenarios pass a visual check.

---

## U7 — Compute-derivative enablement on a live device (`#266`) — live run done (T3 for enablement); two cases untested

The device enables `VK_KHR_compute_shader_derivatives`, which `42` translated mesh shaders already declared. Verified on an RX 6800 (RADV NAVI21), 2026-12-11:

- **Query:** `umem::derivatives::of_selected_gpu` gives `quads`, `linear` and `mesh_task` all true, matching `vulkaninfo`.
- **Cache:** `vk-store warm` translated `25779` shaders with `0` failed and no `compute derivatives` warning; all `25779` SPIR-V modules and their metadata are byte-identical to the previous build's database; `bake-pipelines` `0` failed.
- **Live (`outside`, series-x, `smoke-gate.sh`):** the run read the database `warm` had made (`0` shaders translated), `0` faults, `0` dropped lists, and the settled frame matches the previous build's apart from animation and traffic. Texcheck reports a few non-dirty differences on small `128x72` textures both with this change (`2` of `64`) and without it (`5` of `64`).

Still open:

- **Validation layers.** Not installed on the test machine, so not run. Expected: the capability / extension VUIDs for those mesh pipelines are gone, nothing new appears.
- **GPUs without it.** The `--no-mesh-derivatives` modules pass `spirv-val` offline; their rendering on such a GPU is untested.

---

## U8 — Remaining sparse binds for GPU-visible streaming views (`#260`) — T2 live in-world run done; cutscene kill switch not yet run

- **Banked, pool window unbound (T1 until a live run):** the HLE's pool window queued sparse binds although nothing on the GPU can name it. The `#236` driver-lever run measured skipping them at SDMA page-table jobs `-30%`, cutscene frames unchanged (masked, `AGENTS.md` Rule 17). That figure predates `O30`, so the share of what is left is not known. Kill switch: `umem so far:` shows `in the pool window left unbound` > 0 and `binds queued` falls against the base build over the same cutscene, with `0` GPUVM faults.
- **Live, in-world only (T2 for "wired and fault-free", kill switch not met; RX 6800, `outside`, series-x, 2026-12-12; `n=5` on `16f53f7` vs `n=5` on this branch, interleaved, 300-frame windows, `VKB_LAT`):** `in the pool window left unbound` is `95-98` per run (`0` on `16f53f7`), `0` GPUVM faults, `0` dropped lists, a clean `shot-1.png`. **`binds queued` did not fall:** `91183 / 86148 / 86968 / 84123 / 84092` (mean `86503`) on `16f53f7` vs `95027 / 84249 / 86602 / 84077 / 84978` (mean `86987`) here; sent after merging `~29-38k` in both. Frame mean `47.72` vs `47.83 ms`, p95 `53.66` vs `53.84 ms`, GPU busy `46.68` vs `46.63 ms/frame`: no regression, no gain. **The kill switch names a cutscene and none was run**, so the `-30%` page-table-job figure above is neither confirmed nor refuted; in-world, the window is `~100` views of `~86k` queued binds. The `locate_span` buffer-end fix is a standalone T1 correctness fix with its unit tests and stays regardless. `sparse bind flushes` is bimodal on both builds (`1160-1400` or `~1850`; one `16f53f7` run read `1713`), so it is not a `#260` effect.
- **Rejected by design, lazy bind on first descriptor/slot use:** shaders reach title memory by addresses they compute at run time (flat views over the title window, `flatviews.rs`; `global_*` walkers, BVH nodes), which the CPU does not see before the submit. An unbound page reads zeros and drops writes with no fault (`residencyNonResidentStrict`), so one missed reference is a silent wrong picture. Revisit only with a complete set of the ranges a submission can reach.
- **Rejected by design, copy-only title views:** a view's use is not known when the title maps it. The view-space classes say what the console's GPU *may* address, not what it only copies from, and one streaming space holds textures (copy/detile sources) next to buffers that shaders read in place. `CPU_CACHED` (`O30`) is the only class the console's GPU cannot address.
- **Open (T0), bind and unbind of one range before any submission:** `queue_bind` replaces a still-pending bind with the unbind, which is then sent although the range was never bound on the GPU. Cheapest test: count in a `UMEM_BINDLOG` cutscene capture the `coalesced` unbinds whose range had nothing bound before the batch. No code until that count is a real share.

---

## U9 — `index_slots` pacing storms during streaming bursts (`#233`) — T2 live in-world run done: wired, no measurable gain

- **Static (T1):** the `<= 128x128` exemption (`is_packed_tail_sized`) covers 2D only, so 1D lookup tables were refused by the 256-image count; and every further slot of a refused texture ran the whole `write_slot` path again.
- **Change:** textures `<= 4 KiB` are outside the count budget; repeats of a pacing decision are answered by `write_placed_texture_slot` (obligation O37). Not run on a GPU in the implementing session (shared GPU), including the device test `further_slots_of_a_paced_texture_skip_the_full_write_233`.
- **Expected size (from the T2 evidence pass in the `#233` comment):** small. Fallbacks cost about 1 µs each, `slots: fast_serial` is mostly needed image creation, the textures paced in those runs were mostly not tiny, and the cutscene frames were limited by kernel page-table work (`#236`).
- **`fb_tex_miss` is counted in parallel prep, before the commit,** so the repeat path does not lower it; it lowers `slots:  commit: fallback (slot_read_one)` per miss. Count the repeats in `slots: paced repeat, ... (count only)`.
- **Kill switch:** per streaming window, `slots:  commit: fallback (slot_read_one)` time per `fb_tex_miss` falls and the repeat counters are `> 0`; in-world FPS / 1% low unchanged; `shot-1.png` clean.
- **Live (T2 for "the repeat path runs", kill switch not met; RX 6800, `outside`, series-x, 2026-12-12, runs as in U8):** `slots: paced repeat, no image` `10.9k-14.2k` and `lower mips` `0.8k-2.2k` per run (counters `> 0`, `0` faults, `0` dropped lists, `shot-1.png` clean, FPS / 1% low unchanged). **Fallback time per `fb_tex_miss` did not fall:** `1.28 / 1.17 / 1.35 us` on `16f53f7` (the cached `main-40c6289` baseline `1.55`) vs `1.52 / 1.02 / 1.27 / 1.64 us` here (`slot_read_one` `349 / 347 / 363 ms` vs `375 / 289 / 321 / 442 ms` per run); `slots: fast_serial` `953-972` vs `913-1000 ms`. Matches the expectation above (about `1 us` per fallback, the rest is needed image creation): the change is correct and harmless here and buys nothing measurable in this scenario. A streaming-burst scenario (cutscene) was not run.

---

## U10 — Title compute queues on a Vulkan queue of their own (`#264`) — T2 census done: kill switch met (`overlap` 2.9 ms), recommend shelving

- **Observed (code):** vkback gives every title queue's lists to one Vulkan graphics queue in submission order (`live.rs` `call_inner` / `release`). Title fence signals and waits emit no GPU synchronization, and a memory-value wait counts as met when its write was only submitted (`value_met`). Boxon's own compute queue carries texture fills only (`fill.rs`).
- **Hypothesis (T0):** title `kind == 2` queues carry `>= 3 ms/frame` of work that could run beside the graphics work.
- **Cheapest discriminating test (T2):** the queue census (`queuecensus.rs`, part of every gpuprof report, no extra switch): `VKB_GPUPROF_MODE=pass ./tools/bench-scenarios.sh --stage1 --gpuprof --no-build`, 3 runs. Read `gpuprof queue kind=...`, `gpuprof queue_sync:` and `gpuprof async_overlap:`.
- **Kill switch:** `bound < 3 ms` or `overlap < 3 ms` in `>= 2` of 3 runs: shelve (`shelved-masked`). `overlap` is an upper bound (no shared shader units, ownership transfers, vkback barriers or title CPU waits). It also covers one frame only, so a title that kicks compute for the next frame reads low: check the `queue_event` lines for compute waits `outside the frame` before shelving on `overlap` alone with a large `bound`.
- **Live census (T2; RX 6800, `outside`, series-x, 2026-12-12; two profiled frames, `mode=pass` and `mode=op`, both `0` faults, `0` dropped lists):**

  | | `mode=pass` | `mode=op` |
  | :--- | ---: | ---: |
  | direct queue (`kind=0`) | `42.04 ms` (`186` lists, `2045` dispatches, `7947` draws) | `44.87 ms` |
  | title compute queues (`kind=2`) | `3.75 ms` (`10` lists, `1433` dispatches, `0` draws) | `3.87 ms` |
  | `bound` / `overlap` / kill switch | `3.75` / `2.92` / `3.00 ms` | `3.87` / `2.90` / `3.00 ms` |
  | serial -> two-queue model | `45.79 -> 42.86 ms` | `48.74 -> 45.83 ms` |

  `queue_sync`: `20` signals, `0` fence waits, `23` label waits (`22` cross-queue, `1` outside the frame). All `10` compute submissions wait on a graphics write **of the same frame** and the graphics queue waits on their results in the same frame (`queue_event` lines), so the next-frame caveat above does not apply: nothing is kicked for the next frame. `overlap` is `2.9 ms` in both frames, `0.1 ms` under the kill switch, and is an upper bound. **Verdict:** `overlap < 3 ms` in `2` of `2` runs, so the kill switch is met for `>= 2` of 3: recommended disposition `shelved-masked`; **the issue is left open for the coordinator** and no queue row is written yet. A third run would only add a sample to an already decided rule. Reopen only if the title's compute work grows past `~6 ms/frame` in a scene (`bound`), or a scene shows compute lists with no same-frame graphics dependency.
- **No routing exists yet** (Rule 11). What routing has to replace, from the code:
  1. Queue order as the only ordering: every title fence and memory-value edge between queues needs a semaphore.
  2. One timeline with in-order serials (`bump_serial`): retirement, arena reuse and umem's `reader_reserve` need a second timeline and the minimum of both.
  3. Command buffers come from graphics-family pools: compute lists need compute-family pools, and barriers with no graphics stages.
  4. Barrier tracking (`sync.since` / `pending`) carries across lists as one stream: it needs one state per queue.
  5. Color targets are `EXCLUSIVE`: ownership transfers, not `CONCURRENT` (DCC).
  6. umem's third queue of the compute family is already taken by texture fills.

---

## U11 — `VK_KHR_dynamic_rendering_local_read` for draw-bucket pass splits (`#265`) — T2 census done: `C = 5`, `0.011 ms`, recommend shelving

**Question:** does keeping render-target reads inside one dynamic rendering instance save at least `1 ms/frame` of the Series X draw bucket (`~18.8 ms`)? No extension or feature is enabled and no switch exists yet: only the census below.

**What splits a render pass today (code reading, both recorders: `backend_init.rs` `pre_op` / `same_pass`, `sync.rs` `pre_op_precise`, `live/execworker.rs` `pre_op`):** a change of color targets, depth target or shading-rate attachment; **any** title barrier that needs synchronisation, whether or not it names an attachment; a WAR or narrow pending barrier; a second pass writing an attachment already written; any dispatch, copy or clear; the clamp prologue of an `ExecuteIndirect` (new command buffer); the end of a list. All attachments are `LOAD` / `STORE` in `GENERAL`.

**What local read could cover (static):** only a fragment shader reading *its own pixel* of an attachment, with every attachment of the merged work declared at `vkCmdBeginRendering` (one extent, sample and layer count, `<= 8` color views, one depth view) and no compute or transfer work in between. Compute reads, resampling passes and neighbor-pixel filters are out.

**Census (`gpuprof/passsplit.rs`, in every `gpuprof` report, no cost outside the profiled frame):**
- `gpuprof passsplit: passes= reopened_same_targets= attachment_reads= candidates= candidates_after_clear=`. `attachment_reads` are boundaries where the title moves an attachment of the previous pass to pixel-shader-resource.
- `gpuprof passsplit_excluded:` why the other attachment reads cannot merge.
- `gpuprof passsplit_candidates: barrier_ms= passes=[..]`. `passes` match the report's `gpuprof pass <n>` lines. `barrier_ms` (`mode=op` only) is the candidates' barrier spans; it is a **lower** bound, because `mode=op` timestamps drain the GPU before each barrier.
- The candidate **count** is an upper bound: it does not see which pixel the shader reads. `reopened_same_targets` is not a local-read case: it counts every pass opened again on unchanged targets, whatever split it.

**Live check** (one run, `mode=op`; read `gpuprof passsplit*` from the run's `vk.log`):
`VKB_GPUPROF_MODE=op ./tools/bench-scenarios.sh --stage1 --gpuprof --out-dir /tmp/boxon-265-census`

**Decision (Rule 17), with `C = candidates + candidates_after_clear`:**
- `C < 20` and `barrier_ms < 1`: close `#265` as `shelved-masked` and add a queue row below. The `20` assumes at most `~50 us` per split (an estimate, not measured), so `C` splits cannot reach the `1 ms` kill switch.
- Otherwise: read the candidate passes' pixel shaders (shader DB) and keep only those that load the attachment at `SV_Position`. Re-apply the rule to that smaller count before writing any backend code.

**Live census (T2; RX 6800, `outside`, series-x, 2026-12-12; one `mode=pass` and one `mode=op` frame, `0` faults, `0` dropped lists):**

| | `mode=pass` | `mode=op` |
| :--- | ---: | ---: |
| `passes` / `reopened_same_targets` / `attachment_reads` | `175 / 67 / 51` | `177 / 68 / 51` |
| `candidates` / `candidates_after_clear` (`C`) | `5 / 0` | `5 / 0` |
| `passsplit_excluded` (list / dispatch / copy / cmdbuf / extent / samples / layers / attachments) | `23 / 9 / 0 / 1 / 11 / 0 / 0 / 2` | `22 / 10 / 0 / 1 / 11 / 0 / 0 / 2` |
| `barrier_ms` of the candidates | n/a (`mode=op` only) | `0.011 ms` (lower bound) |
| whole-frame `sync: barriers + descriptor copies` | n/a | `3.29 ms` over `18952` spans |

**Verdict:** `C = 5 < 20` and `barrier_ms = 0.011 < 1`: the decision rule says shelve (`shelved-masked`). Of `51` attachment reads only `5` are even candidates (the rest cross a list end, a dispatch or an extent change), and even the whole frame's barrier/descriptor-copy class is `3.29 ms`, so the `1 ms` kill switch cannot be reached by merging `5` passes. **The issue is left open for the coordinator**; no queue row is written yet. Reopen only if a scene shows `C >= 20`.

**Design if it survives (not started).** The cost is mostly outside the pass logic:
1. Translator: rewrite a proven own-pixel texture load into an `InputAttachment` read (`spirv-val` gated).
2. Binding: the title picks the texture through the bindless heap, so *which* attachment a load means is only known per draw, from the descriptor slot at record time. This needs pipeline variants keyed on that mapping.
3. Backend: look ahead to declare the union of attachments at `vkCmdBeginRendering`, `vkCmdSetRenderingAttachmentLocations` / `InputAttachmentIndices`, an in-pass by-region barrier, on both recorders with no serial fallback (Rule 7), gated on the extension and `dynamicRenderingLocalRead` with the current path as fallback.

**Open (T0):** the supported desktop GPUs are immediate-mode, so a pass restart with `LOAD` / `STORE` should cost little beyond its barrier, and the in-pass barrier local read requires may cost about the same. Only a live A/B settles it.

---

## U12 — A person's seven-minute `series-x` session (`playtest.sh`, run `20261212-013230-series-x`) — T2 census, slow frames are mostly GPU, then DirectStorage I/O

One clean session recorded with `./tools/playtest.sh --preset series-x` (no screenshots, texcheck or `gpuprof`) and read with `greenfield/tools/frec/frames.py`: `10,370` frames, `0 kB` swapped, `0` shaders translated. It answers *where a person's slow frames come from*, which the settled `outside` windows above do not.

| frame time | value |
| :--- | ---: |
| mean | `40.4 ms` (`24.78 FPS`) |
| p50 / p90 / p99 / max | `40.9` / `68.0` / `123.5` / `473.0 ms` |
| frames over `33.3 ms` | `6,455` (`62.2%`), `140.5 s` above the line |

**Slow frames (`> 33.3 ms`) by class** (ms above the line):

| class | frames | ms above line | share |
| :--- | ---: | ---: | ---: |
| `gpu` | `5,322` | `95,740` | `68.1%` |
| `title:io` | `410` | `20,471` | `14.6%` |
| `title:title-blocked` | `428` | `12,422` | `8.8%` |
| `render:slots/descriptors` | `147` | `6,368` | `4.5%` |
| `render:other` | `83` | `3,421` | `2.4%` |
| `title:heap-sync` | `34` | `1,320` | `0.9%` |
| `render:texture/stream` | `11` | `457` | `0.3%` |

**Hitches (`>= 100 ms`, `237` frames):**
- **`title:io` is the largest hitch class: `11,058 ms` above the line.** `7` of the top `9` frames are `300-473 ms` bursts with `dsreq 71-3,494`, `16-169 MB/f`, `dstorage` `822-1,966 ms` of CPU and `umem-binds` `47-80 ms`. These are DirectStorage request bursts, not renderer work.
- `gpu`: `5,800 ms`, led by two `454-472 ms` spikes. `title:title-blocked`: `4,533 ms`.
- `14,724` umem remaps totalled `20.3 s` in `taken->done` (max `154.9 ms`).

**Reading.** Over a whole session the frame-time *shape* is GPU-bound (`68%` of slow-frame time, consistent with the settled `series-x` numbers: `~47 ms` busy), but the *worst* frames, the ones a person notices, are title I/O bursts (the `#236` and `#260` rows below tie `title:io` to sparse-bind page-table updates, which is the `umem-binds` part). Nothing here changes a ranking by itself; it says a settled-window win cannot fix the `>= 100 ms` tail.

---

## U13 — GPU work whose results nothing reads (`#276`) — T2 census built and run once: nothing provably dead on `outside`; the question is open, not answered "no"

**Question:** how much of the `series-x` frame (`~47 ms` busy) produces results that nothing reads, across a frame and the next one? Dead writes, unused fills and uploads, BLAS rebuilds from unchanged geometry, TLAS builds no ray query can trace.

**What the backend can prove (T0 audit of the code, before the census was written).** It sees every draw's and clear's attachments, every copy, resolve and present, every fill and upload, and every BLAS and TLAS build. It does **not** see what a draw or dispatch reads, or what a dispatch writes: the title indexes its descriptor heap from the shader, and the PE side leaves out slot reads it already sent (`DEDUPED`, `live/slots.rs`), so no per-op read set exists at the point where barriers are placed (`cur_reads` holds a slot only on its first read in an epoch, and is off in direct-descriptor mode, which live normally uses). So the census proves *unreadable*, never *unread*: a written attachment is **provably dead** only when no descriptor slot shows its image (`res.shown`), no depth twin exists, and no copy, resolve or present names it in the window. A dispatch's UAV writes are reported as *unattributed*, never as dead.

**Instrument (`gpuprof/unread.rs`, `O40`).** A `<shot>.gpuprof` request opens a three-frame window, all recorded serially: a lead frame (hashes BLAS inputs only), the profiled frame, and an ahead frame; `gpuprof unread *` lines follow one present after the profiled frame's report. BLAS inputs are hashed (vertex, index and transform bytes, build flags) against the previous build of the same guest address; fill, upload and BLAS/TLAS times are the kind's span ms scaled by bytes, triangles or count (`est`). Nothing runs outside a request: each hook tests `Phase::Off` and returns.

**Live census (T2; RX 6800, `outside`, series-x, `mode=op`, 2026-12-12; `0` faults, `0` dropped lists, `0` translated; profiled frame `active` `60.51 ms`, 300-frame window mean `21.07` fps, p95 `52.28 ms`):**

| report | result |
| :--- | :--- |
| `dead_write` provable (no slot, twin, copy, resolve or present) | **`0` resources, `0` writes, `0.00 ms`** |
| `dead_write` unproven (has a view; readers not observable) | `88` resources, `26,190` writes (`42` clears), `21.28 ms` = all draw `20.34 ms` + clear `0.95 ms` |
| dispatch (unattributed: UAV writes and reads not observable) | `25.55 ms` (`24.81` dispatch + `0.74` indirect) |
| `dead_setup` fills / uploads | `2` fills, `0.0 MiB`, `0.07 ms`, none unbound; `0` uploads |
| `rtas_redundant` BLAS | `66` builds/refits, `215,175` tris, `5.31 ms`; input bytes equal to the previous build of the same BLAS: **`9` (`12,175` tris), est `0.30 ms`**; `0` unhashed; `10.9 MiB` hashed |
| `rtas_redundant` TLAS | `5` builds, `3.96 ms`; no structure-view slot names it: **`0`**, est `0.00 ms` |

An earlier run of the same window (before `clear` targets were attributed): BLAS `61` builds, `4` equal (`3,132` tris, est `0.08 ms`), TLAS `0` of `5`, `0` fills. The BLAS figure is `n=2` (`4/61` and `9/66` builds, `1.6-5.7%` of triangles).

Largest written attachments (all have views, so *unproven*): D32S8 `2560x1440` `2.75 ms` (`3,826` writes, `281` slots, also copied), D16 shadow `1024x4096` `1.71 ms` (`46` slots), two `R8G8B8A8` `2560x1440` targets `1.70 ms` each (`39`/`42` slots), `R16G16_SFLOAT` `2560x1440` `1.69 ms` (`99` slots).

**Verdict (Rule 14, partial).**
- **Skipping is not licensed anywhere on `outside`:** the census proves no reader-less write, and the redundant BLAS input is `~0.3 ms` of `5.3 ms` (`~6%` of one `~10%` bucket). The TLAS and fill/upload items found nothing in a steady frame (fills happen while streaming, not here).
- **The big question is untouched, not answered:** `98%` of non-RT GPU time (`46.8` of `47.8 ms`) is draws and dispatches whose consumers the backend cannot see. Settling it needs an instrument that records reads on the GPU side or from the PE side without the dedup (the `pixprobe.rs` per-pixel history is the nearest existing one), then a differential visual check per candidate. That is a larger change than this census and is **not started**.
- **Not done:** the cutscene and `driving` validation the issue asks for before any BLAS-skip or dead-pass decision, and a fill-heavy window (stream-in) for `dead_setup`. `#276` stays open.

---

## U14 — `bare` (RT off) `--gpuprof`: what the `28.06 ms` of GPU busy is made of, and whether `sclk` boosts (`2026-12-12`) — T2

`bare` is the `series-s` console profile with RT off, `1920x1080` output at `0.50` scale; the title's G-buffer targets are `1280x720`. One `mode=op` frame, `outside`, `600`-frame window (`mean 31.4 fps`, p95 `37.92 ms`, `1%` low `17.3 fps`), `0` faults, `0` dropped lists, `0` translated. The profiled frame's `active` is `35.75 ms` against `28.06 ms` busy in a steady frame (`+27%`: `mode=op` timestamps drain the queue around every op; `series-x` is `+28%`), so read the table as shares.

| class | `bare` | spans | `series-x` (same day, `outside`) |
| :--- | ---: | ---: | ---: |
| draws (`op: draw`) | `19.41 ms` (`54%`) | `7,233` | `20.34 ms` (`8,252`) |
| dispatches (`op: dispatch`) | `11.01 ms` (`31%`) | `2,841` | `24.81 ms` (`3,714`) |
| barriers + descriptor copies (`sync`) | `3.50 ms` | `16,721` | `3.33 ms` |
| indirect clamp + draw/dispatch | `0.97 ms` | `6,493` | `0.74 ms` |
| clamp prologues / clears / copies / list starts | `0.38 / 0.32 / 0.09 / 0.07 ms` | | `0.38 / 0.95 / 0.25 / 0.07 ms` |
| ray-tracing builds (`setup`) | none | | `9.27 ms` |

**Reading (T2).**
1. **The draw bucket does not scale with resolution.** `4x` fewer pixels (`1280x720` vs `2560x1440` targets) give `19.41` vs `20.34 ms` for `~12%` fewer draws. The draws are limited by per-draw work (geometry, mesh and state), not by fill. `7,233` draws: `6,508` are under `5 us` (`2.76 ms` together, close to the timestamp floor), `146` are `20-50 us` (`4.20 ms`) and `15` are `>= 100 us` (`4.92 ms`).
2. **Dispatches are `2.2x` lower with RT off** (`11.01` vs `24.81 ms`): the series-x extra `~13.8 ms` is ray-query and acceleration-structure work plus its resolution-scaled passes. Without RT, `16` dispatches `>= 100 us` hold `3.12 ms` and `109` at `20-100 us` hold `4.34 ms`.
3. **Top 10 GPU pipelines on `bare`** (`op` ms in the profiled frame; shader hashes are the first 8 digits):

   | # | pipeline | kind | ms | spans | shaders |
   | ---: | :--- | :--- | ---: | ---: | :--- |
   | 1 | `0x79a0a470` | draw | `1.55` | `345` | mesh `f0c7efd2` + pixel `7d85c9ca` (also #1 on `series-x`: `3.08 ms`, `589` spans) |
   | 2 | `0x76ca06a0` | draw | `1.16` | `1` | vertex `66bf7e36` + pixel `c599b17a` |
   | 3 | `0x7a78b1e0` | draw | `0.86` | `3` | vertex `a2f64824` + pixel `9c4c292a` |
   | 4 | `0x77054990` | draw | `0.74` | `1` | vertex `81d37a4f` + pixel `cb8af919` |
   | 5 | `0x93aecb90` | draw | `0.74` | `3` | mesh `51ff151f` + pixel `7fe75645` |
   | 6 | `0x9440d680` | draw | `0.66` | `323` | mesh `b7a81f5b` + pixel `43e24028` |
   | 7 | `0x94ee2950` | draw | `0.65` | `57` | mesh `0a2ea81c` + pixel `19acd330` |
   | 8 | `0x911ca420` | dispatch | `0.57` | `1` | compute `fdce2a0a` |
   | 9 | `0x93db2b30` | draw | `0.46` | `76` | mesh `cf43bdbf` + pixel `573d1857` |
   | 10 | `0x6cfeba80` | dispatch | `0.41` | `1` | compute `8bbcbda6` |

   The ten are `7.80 ms` (`22%` of `active`): there is no dominant pipeline, the rest is a long tail. The largest written targets are a D32S8 `1280x720` (`4.41 ms` over `3,724` writes) and two `R8G8B8A8` `1280x720` targets (`1.83 ms` each).
4. **`sclk` boosts properly.** Sampled every `0.5 s` through the run (`hwmon` `freq1_input`, `power1_average`, `gpu_busy_percent`; `power_dpm_force_performance_level=auto`): in samples with the GPU `>= 80%` busy (`n=153`) `bare` ran `2168 MHz` mean (`87%` of samples `>= 2000 MHz`, max `2331`, `4%` under `1500`) at `110.7 W`; `series-x` (`n=173`) `2273 MHz` mean (`97%` `>= 2000`, max `2344`) at `130.2 W`. The `bare` clock is `~5%` lower and the power `~15%` lower than `series-x` because the GPU waits more (`~91%` busy), not because it is held back. **The `28 ms` is not a clock problem.**

**Verdict:** `bare` is a draw-count and per-draw-cost frame (`~7.2k` draws, `~3k` dispatches, `~16.7k` barrier spans), which is why it barely improves with a lower render scale. Resolution scaling, `#228`'s shader work and RT cuts do not touch it. Candidates (T0, none started): fewer or merged draws only where the title allows it, and the barrier/descriptor-copy class (`3.5 ms`, `16.7k` spans), which `#265`'s census already showed is not a render-pass-merging case.

---

## U15 — Default `BOXON_HW_RT=0` for `v0.9.0`: hardware RTAS vs software BVH traversal (`2026-12-12`) — T3 (A/B + live frames)

**Question:** should hardware ray query / RTAS (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`) stay the default? `BOXON_HW_RT=0` keeps the title's ray tracing on (`BOXON_RT`, `rt_enabled`) and runs it through the software BVH traversal path (no RTAS builds, no lifted `OpRayQueryKHR` shaders).

**A/B (T3; `n=4` runs per arm, `BOXON_HW_RT=1` vs `0`, same binaries and cache otherwise; preset and scenario as run by the release-candidate sweep, not restated here; the `600f` row is the 600-frame window):**

| metric | `BOXON_HW_RT=1` | `BOXON_HW_RT=0` | delta |
| :--- | ---: | ---: | ---: |
| mean frame time | `46.65 ms` | `44.01 ms` | `-5.7%` |
| p95 | `53.0 ms` | `49.1 ms` | `-7.4%` |
| 600f FPS | `21.5` | `23.4` | `+8.8%` |
| GPU busy | `45.7 ms` | `42.5 ms` | `-3.2 ms` |
| faults | `1` `gfxhub` fault | `0` | |

Software traversal is faster, steadier at p95, and does not take the `gfxhub` fault, so `0` is the default and `1` stays an opt-in.

**Why the `9.3 ms` RTAS build cost cannot be bought back (so the answer is not "make `=1` cheaper").** `U14`'s `series-x` `setup` bucket is `9.27 ms` of ray-tracing builds per frame. `#276`'s census showed why it is irreducible here: `94%` of the BLAS triangles are dynamic (`66` builds/refits and `215,175` triangles per frame; only `9` builds, `12,175` triangles, had bytes equal to the previous build, est. `0.30 ms`), and `0` of `5` TLAS builds are untraced. `rtas/live_build.rs` already builds with `PREFER_FAST_BUILD | ALLOW_UPDATE` and refits in place. Skipping builds is not licensed (`U13`); fewer or cheaper builds would be a change to what the title asks for, not a runtime inefficiency (`AGENTS.md` Rule 8).

**Cache parity (Rule 10), live:** `vk-store warm` on the new default keys `tr-d2bb79c2213c22fa` (`25779` shaders, `120.5 s` cold, `0 s` warm after); `BOXON_HW_RT=1` keys `tr-19fff33165df0498` (`112.8 s` cold). Different fingerprints, so the two modes never share translations. Both modes then ran with `0` translated shaders at run time, driven by `tools/bench-scenarios.sh` (warm, bake and run all took the same `boxon_hw_rt_value`).

**Visual parity gate (T3 for "no regression from the flip"; default `BOXON_HW_RT=0`, `0` faults, `0` dropped lists, `0` translated in both):**
- **`series-s` `outside`** (`1920x1080` at `0.67`, `shot-1.png`): **PASS.** Shop-window reflections (the street and trees reflected in the glass), awning and under-eave shadows, sunlit and bounced lighting on the facade and pavement, and the character all render correctly. The speckled skin on the forearms is also in the `BOXON_HW_RT=1` reference frame of the same scene (`series-s`, `outside`, same save), so it is not caused by this change. That window was an early-world `40 s` capture: `241` frames, `13.8` FPS mean (`p95 104 ms`), which overlaps stream-in and is not a steady-state number.
- **`series-x` `driving`** (`3840x2160` at `0.67`, `shot-1.png`): **PASS.** Sky and cloud, the tree and rooftop shadows on the pavement, the car's body reflections and highlights, contact shadows under the vehicle and the character, HUD and fine geometry (wires, railings, signs) are all clean. `300`-frame window `24.1` FPS mean, p95 `51.5 ms`.

**Not done:** a `BOXON_HW_RT=1` frame of `driving` (only `outside` has a reference) and a steady-state `80 s` A/B of `series-s`. Nothing here depends on them; a future change that touches RTAS or the lifted shaders must run both.

---

## U16 — `#277` BVH node offset 16-byte alignment (`buffer_load_dwordx4`) — shelved (`t3/shelved-277-bvh-x4`, not merged; `2026-12-12`)

- **Setup:** `bvh_node_words` emitted `((lo >> 6) & 0x1FFFFFF) << 6` with alignment 16 so `dxil-spirv` kept `v4uint` loads instead of splitting to four scalar loads (`TRANSLATOR_VERSION=18` on the branch; **`main` stays at `TRANSLATOR_VERSION=17`**).
- **Offline `vk-xlcost` (same containers, v17 vs v18):**
  - `f22a76fc`: buffer loads `401 → 251`, `buffer_load_dwordx4` `6 → 56`, instructions `9016 → 8879`, VGPRs `96 → 96`, **waterfalls `101 → 121`**, RADV latency estimate `+4–5%`.
  - `6d7fe774`: `863 → 653` loads (`16 → 86` x4), `3592426e`: `696 → 456` (`9 → 89` x4), `36f04a4e`: `354 → 234` (`1 → 41` x4).
- **Live `series-x` `outside` (`n=2` interleaved per arm, same `libvkback_unix.so` with `VKB_BATCH_CLAMP=1`, `0` faults, `0` dropped lists, `0` translated):**
  - Frame mean (excluding the single serialized `gpuprof` frame): base v17 `43.42 / 44.01 ms` vs v18 `44.32 / 44.29 ms`; p95 `49.11 / 49.09` vs `50.11 / 51.32 ms`.
  - `op: dispatch`: `24.28 / 24.42` vs `24.10 / 24.39 ms`; four BVH walkers summed: `4.71 / 4.45` vs `4.49 / 4.47 ms`.
  - GPU busy (`VKB_LAT`): `42.52 / 42.72` vs `43.07 / 42.89 ms`.
- **Verdict (Rule 11 / Rule 17):** Kill switch not met — BVH walkers are waterfall- and latency-bound, not load-count-bound, and the shift/and/shift address form increased waterfall count (`101 → 121`). Left out of `v0.9.0` to avoid a `TRANSLATOR_VERSION` cache bust for zero live gain; preserved on `origin/t3/shelved-277-bvh-x4` (`231ad65`).

---

## U17 — ExecuteIndirect clamp windows recorded in the body CB (`O42`) — T3 live (`bare` `outside`, `VKB_BATCH_CLAMP=0` vs `1`, `2026-12-12`)

- **Setup:** `bare` (`series-s`, RT off, `1920x1080` at `0.50`) `outside`, `--stage1 --no-early-exit --no-shot`, `VKB_LAT`, `n=1` per arm, last 300 presents; `0` faults, `0` dropped lists, `0` translated.

  | metric | `VKB_BATCH_CLAMP=0` | `=1` (default) |
  | :--- | ---: | ---: |
  | `VkCommandBuffer`s / frame | `506.8` | `263.3` (`-48%`) |
  | submissions / frame (`submit` events) | `13.60` | `13.68` |
  | indirect clamps / frame | `6408` | `6405` |
  | `prologues` / clamp dispatches / frame | `139.0 / 139.0` | `139.4 / 139.4` |
  | frame mean / p50 / p95 / p99 | `31.45 / 31.29 / 38.16 / 47.07 ms` | `30.74 / 30.37 / 38.49 / 45.59 ms` |
  | 1% low | `20.8` fps | `19.8` fps |
  | GPU busy / idle (`VKB_LAT`) | `28.19 / 3.11 ms` | `27.55 / 3.19 ms` |

  `series-x` `outside` (`=1`): `279.7–281.5` `VkCommandBuffer`s/frame, `160.5` clamp dispatches for `7330` clamps/frame.
- **Visual gate:** `series-x` `outside`, 600-frame window `23.8` fps mean, `0` faults, `0` dropped, `0` unresolved, `0` translated; `shot-1.png` vs cached `main-40c6289`: **PASS**.
- **Verdict (Rule 17):** Banked clean win — `-48%` `VkCommandBuffer`s/frame (`506.8 → 263.3`) with unchanged clamp work, clean visual parity, and neutral-or-better frame time (`31.45 → 30.74 ms`, within `~1 ms` noise). Merged to `main` for `v0.9.0`.

---

## U18 — Cross-CCD placement of Boxon's worker threads (`#268`) — T3 live (RX 6800 + Ryzen 9 5900X, `2026-12-12`): target counters move `-19..-34%`, headline frame time does not (GPU-bound); `BOXON_CCD` stays opt-in

- **Hypothesis (T0 → tested):** on a 2-CCD host (L3 domains `0-5,12-17` and `6-11,18-23`) unplaced worker and title threads migrate across the CCD boundary and evict each other's L3.
- **Setup:** build `libvkback_unix.so` + `boxon-release.exe` from this branch; `--stage1 --no-early-exit --no-shot`, `VKB_LAT`, last `300` presents (`vk.log` figures over the last five 60-frame telemetry windows), RX 6800, `outside`, interleaved arms, `0` faults, `0` dropped lists, `0` unresolved, `0` translated in all `18` runs. `bare` = `series-s`, RT off, `1920x1080` at `0.50`. The `1% low` is the driver's mean of the worst 1% of frames.
- **Defect found by the first A/B (T2, fixed here, `ccd::process_allowed_cpus`):** the plan's baseline came from whichever thread built it first. On the unix side that is a `title-main` thread carrying the title's own `Cpus_allowed_list` `0-13`, so `BOXON_CCD=auto` logged `placing ... on cpus 6-11 (... allowed 0-13)` and every `vkback-*` thread (about `42`) sat on six logical CPUs with the SMT siblings `18-23` idle, while the PE side placed `dstorage` / XMA on `6-11,18-23`. Per-thread `/proc/<pid>/task/*/status` before the fix: `vkback-*` all `6-11`. After: all `vkback-*`, the `12` `dstorage` workers (was `24`) and the XMA decoder on `6-11,18-23`; the title's threads keep `0-23` / `0-13` / `0-7` / `8-12` (Phase B not built). With `BOXON_CCD=off` the `vkback-*` threads inherit the title thread's `0-13` (both CCDs, no `18-23`), which is the pre-existing placement the A/B compares against.
- **Before the fix (`n=2` bare, `n=1` series-x; one variable: the defective baseline):** `slot_reads` `9.05 → 10.23 ms/f` (`+13%`, worse), `descjob` `6.83 → 9.13`, `Execute` `17.14 → 18.44`; frame mean `31.18 → 31.60 ms`, series-x 1% low `18.4 → 13.3` fps. Placing onto six CPUs is a regression, as the hypothesis of oversubscription predicts.
- **After the fix** (`ms/frame`, `bare` `outside` unless noted):

  | arm | n | mean | p50 | p95 | 1% low fps | GPU busy / idle | slot_reads | recording | liststage | descjob | Execute | renderer CPU |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `BOXON_CCD=off` | 2 | `31.27` | `31.04` | `37.65` | `22.4` | `27.79 / 3.48` | `9.19` | `6.86` | `8.73` | `6.88` | `17.41` | `13.02` |
  | `auto` (`all`) | 2 | `31.29` | `31.14` | `37.22` | `23.2` | `27.36 / 3.93` | `6.06` | `6.17` | `7.27` | `4.58` | `13.43` | `12.77` |
  | `auto` `GROUPS=offload` | 1 | `31.04` | `30.99` | `37.07` | `23.5` | `27.96 / 3.05` | `5.72` | `6.60` | `7.94` | `4.50` | `13.41` | `13.85` |
  | `auto` `GROUPS=renderer` | 1 | `31.60` | `31.37` | `36.47` | `21.2` | `27.74 / 4.05` | `5.93` | `6.22` | `7.37` | `4.49` | `13.46` | `13.24` |
  | `series-x` `off` | 1 | `43.42` | `43.33` | `48.93` | `18.8` | `42.38 / 1.02` | `8.75` | `5.58` | `8.27` | `6.37` | `16.09` | `12.65` |
  | `series-x` `auto` | 1 | `43.66` | `43.53` | `49.25` | `19.4` | `42.90 / 0.76` | `6.40` | `5.34` | `7.71` | `4.69` | `13.07` | `12.47` |

  Individual `bare` runs (`mean ms`, `1% low`): `off` `31.43 / 22.4`, `31.11 / 22.5`; `auto` `31.13 / 23.7`, `31.44 / 22.8`. Run-to-run spread of `off` alone is `0.3 ms` mean and `1.6 ms` p95, as large as any arm difference.
- **Target subsystem moved, consistently, on both presets (kill switch met):** `slot_reads at Execute` `-34%` (`bare`, `9.19 → 6.06`) and `-27%` (`series-x`, `8.75 → 6.40`); `descjob` `-33%` / `-26%`; `Execute` `-23%` / `-19%`; `liststage` `-17%` / `-7%`. Either group alone gives the same `slot_reads` / `descjob` drop (`offload` `5.72 / 4.50`, `renderer` `5.93 / 4.49`, `n=1` each), so the two are not separable from these runs and `all` is the unit.
- **Headline did not move (ceiling `B` = the GPU):** `bare` frame mean `31.27 → 31.29 ms` (`+0.02`), p50 `+0.1`, series-x `+0.24 ms`, all inside the `off` arm's own spread. The GPU is busy `27.4-27.8 ms` of `31.3` on `bare` (`89%`) and `42.4-42.9` of `43.4-43.7` on `series-x` (`97%`), so CPU-side savings of `4-6 ms` of `Execute` hide behind `max(CPU, GPU)`. `bare` idle `3.48 → 3.93 ms/f` and `series-x` `1.02 → 0.76` are noise-sized. `series-x` p99 was `51.4 → 50.7 ms` in the fixed arms (`63.96` in the defective run).
- **Verdict (Rule 17):** clean, zero-regression target-subsystem win (`0` faults, `0` dropped, the fix carries a unit test), masked by the GPU; **banked as opt-in, default stays `off`** (no headline win on either preset, `n=2` / `n=1`). A default-on decision needs a CPU-bound case: `n >= 3` interleaved on a CPU-limited configuration (`bare` at `--render-scale` low enough that `GPU busy < Execute + recording`, or a slower CPU than the 5900X) showing frame mean / p95 / 1% low gain, plus a `series-s` visual sanity run. Not tested: `taskset`, `BOXON_CCD=0` (CCD0) or a single-CCD host. Phase B (confining the title) stays unbuilt: the title's threads still run on both CCDs, and `slot_reads` already improves by a third with the title unplaced.
- **Kill switch:** `BOXON_CCD=off` (default).


---

## U19 — `#231` Step 0: one `BOXON_DSTORAGE_LOG` cutscene capture on `series-x` (`2026-12-12`) — T2: the worst `title:io` frames are the title's own mapping calls and a late request batch, not staging, `GuardWait`, `LiveWait` or file I/O

- **Setup:** `./tools/bench-scenarios.sh --stage1 --no-build --no-early-exit --presets series-x --scenarios outside --world-secs 30` with `BOXON_DSTORAGE_LOG=<file path>` (a path, not `1`: `stream_log.rs` creates that file) and `VKB_LAT=<file>`; the `outside` save opens with its cutscene (an empty data dir never leaves the menu: `831` fps, no cutscene), `n=1`, RX 6800, `0` faults, `0` dropped lists, `0` log lines dropped (`D`). `124,708` requests over `62.2 s`: `8,477 MB` destination from `3,854 MB` source, `0` failed. The log's clock was aligned to `portwatch-frametimes.csv` by maximising the bytes inside the hitch frames (offset `-0.2 s`, good to about `0.1 s`; `frames.py` uses its own world clock, so its frame times are the same frames at different seconds).
- **Hitches (`>= 150 ms`, six, all `title:io` by `frames.py`, `582 ms` above the line):** `403.6`, `260.5`, `256.6`, `214.0`, `180.9`, `166.1 ms`. In each, `title wait` (renderer idle waiting for the title) is `147-378 ms`, `GPU` `0.5-98 ms`, `tframeus` (title thread wall between Presents) `170-382 ms`, `hsyncus` `0.5-4.3 ms`. Not renderer, not GPU, not heap sync.
- **Worker time by stage (all requests, in-request wall time `42.3 s`):** decode (zlib / BCPack) `31.12 s` (`73.6%`), notice `5.06 s` (`12.0%`) of which `GuardWait` `4.26 s` (`10.1%`), `LiveWait` **`0.00 s`**, look `0.12 s`; file read `2.87 s` (`6.8%`); `lock` (scheduler lock to report finish) `0.79 s` (`1.9%`); `map` (a view of the destination) `0.19 s` (`0.5%`); `copy` `0.85 s` (`2.0%`); `list` `0.02 s`; unaccounted `3.2%`. Decode is `4.1 ms/MB` destination (`20.8 s` over `5,016 MB`, `31-38 s`).
- **Staging waits: not a factor.** `REFUSED` (starts refused for the `32 MiB` staging) totals **`29`** in the whole run (one second, at `43 s`); `STAGED` peaks at `3.96 MB`, `12%` of the budget. The `starved` / `work.notify_all` path never mattered.
- **`GuardWait`: secondary, bursty.** `0.8-9.2%` of in-request time in the `404`, `181`, `168` and `217 ms` windows (`23-33%` in the two idle-worker windows, but only `0.04 s` there), `7.1%` over `31-38 s`, **`23.6%`** (`1.71 s`) over `44.8-47.5 s`. Per `100 ms` bin it peaks at `275 ms` of summed wait (`45.5 s`).
- **File I/O: only the cold start of a burst.** `22.4%` (`0.60 s`, `24` reads in flight, `266 MB` source) in the `404 ms` frame's window, `2-4%` in every other hitch window.
- **Workers are saturated only at the peaks, and keep pace.** Per `100 ms` bin the in-request cores are `19.6` (`31.9 s`, `40.9k` req/s, `3.0 GB/s`), `22.9` (`45.2 s`), `17.2` (`35.2 s`) of `24` workers; across the `31-38 s` burst the mean is `3.7` cores. Enqueue to start waits `mean 0.3-25 ms`, `max 110 ms`; a status is written `<= 116 ms` after enqueue and the title sees it `<= 109 ms` later. Every one of those is shorter than the `166-404 ms` hitches, so waiting on DirectStorage completion does not explain them.
- **Two of the six hitch frames show idle workers, then a batch.** The `258 ms` frame (csv `44.80-45.06 s`): `181` requests done, `0.5` in-request cores, then `2,891` requests enqueued in one `50 ms` bin at `45.15 s`, drained by `45.40 s`. The `257 ms` frame (`36.50-36.76 s`): `450` requests, `0.7` cores. The `404 ms` frame (`31.50-31.91 s`): the title enqueues continuously (`650-1,970` per `50 ms`, `5,328` in the bin at `31.85 s`) and the workers keep up (`mean wait 3.9 ms`).
- **Title-side `umem` mapping calls (`M` line, per second, all title threads) are the cost that lines up with the stalls:** the second ending `32.0 s` (holds the `404 ms` frame): `41` calls, `14,773` pages, **`184 ms`**, longest `22 ms`, plus `55` GPU alias copies `67 ms`, `4,174` split system calls `37 ms`; ending `35.0 s`: `74` calls `181 ms` plus alias `110 ms`; ending `45.3 s` (holds the `258 ms` frame): `29` calls, `5,982` pages, **`206 ms`, longest `102 ms`, `60 ms` waiting for the lock**, alias `216 ms`, `2,172` splits `44 ms`. Workers' own `map` stage is `0.5%`, so this time is on the title threads, not the `dstorage` pool. The remapper itself (`frames.py`: `1,049` remaps, `taken -> done` p50 `0.20`, p99 `18.1`, max `75.1 ms`, `1.44 s` total) runs beside the title.
- **What this does and does not show.** T2 for: staging waits, `LiveWait` and (mostly) file I/O are not the cause; `GuardWait` is a `10%` side cost; decode is the pool's work and saturates only at peaks. T1/T0 for the cause: the `M` counters are per second and per all title threads, so "the title thread spent about `184-206 ms` of the stalled frame inside mapping calls" is a strong lead but is **not** attributed per frame. The playtest's "`~88%` of `dstorage` capacity off-CPU" reads, in this capture, as workers idle because the title was not enqueuing, not as workers blocked on a lock or staging (the `R` timers are wall time and cannot separate preemption from running, so on-CPU share still needs `sched.txt`).
- **Next for `#231` (the implementer's first step, one variable):** add per-frame title-thread counters to `frec` (`xmem::map_costs` swapped per Present, plus time inside the DirectStorage submit and `is_complete` entry points, split by call) so a `>= 150 ms` frame names its call; then test the cheapest lever the data points at: the `102 ms` mapping call with `60 ms` of lock wait (`xmem` mapping lock held across the page-table split / commit system calls, `4-9k` splits per burst second) and the `2,891`-request batch enqueued at once (workers start `~1,240` per `50 ms`). Kill switch: `>= 150 ms` frame count and above-the-line time in a cutscene window (`n >= 3`, `frames.py`), with the `M` lock-wait column and `GuardWait` as the subsystem metrics. Do not pursue staging size or `GuardWait` first.
## U20 — `#269` `execpar` Stage 1-3 recording cost (`2026-12-12`) — T2/T3: the per-batch slot-verdict memo is **falsified** (Stage 1 got slower); the stage 2+3 split and `VKB_LIST_THREADS` A/B point at nothing to buy

- **Setup:** `./tools/bench-scenarios.sh --stage1 --no-early-exit --no-build --no-shot --presets <bare|series-x> --scenarios outside` with `VKB_LAT=<file>`, `--world-secs 80`, RX 6800, one binary pair per sweep, every run `0` faults, `0` dropped lists, `0` shaders translated. Figures are ms per presented frame summed over the profile lines of the settled frames (`1,860-1,980` frames; `bare` `outside` is GPU-bound near `32` fps (U18: GPU busy `~89%`), so list recording does not limit the frame). `Stage 1` is `execpar: stage1 prepare`, `precheck` is the new `execpar: stage1 precheck` inside it (`precheck_one_list_slots`), `drain / wait / merge` are the new split of `stage2+3` (`flush_parallel_chunk`: the renderer records lists itself, then blocks for `vkback-list*`, then the ordered merge). `rec` is the `vkback live:` line's `ms/frame recording and submitting lists`.
- **What the per-frame work is (`bare`, `175` lists, `15.5` chunks a frame):** Stage 1 `1.69-1.78` ms (`~10 us` a list), of which the slot precheck is `0.93-1.00` ms (`~55%`) over **`82,000` deduplicated slot reads a frame (`~470` a list)**, `~12 ns` a slot; `46` of them carry a texback twin and `7` an exact home, every other one is a pure cache hit. Stage 2+3 is `3.3-3.5` ms: `caller drain 2.86-3.00`, `helper wait 0.16-0.19`, `stage3 merge 0.27-0.29`. **The renderer thread itself records almost all of it** (`drain` is `85%` of stage 2+3; `helper wait` is `~5%`): there is no stall on the workers to remove, so `Stage 2` is not waiting; it is the caller's own share of the lists (`want_helpers = total_calls / 128`).
- **`VKB_STAGE1_MEMO` (per-batch memo of pure slot-hit verdicts, direct-mapped by slot index, invalidated at every slot writer; unit-tested to give identical verdicts and no new serial fallback), `bare` `outside`, `n=2` interleaved off/on, then replicated, plus `series-x` `n=1`:**

  | arm (`n`) | Stage 1 | precheck | caller drain | helper wait | stage3 merge | stage 2+3 | Stage 1 + 2+3 | `rec` line | mean fps | p95 ms | 1% low fps |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `bare` off (`bp-a/b`) | `1.737 / 1.777` | `0.978 / 0.994` | `2.863 / 2.903` | `0.160 / 0.175` | `0.265 / 0.286` | `3.312 / 3.390` | `5.049 / 5.168` | `6.61 / 6.78` | `31.69 / 32.76` | `38.66 / 35.58` | `21.92 / 24.05` |
  | `bare` **on** (`bp-a/b`) | `1.978 / 2.008` | `1.203 / 1.217` | `2.927 / 2.974` | `0.184 / 0.180` | `0.278 / 0.276` | `3.415 / 3.459` | `5.392 / 5.467` | `7.01 / 7.04` | `32.06 / 32.05` | `36.56 / 36.39` | `23.33 / 23.50` |
  | `bare` off (replicate) | `1.792 / 1.767` | n/a | `3.004 / 2.926` | `0.194 / 0.162` | `0.280 / 0.271` | `3.501 / 3.384` | `5.293 / 5.152` | `6.90 / 6.72` | `31.85 / 32.45` | `36.30 / 36.53` | `22.79 / 23.93` |
  | `bare` **on** (replicate) | `1.962 / 1.998` | n/a | `2.948 / 2.944` | `0.137 / 0.184` | `0.281 / 0.273` | `3.393 / 3.426` | `5.355 / 5.425` | `6.94 / 7.03` | `32.15 / 31.81` | `36.89 / 37.34` | `23.78 / 19.94` |
  | `series-x` off (`n=1`) | `1.446` | n/a | `2.542` | `0.070` | `0.176` | `2.810` | `4.257` | `5.61` | `23.05` | `48.71` | `19.69` |
  | `series-x` **on** (`n=1`) | `1.683` | n/a | `2.540` | `0.053` | `0.170` | `2.783` | `4.466` | `5.80` | `22.80` | `49.51` | `17.78` |

  **Kill switch missed, and moved the wrong way:** Stage 1 `+0.20-0.23` ms/f on `bare` (`+12%`, all four pairs the same sign) and `+0.24` on `series-x`; the precheck itself `+0.22-0.23` ms/f. Memo hits are `1,230-1,410` a frame, `1.7%` of the `82,000` reads, so the lookup (two table reads a slot: the prefetch gate and the check) costs more than the hook-bit test it replaces. Frame time did not move (mean fps/p95/1% low inside the spread of both arms). **Why it cannot work as built:** the work is the per-slot memory read, not a recomputation, and a memo entry (`sidx` + the three words, `16-20 B`) is as large as the cache entry it would skip (`FastSlot`, `16 B`); a per-list working set of `~470` distinct slots, `175` lists, shares little between lists. **Disposition: Falsified / Do Not Repeat for "memoize the per-slot Stage 1 verdict"; reverted (Rule 11 hard revert, not `shelved-masked`: the target counter moved up, not down).** The patch is parked on branch `t3/shelved-269-stage1-memo` (`2067aa7`, with its four unit tests) so nobody re-derives it; `VKB_STAGE1_MEMO` and obligation `O44` do not exist on `main`.
- **`VKB_LIST_THREADS` `4` vs `6` vs `8`** (`bare` `outside`, memo on in all arms, same binary; the `4` row is the memo-on `n=2` pair above, one run per `6` and `8`):

  | threads | Stage 1 | caller drain | helper wait | stage3 merge | stage 2+3 | Stage 1 + 2+3 | mean fps | p95 ms | 1% low fps |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `4` (default, `n=2`) | `1.962 / 1.998` | `2.948 / 2.944` | `0.137 / 0.184` | `0.281 / 0.273` | `3.393 / 3.426` | `5.355 / 5.425` | `32.15 / 31.81` | `36.89 / 37.34` | `23.78 / 19.94` |
  | `6` | `1.977` | `2.832` | `0.317` | `0.280` | `3.459` | `5.435` | `32.15` | `37.87` | `23.13` |
  | `8` | `2.027` | `2.775` | `0.580` | `0.288` | `3.672` | `5.698` | `32.06` | `36.44` | `22.08` |

  More helpers shave `0.12 / 0.17` ms off `caller drain` and add `0.16 / 0.42` ms of `helper wait` (`want_helpers` is bounded by `total_calls / 128`, so the extra workers wake for little and the caller waits for them): stage 2+3 gets **worse** (`+0.05 / +0.26` ms/f), Stage 1 unchanged. `VKB_LIST_THREADS=4` stays. Do Not Repeat: raising the helper count.
- **What is left to buy in this cost (T0 leads, nothing implemented, no production edit):** the precheck's `82,000` reads a frame are the one large term (`0.93 ms`, `~18%` of `5.1 ms`). Fewer reads, not cheaper ones: many lists bind the same root tables, so a per-root-table "verified `<epoch>`" stamp (one check for a `~470`-slot range instead of one per slot) is the shape to test, with the same invalidation points the memo needed (`slot_read_one` misses, serial lists, created objects). Kill switch: `stage1 precheck` ms/f down at `n>=3` with `slots checked` unchanged. The `MiniXS` items on `#269` (per-list `byte_views` cache, `scratch_words`, allocator pool, span merging) are untested.

## U21 — `#279` pair `66bf7e36 + c599b17a` (material-keyed depth-only fullscreen pass): `bare` `0.86 ms` vs `series-x` `0.04 ms` (`2026-12-12`) — T2: draw state is identical, HiZ is not the cause; the cost sits in the pass's own execution, cause still open

- **Setup:** `--stage1 --gpuprof --no-early-exit --no-build --world-secs 84` on `bare` and `series-x` (`outside`, `n=1` each, `0` faults, `0` dropped lists), a `<shot>.trace` frame at `world+72 s` and the `shot.gpuprof` frame at `world+84 s`, **without** `VKB_TRACE=1`. The pair is first drawn at title frame `~20.5k` (`~world+50 s` at normal speed): with `VKB_TRACE=1 VKB_WATCH_SHADER=c599b17a` (the `#279` comment's command) the title runs `~0.5 fps` in the serial-recording trace mode, never reaches that point inside `world+80 s` (present `16,094` at the profiled frame; `0` pair spans in five attempts) and the `[watch]` dump also needs a per-op `<shot>.trace` frame; so the probe was done from `shot.trace.txt`, which carries the pipeline id, viewport, scissor and root constants of every call (the pair's pipeline id comes from the `gpuprof pipeline` line of the same run). Shader hashes are the full source hashes from `source.sqlite` (`vertex 66bf7e360a59f0979408cf862178e237`, `pixel c599b17a8137cf7517c3e01dfb69e8a0`, container `1,064` / `1,324` bytes).
- **Compared:**

  | | `bare` (`0x76aea6c0`) | `series-x` (`0x78db69b0`) |
  | :--- | :--- | :--- |
  | `gpuprof op` (`draw`, `1` span) | **`0.86 ms`** (`855 us` longest); earlier `U14` frame `1.16 ms` | **`0.04 ms`** (`39 us`) |
  | viewport / scissor | `0,0 1280x720` / `0,0 1280x720`, depth `0..1`, no flip | `0,0 2560x1440` / `0,0 2560x1440`, depth `0..1`, no flip |
  | `Targets` | `count 0`, depth only (`204108992`) | `count 0`, depth only (`271022528`) |
  | state | `cull 1 ccw true depth true rt []`, `StencilRef(69)`, `DepthBounds 0..1`, blend factor `1,1,1,1` | identical |
  | root constants (`GraphicsConstants slot 2`) | `[69, 0, 0, 0]` (one word, `69` is the material id of the table lookup) | `[69, 0, 0, 0]` |
  | root table slot 1 (the `OpImageFetch` source of `(r, g)`) | `View(Shader)`, desc format `17` (`R32G32_UINT`), `Texture2D` | identical view kind and format; extent not in the trace (the render-target size by construction) |
  | draw | `Draw { vertex_count 3, instance_count 1 }` | identical |

  The viewport and the scissor are the **whole target** in both, so the premise "a different scissor population" is **ruled out** (T2), as are the push word, the vertex count, the depth/stencil attachment layout and the blend/depth state. What differs is the target size (`0.92` vs `3.69` Mpix) and, on `series-x`, the hardware RT scene; the pass is `22x` slower on the `4x` smaller target.
- **`RADV_DEBUG=nohiz`** on `bare` (`n=1`, same sequence): the pair `0.97 ms` (vs `0.86 ms`; the profiled frame's `active` `37.5` vs `49.7 ms` shows the spread of one frame). **HiZ / HTILE use is not the cause** (T2, with one caveat: that the driver variable took effect was not independently read back). Hot-draw sanity in the same frame: `mesh f0c7efd2` + `pixel 7d85c9ca` `1.61 ms` / `348` spans (`U14` `1.55 ms` / `345`), so the run is comparable.
- **Verdict:** **`#279` is not a state or scissor difference and not HiZ; it is reproduced** (`0.86` / `0.97 ms` on `bare` against `0.04 ms` on `series-x`, plus `1.16 ms` in `U14`). The surviving-pixel population is the one thing the trace cannot show (the `(r, g)` texture's contents decide how many quads the early demote kills). Next discriminating step (one variable): read back the `R32G32_UINT` texture at the draw (`shot.texcheck`-style readback) and count `r == 0 && g == 0` texels on each profile, or time the draw with the demote forced always-on (a debug `VKB_*` switch in the translated shader); if `bare` has `~100%` surviving pixels, the cost is the per-pixel depth export (`DepthReplacing`) at `0.92 Mpix`, not driver state. Do **not** add a `bare`-only workaround from this evidence.
- `#281` (the two pipeline variants `6c7d0673...` / `3eff58cc...` of this pair, differing only in two guest padding bytes) is fixed separately (T1, `put_blend` / `put_depth` zero the padding, unit-tested); it does not change this draw's cost.

---

## Shelved / Revisit Queue (`shelved-masked`)

Experiments or sub-items shelved/closed because headline gains were within noise or masked by a co-dominant ceiling (`AGENTS.md` Rule 17). Re-test only when the stated reopen trigger fires.

| Issue | Optimization / Sub-Item | What Moved vs. Headline | Exposed Ceiling (`B`) & Reopen Trigger | Reproducible Artifact |
| :--- | :--- | :--- | :--- | :--- |
| `#247` (`shelved-masked`) | Guest-thread `MXCSR` FTZ/DAZ denormal flushing (`BOXON_DENORMALS=flush`) | `bare`, uncapped, `--world-secs 30`, **`n=1` per arm** (scoped to guest threads + title main thread): CPU prep `4.5 → 3.9 ms/f` (`-13%`), but p50 `38.0 → 31.5` FPS, mean `33.7 → 24.6`, 1% low `5.3 → 3.0` (flush worse; the swing tracks cutscene timing, not separable at `n=1`). An earlier all-threads pair also flushed Boxon's own renderer threads and is void. | **Not attributed:** `n=1` cannot tell a regression from scene noise. The renderer is GPU-bound on series-x (`#258`: `46.85 ms/f` busy, `~96%`); `bare` is likely CPU-bound but no `VKB_LAT` capture exists. Revisit only on a CPU-bound preset with `n>=3` interleaved per arm. | **None.** The patch was reverted uncommitted, before Rule 17 required one (branch `perf/247-mxcsr-ftz` holds no commit beyond `main`). Re-implement from the `#247` closing comment (`MXCSR \|= 0x8040` in the loader's per-thread TLS callback + title main thread, x86-64 unit test). |
| `#268` (`shelved-masked`, opt-in code banked) | `BOXON_CCD=auto` thread placement (`greenfield/ccd`, U18) | `bare` `outside` `n=2` + `series-x` `n=1`: `slot_reads` `-34% / -27%`, `descjob` `-33% / -26%`, `Execute` `-23% / -19%`; frame mean `31.27 → 31.29 ms` / `43.42 → 43.66 ms`, 1% low within spread | GPU busy `89%` (`bare`) / `97%` (`series-x`) of the frame. Reopen: a CPU-bound configuration (low render scale or a slower CPU) shows a frame-time gain at `n >= 3`; then flip the default to `auto` | this branch `t3/ccd-placement-ab-dstorage-probe` (`ccd` crate, `BOXON_CCD=auto`) |
| `#136` (**duplicate of `#228`**) | Wave-level compute lowering (`ReadFirstLane` / wave-coalesced atomics) | Deferred when Boxon was CPU-bound (`slot_reads` ~2.1 s / 60f). The `ReadFirstLane` part is the same mechanism as `#228`'s `BOXON_HEAP_FIRST_LANE` (row below); wave-coalesced atomics were never prototyped. | Trigger fired: series-x is `~96%` GPU-bound (`#258`: `46.85 ms/f` busy vs `1.27 ms/f` idle). `ReadFirstLane` is tracked in `#228`; reopen the atomics part only if `gpuprof` shows a hot atomic-bound compute pass. | `#136` evaluation notes (no patch) |
| `#228` sub-experiment (issue stays open; deeper work moved to `#259`) | `BOXON_HEAP_FIRST_LANE=1` (scalarize uniform heap indices with `waveReadLaneFirst`) | **Re-tested on top of `#259` (2026-12-12, `0a79530`, `n=2` per arm, `outside`, series-x, one `gpuprof mode=op` frame and a 300-frame window each, own warmed and baked store `tr-99802657b2c9e1ff`, `0` translated, `0` faults, `0` dropped lists):** total dispatch `23.75 / 24.23` (mean `23.99`) vs `25.40 / 24.81` (`25.11` ms): `-1.12 ms` (`-4.5%`), inside the `~2 ms` capture spread. Hot compute shaders did not move: `f22a76fc` `1.69 / 1.83` vs `1.64 / 2.01`, `6d7fe774` `1.39 / 1.67` vs `1.59 / 1.54`, `2dc364df` `1.09 / 1.08` vs `1.09 / 1.10`, `3592426e` `1.12 / 0.89` vs `1.11 / 0.59`, SGPR-spill pair `2bf91065` / `230256e2` `0.10 / 0.08` and `0.03 / 0.12` vs `0.10 / 0.01` and `0.09 / 0.09` ms (all `\|delta\| <= 0.15 ms` on the mean). The `-1.1 ms` is spread over the long tail. Frame: mean `46.7 / 46.9` vs `47.5 / 50.8` ms, p95 `51.00 / 51.42` vs `52.28 / 56.73`, **1% low worse** `8.0 / 9.2` vs `16.8 / 15.9` fps (the 300-frame windows start in the streaming phase, which has `90-300 ms` frames in every arm; not attributable at `n=2`). Earlier, before `#259` (`n=3`): `24.77` vs `24.05` ms. | Capture noise (~8% of dispatch) and the long dispatch tail. **No ceiling exposed, no per-shader gain even after `#259`:** the offline SGPR-spill cut (`-61 / -51`) still does not show live. Stays `shelved-masked`; reopen only if a hot shader's spills or waterfalls grow past `~2x` today's, or a different title scene makes `2bf91065` / `230256e2` `>= 1 ms`. `#228` itself stays open (its `15-20%` dispatch target is unmet). | env switch only (no patch); `BOXON_HEAP_FIRST_LANE=1 ./tools/bench-scenarios.sh --stage1 --no-early-exit --gpuprof --no-shot --bake-pipelines` (the bake also added `1,372` compute and `6,210` graphics pipelines to the shared pipeline cache: it does not change GPU time) |
| `#236` *(fixed by `43556c7`, CPU-only-space views unbound: cutscene −25..−37%; this RADV sub-experiment stays shelved, GPU-visible binds follow up in `#260`)* | Patched RADV sparse binds with `AMDGPU_VM_DELAY_UPDATE` (Mesa 26.3.1, `BOXON_RADV_SPARSE_DELAY`): mode `1` = delay every REPLACE to the next CS; mode `2` = delay within one `vkQueueBindSparse` + one scratch-VA flush per touched BO | Mode 2: SDMA PT jobs `-27×` (`~95k → ~3.5k`), in-world neutral (`21.17` vs `21.07` FPS, 1% low `17.60` vs `17.50`, `n=3` vs `9`); cutscene `sum>80 ms` `-5%` (`6.53 → 6.18 s`). Mode 1: cutscene `-16%` (`5.49 s`, `n=10`) but in-world 1% low `17.50 → 16.35` and p95 `52.8 → 54.1 ms` (median): PT work moved onto the gfx CS. `frames.py` slow-frame split (ms above 80 ms, `n=2`/arm): `title:io` `~2,350` off → `~530` mode 1 / `~1,800` mode 2, i.e. the PT updates are the title:io stall; mode 1 hands it to the renderer (`submit/present` + `texture/stream` + `slots` `~0` → `~1,370`) | **`B` = `gpu`-class frames** (single long Executes, `1.2–1.9 s` above the line in every arm, unchanged), plus, for mode 1, renderer submit. Reopen when `#260` (GPU-visible sparse-bind reduction) cuts umem's cutscene `GEM_VA` op volume ≥50%, or the cutscene `gpu` class is under `~0.3 s` (re-run mode 2, `n≥3`, outside/water/trees). `amdgpu.vm_update_mode=3` is ruled out (see Ruled-Out Performance Experiments). | 163-line Mesa 26.3.1 diff in the 2026-12-11 comment on `#236` (scratch build: `-Dvulkan-drivers=amd -Dllvm=disabled`, `VK_ICD_FILENAMES`); rebase onto the installed Mesa (now 26.3.2) before re-running |
| `#262` (`shelved-masked`) | Optimized (monolithic) graphics pipelines in `bake-pipelines`, with fast-link on miss and a background upgrade (`VKB_GPL_UPGRADE`) | Live (`outside`, series-x, 2026-12-11, one `main` run, two on, one off on the same binary and cache; all `2919` graphics pipelines optimized from cache, `0` fast-linked, `0` faults, `0` dropped lists). **Draw time did not move:** `f0c7efd2`+`7d85c9ca` `3.09` (`main`) / `3.10`, `3.19` (on) / `3.09 ms` (off); the 5 draw pipelines in all four frames `4.93` / `4.99`, `4.70` / `4.98 ms`. 600-frame mean `47.02` / `45.80`, `46.65` / `47.19 ms`: a possible `~1 ms` that is not separable from run-to-run spread (other runs of unchanged draws `46.66`-`47.90`). Bake `8.9 s`, cache `209.6 -> 240.3 MB`. | **No draw-time ceiling was exposed:** linked and monolithic shaders cost the same here. Reopen if a Mesa/RADV change or another scene shows fast-linked shaders costing draw time, or if an interleaved `n>=3` on/off shows a frame-time gain `> 1 ms`. | Branch `t3/shelved-262-on-263` on origin (commit `fb9195b`, conflicts with `#263` resolved; original `f25740e`). **Fix before un-shelving:** `VKB_GPL_UPGRADE=0` is half-wired (Rule 15): the inline paths in `backend_init.rs` (job queue closed / not live) still build monolithic pipelines instead of `make_gpl`. The background upgrade and swap path never ran on a GPU (`0` fast-linked). Details in the `#262` comment. |
| `#261` (`shelved-masked`) | Seven opt-in `BOXON_SHADER_OPT` passes: cheaper normalized/f16/ushort conversions, jump forwarding, loop-tail duplication, LICM, loop-limit exits (all on: `65343`) | Live (`outside`, series-x, RX 6800, 2026-12-11; `n=4` default (the cached baseline and three same-day runs) vs `n=3` all on, one `gpuprof mode=op` frame and a 300-frame window each; `0` faults, `0` dropped lists): five hot compute shaders `6.03 / 6.23 / 5.87 / 5.86 -> 5.67 / 5.83 / 5.88 ms` (mean `-0.21`); `13` matched dispatch pipelines `9.08 / 9.23 / 8.94 / 8.97 -> 8.75 / 8.97 / 8.94 ms`; `2dc364df` `1.08-1.10 -> 1.03` in every run. No headline gain: total dispatch `24.35 / 24.16 / 24.07 / 23.74 -> 24.22 / 24.99 / 24.08 ms`, total draw `18.43 / 19.15 / 18.63 / 17.80 -> 19.52 / 18.80 / 17.85 ms`, frame mean `46.87 / 46.56 / 46.58 / 46.65 -> 47.89 / 48.35 / 46.50 ms` (the two slow runs shared the machine with other jobs). Offline `vk-xlcost`, five hot shaders and `2bf91065`: instructions `-1.7..-5.6%` except `2dc364df` `+2.2%` (VGPRs `96 -> 80`, subgroups/SIMD `10 -> 12`), spills unchanged; RADV's latency estimate rises `1.4-1.9x` on four of them, from the graph passes. No visual check of the all-on arm and no all-compute `vk-xlcost` sweep | Not a masked ceiling so much as a small gain (`~0.2 ms` of dispatch) against about `1200` lines of non-test code, most of it control-flow rewriting, and a change in what a lane does after the loop limit. Revisit if a hot compute shader's cost is tied to loop-invariant arithmetic or VGPR occupancy; start with the graph passes (they alone give `f22a76fc`'s instruction drop and `2dc364df`'s VGPRs; the lowering trio gives `2bf91065`'s `-540` instructions) | Local branch `t3/shelved-261-vkshader-cfg-loop` (`17ec661`); its `O35` row needs a new number on re-apply |
| `#277` sub-experiment (`t3/shelved-277-bvh-x4`) | 16-byte aligned BVH node offsets (`((lo >> 6) & 0x1FFFFFF) << 6`) so `dxil-spirv` emits `buffer_load_dwordx4` (`U16`) | Offline `vk-xlcost`: buffer loads `-24..-37%` (`401→251` on `f22a76fc`, `buffer_load_dwordx4` `6→56`), but waterfalls rose `101→121` and RADV latency rose `+4–5%`. Live `series-x` `outside` (`n=2` interleaved): frame mean `43.42/44.01` vs `44.32/44.29 ms`, four BVH walkers summed `4.71/4.45` vs `4.49/4.47 ms`, `op: dispatch` `24.28/24.42` vs `24.10/24.39 ms`. | **Waterfall/latency ceiling:** BVH walkers are waterfall-bound (2 GiB `memory_flat` views) rather than load-count-bound. Reopen only if flat-memory waterfalling is eliminated (e.g. direct BDA emission without per-access VGPR bloat) so `dwordx4` coalescing can pay off. | Branch `origin/t3/shelved-277-bvh-x4` (`231ad65`) |

Removed from this queue on 2026-12-11: `#234` (steady TLAS readback was deferred, never prototyped; tracked as backlog `#270`) and `#258` (premise falsified, U5; closed).

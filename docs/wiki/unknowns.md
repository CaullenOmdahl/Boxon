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

- **Observed Symptom:** On the `water` scenario, ~2.5/6 boots start with a dry bay / low water level that remains constant over 65s, while ~3.5/6 boots render full turquoise waves.
- **Verified Fixes Already Landed (Keep):**
  - Added 1B & 16B `SW_64KB_R_X` XOR tables (Series X & Series S) and `(256, 256, fmt 2/10)` simulation UAVs in `texback` (`689b76e`), dropping `texback: no 4-byte detile runs` from `293–1,058` to `0`.
- **Ruled-Out Hypotheses (Do Not Repeat):**
  - *Hooking `OMSetRenderTargets` / `CopyTextureRegion` into `texback`:* Corrupts character faces (placed RTVs alias vertex/morph heaps) and drops FPS to ~11.5. Never repeat (see Obligation `O11`).
  - *DirectStorage open variance:* Controlled A/B diff confirmed identical `116` `dstorage:` opens and zero `texback` errors between wet and dry boots; the guest CPU itself skips water-sector draws on dry boots.
- **Active Hypotheses & Discriminating Probes:**

| Hypothesis / Defect | Tier | Cheapest Discriminating Test | Status |
| :--- | :--- | :--- | :--- |
| **Guest-side timing / HLE async race** (`vk_hle/dstorage` `page_list` 1500 ms spin, 50 ms `OP_LIVE_DONE` / `GpuTimestamp` latency, or `XTaskQueue` / 50 ms `OP_LIVE_REMAPS` polling) or weather/tide RNG seed | **T0** | Diff HLE timeline/timestamp/dstorage completion logs between a wet boot and a dry boot on `water` once `#185`–`#190` cleanup stabilizes the replay harness. | Deferred (T0 probe only) |

---

## Ruled-Out Performance Experiments (Do Not Repeat)

- **`SlotPrepPool` Dekker Spin-Then-Park (`Slice 6B`, `#197`):** Busy-spinning worker threads (`8192` loops across `11` workers) before parking regressed `slots: parallel prep` (`253–268 ms -> 255–330 ms`), `fast_parallel` (`95–113 ms -> 112–148 ms`), and `live: slot_reads` (`535–616 ms -> 528–770 ms`) due to CPU/SMT contention. Reverted cleanly.
- **`spv_pass::flatbda` `PhysicalStorageBuffer` Rewrite for `USER_MEMORY_BASE` Flat Views (`Slice 7C`, `#196`):** Replacing `ResourceHeap[USER_MEMORY_BASE + clamp(slice, 64)]` with BDA loads/stores cut offline `vk-xlcost` waterfalls (`114–339 -> 0–87`) and shaved `-1.18 ms/f` across 7 `mem=True` shaders in `gpuprof`, but per-access 64-bit address + OOB-select arithmetic increased VGPRs (`56->64`, `96->112`) and sacrificed read-only SRV cacheability on binding 4. Live 60s verification regressed on both cold (`p50 19.58 fps`, `p99 407.2 ms`) and warm (`p50 19.54 fps`, `p99 429.3 ms`) caches vs `21.05 fps` / `372.9 ms`. Reverted cleanly.
- **`Tape::take` Round-Robin Worker Dispatch & Lazy `WorkerState::retire` (`Slice 8C`, `#199`):** Rotating small/singleton batches round-robin across `vkback-rec0..7` and raising `WorkerState::retire` high-water threshold from `16` to `128` inflight CBs when `free > 0` failed the kill switch in live 60s verification (`/tmp/boxon-slice8c-taperr`): `submit thread: wait for the taped lists' replay` mean rose (`400.1 -> 437.8 ms/window`, steady peak `907 -> 1,018 ms`), `low1_fps` slipped (`1.69 -> 1.57`), and `p99_ms` rose (`413.6 -> 430.1 ms`). `vkback-rec` replay cost is dominated by RADV command-buffer emission, not singleton worker pinning or `vkGetSemaphoreCounterValue` calls. Reverted cleanly.
- **Bounding/Trimming `Tape` Worker Pools at `WORKER_FREE_CAP = 64` (`Slice 8D`, `#194`, `#199`):** Capping `WorkerState::free` at `64` per worker and running `vkFreeCommandBuffers` + `2s` `vkTrimCommandPool` in `WorkerState::retire` lowered peak VRAM (`14,843 -> 14,660 MB`, `-183 MB`) and `p99_ms` (`413.6 -> 340.6 ms`), **but** freed/re-allocated `30,228` CBs over 60s (`1,462–2,554` CBs per 60f window), regressing `submit thread: wait for the taped lists' replay` (`400.1 -> 550.5 ms/window`, peak `907 -> 1,629 ms`) and `low1_fps` (`1.69 -> 1.40`), failing the kill switch. Calling `free`/`trim` on the `vkback-rec` critical path causes RADV CB alloc+VA unmap churn. Reverted cleanly.
- **`FLAT_VIEW_TAIL` Cross-Slice Fixup Elision & Scalar-Uniform `memory_smem` (`Slice 9A`, `#196`):** Anchoring `memory_loads` at `min(off)`, eliding cross-slice fixup lookups when `delta + 4*n <= 65_536` (`FLAT_VIEW_TAIL`), and emitting `non_uniform = false` handles for `memory_smem` passed Stage 1 offline `vk-xlcost` (`f22a76fc` waterfalls `118 -> 87`, `Code_size -31.9%`, `0` spills), **but** failed Stage 2 live `--gpuprof` (`/tmp/boxon-slice9a-memflat`): `gpuprof` regressed `30.37 -> 37.86 ms/f` (`f22a76fc` `2.27 -> 3.18 ms`), `p50_fps` dropped `20.2 -> 13.2`, `p99_ms` rose `383.7 -> 517.5 ms`, `texcheck_dirty` hit `4`, and `shot-1.png` showed missing character torso geometry in the cutscene. Reverted cleanly (and restored `TRANSLATOR_VERSION = 14`).
- **Sub-Chunk Coalesced Mapping Demotion (`Slice 9B`, `#194`):** Scanning non-pool (`!is_pool`) mixed chunks for whole `umem::Mapping` intervals overlapping `clean_tex` that individually pass `mapping_reject_reason` yielded `sub_elig=0 (0 MB) pool_tex=0` in live 60s telemetry (`/tmp/boxon-slice9b-subdemote` `vk.log:687`: `chunks total=47 (3008 MB) tex_overlap=512 MB direct_pin=1590 MB view_addr=256 MB d3d_buf=64 MB target=768 MB untouched_buf=320 MB`). None of the `512 MB` `tex_overlap` chunks are `PoolState`-backed (`pool_tex=0`), yet every `umem::Mapping` touching a clean placed texture is a large coarse mapping that also overlaps pinned/target/view ranges (`sub_elig=0`), so whole-mapping sub-chunk selection cannot demote without 64 KiB page splitting (and at most 512 MB of the 3,008 MB `umem` VRAM overlaps `clean_tex`). Reverted cleanly.

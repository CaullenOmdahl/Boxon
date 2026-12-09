# Active Unknowns Ledger

Tracks unresolved defects with verified observations, ruled-out hypotheses (do not repeat), and next falsifiable experiments. Update this file before and after every diagnostic pass (`AGENTS.md` Rule 11).

---

## U1 — Persistent Character Mouth / Jaw Deformation (`#207`, `#154`)

- **Observed Symptom:** Character mouth/jaw is stuck in a smooth, intact "O"-shaped open pose (no polygon tearing or NaN spikes — clean mesh, wrong facial rig/blendshape/jaw pose) on live `series-x` monitor validation (`eefd629`, `6c81f57`).
- **Verified Fixes Already Landed (Keep):**
  1. `halves::find` now uses `ir::operand_reads`, handles `v_fma_mix*` (`opsel_hi` checked before `ends_with("_f16")`), wave broadcasts/permutes, SDWA `src_sel <= 5`, and float-modifier disqualification (`b78f9a3`, `6c81f57`).
  2. `fmt::raw_u16_twin` excludes `_UNORM`/`_SNORM`; `SLOT_STRIDES` bit 28 (`VIEW_RAW_TWIN`) branches `half_views` loads to `bufferLoad.f32` + `legacyF32ToF16` for normalized formats (`6c81f57`).
  3. Surgical same-entry buffer-UAV coherency across `s_barrier` restored in `lower.rs` (`6c81f57`).
- **Ruled-Out Hypotheses (Do Not Repeat):**
  - *Disabling `BOXON_HALF_VIEWS=0` globally:* Tested (`BOXON_HALF_VIEWS=0 BOXON_GROUP_SYNC=0 BOXON_SHADER_OPT=0 BOXON_COHERENT_VIEWS=all`); blows out HDR exposure/tonemapping to solid white, proving `half_views` is required.
  - *Loop 4 `Wave32` heuristic (`pipejob.rs`):* Audited all 398 CS shaders in DB matching `min == 0 && heuristic_max == 32`; all have `threads <= 32` and zero `SubgroupSize` reads.
  - *Loop 7 `descjob` 48B / `ZeroStride` / `BufJob::kind: u8`:* Verified exact parity on `SLOT_STRIDES`, `VIEW_ADDRESSES`, and `RAW_TWIN`.
  - *Splicing `OpDecorate NonWritable` in `vkback/src/coherent.rs` (`VKB_PCACHE_OFF=1`):* Tested live on monitor 1 (`shot-1.png` front-facing close-up); "O"-mouth pose persisted identically, ruling out `NonWritable` alone as the sole cause.
- **Remaining Top Hypotheses & Next Falsifiable Experiments:**
  1. **Isolate the exact facial-rig / blendshape compute & mesh shader hash:** Capture a 1-frame `vk-replay` / draw list on a front-facing character face and inspect the exact facial blendshape / bone-matrix / morph compute shader (console ISA vs emitted SPIR-V & bound descriptors) instead of running blind full-game sweeps.
  2. **Bindless `ResourceHeap` UAVs in `find_coherent()` (`lower.rs:3692, 13361`):** Verify on the isolated facial compute shader whether it communicates across `s_barrier` through `ResourceHeap`-indexed UAVs (where `self.entry(src)` is `None`).
- **Concrete Lowering Defects Surfaced by Audit (Test Next):**
  - `v_pk_fmac_f16` inline float constant (`lower.rs:11006`): `fmac_half` calls `self.operand()` instead of `self.f16_operand()`, passing 32-bit `f32` bits (e.g. `0x3F80_0000`) instead of `f16` bits (`0x3C00`).
  - `raw_twin_view` / `slot_word` fallthrough (`lower.rs:8779-8805, 13788-13816`): returns `Ok(None)` for `Phi`/`Select`/`Lanes`/`LanePhi`/`Fetched` descriptors and falls through to unconditional `RAW_TWIN` (`R16*_UINT`), returning `0.0` on `_UNORM`/`_SNORM`.
  - Missing `d16` integer-view branching (`lower.rs:12556, 13581-13625, 13788-13887`): `buffer_load_format_d16_*`, `buffer_store_format_d16_*` (`count != 4` also rejected), and `d16` `image_load`/`image_store` emit `.f32` instead of `.i32` on integer views (already fixed in `crates/boxon-shader`).
  - `ResourceHeap` & image UAV `0x4000` coherency (`lower.rs:3568-3718, 12298, 13359-13363`): `entry()`/`used_kind()` return `None` for `ResourceHeap` UAVs (`buffer_load_*` emits `uav = false` and omits `0x4000`), and `image_with_sampler()` never wires `self.coherent` (`0x4000`).
  - `f16_operand` inline-const replication (`lower.rs:4479-4484` low-half-only) and `v_fmac_f16` missing `src2` `abs`/`neg` modifiers (`lower.rs:10734-10750`).

---

## U2 — Intermittent Low-Water / Dry-Bay Session State on `water` (`#201`)

- **Observed Symptom:** On the `water` scenario, ~2.5/6 boots start with a dry bay / low water level that remains constant over 65s, while ~3.5/6 boots render full turquoise waves.
- **Verified Fixes Already Landed (Keep):**
  - Added 1B & 16B `SW_64KB_R_X` XOR tables (Series X & Series S) and `(256, 256, fmt 2/10)` simulation UAVs in `texback` (`689b76e`), dropping `texback: no 4-byte detile runs` from `293–1,058` to `0`.
- **Ruled-Out Hypotheses (Do Not Repeat):**
  - *Hooking `OMSetRenderTargets` / `CopyTextureRegion` into `texback`:* Corrupts character faces (placed RTVs alias vertex/morph heaps) and drops FPS to ~11.5. Never repeat (see Obligation `O11`).
  - *DirectStorage open variance:* Controlled A/B diff confirmed identical `116` `dstorage:` opens and zero `texback` errors between wet and dry boots; the guest CPU itself skips water-sector draws on dry boots.
- **Next Falsifiable Experiment:**
  - Compare guest-side state / HLE timing or random/weather/tide seed between wet and dry `water` boots once `#185`–`#190` cleanup stabilizes the replay harness.

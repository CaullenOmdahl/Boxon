# Active Unknowns Ledger

Tracks unresolved defects with verified observations, ruled-out hypotheses (do not repeat), and falsifiable experiments gated by evidence tier (`AGENTS.md` Rule 11). Update this file before and after every diagnostic pass.

### Evidence Tiers (T0–T3)
- **T0 (Hypothesis):** Plausible from code reading, no runtime proof. **Read-only probes only — no production edits.**
- **T1 (Static-Proven Bug):** Real defect proven by code + failing unit test / `spirv-val`. May fix as a standalone correctness bug with a regression test; **cannot claim to fix a live symptom** until runtime-attributed.
- **T2 (Runtime-Attributed):** Direct runtime link proving this exact path/shader executes on the broken draw call or active bottleneck. Allowed to land a single-variable symptom fix + live verify.
- **T3 (Verified):** Confirmed via before/after A/B metric or live frame of the exact affected region + unit/policy/`spirv-val` green. Allowed to close.

---

## U1 — Persistent Character Mouth / Jaw Deformation (`#207`, `#154`)

- **Observed Symptom:** Character mouth/jaw is stuck in a smooth, intact "O"-shaped open pose (no polygon tearing or NaN spikes — clean mesh, wrong facial rig/blendshape/jaw pose) on live `series-x` monitor validation (`eefd629`, `6c81f57`).
- **Verified Fixes Already Landed (Keep):**
  1. `halves::find` now uses `ir::operand_reads`, handles `v_fma_mix*` (`opsel_hi` checked before `ends_with("_f16")`), wave broadcasts/permutes, SDWA `src_sel <= 5`, and float-modifier disqualification (`b78f9a3`, `6c81f57`).
  2. `fmt::raw_u16_twin` excludes `_UNORM`/`_SNORM`; `SLOT_STRIDES` bit 28 (`VIEW_RAW_TWIN`) branches `half_views` loads to `bufferLoad.f32` + `legacyF32ToF16` for normalized formats (`6c81f57`).
  3. Surgical same-entry buffer-UAV coherency across `s_barrier` restored in `lower.rs` (`6c81f57`).
  4. **Pre-Slice T1 Lowering & Bridge Correctness Fixes:** `v_pk_fmac_f16` inline/literal constants (`fmac_half`), `v_fmac_f16`/`v_mac_f16` `src2` `abs`/`neg` modifiers, `slot_word`/`heap_slot` resolution for `Phi`/`Select`/`Fetched`/`Lanes`/`LanePhi`, `d16` typed buffer/image `.i32` branching (`count == 1..=4`), `ResourceHeap` + `image_with_sampler` `0x4000` coherency, `vkback-bridge` `OP_UNVIEW` `c.a[2] & 1` parity, and `slots.rs` `MissAct::Stale` guard (`boxon-vkshader` `282/282`, `vk-store warm` `0` failed, `0` live errors). Keep `f16_operand` low-half-only per upstream PR #637.
- **Ruled-Out Hypotheses (Do Not Repeat):**
  - *Disabling `BOXON_HALF_VIEWS=0` globally:* Tested (`BOXON_HALF_VIEWS=0 BOXON_GROUP_SYNC=0 BOXON_SHADER_OPT=0 BOXON_COHERENT_VIEWS=all`); blows out HDR exposure/tonemapping to solid white, proving `half_views` is required.
  - *Loop 4 `Wave32` heuristic (`pipejob.rs`):* Audited all 398 CS shaders in DB matching `min == 0 && heuristic_max == 32`; all have `threads <= 32` and zero `SubgroupSize` reads.
  - *Loop 7 `descjob` 48B / `ZeroStride` / `BufJob::kind: u8`:* Verified exact parity on `SLOT_STRIDES`, `VIEW_ADDRESSES`, and `RAW_TWIN`.
  - *Splicing `OpDecorate NonWritable` in `vkback/src/coherent.rs` (`VKB_PCACHE_OFF=1`):* Tested live on monitor 1 (`shot-1.png` front-facing close-up); "O"-mouth pose persisted identically, ruling out `NonWritable` alone as the sole cause.
  - *Pre-Slice T1 lowering batch (`v_pk_fmac_f16`, `v_fmac_f16` `src2`, `slot_word` `Phi`, `d16` `.i32`, `ResourceHeap`+image `0x4000`):* Rebuilt + re-warmed (`tr-fc2b8ef47490a8f1.sqlite`, `0` failed) and tested live on monitor 1 (`series-x`, `--rt-off`); mouth issue still persisted live. Do not re-suspect these lowered paths; focus `#207` diagnosis on end-to-end pipeline comparison once `#185`–`#190` shortens the pipeline.
- **Active Hypotheses & Discriminating Probes:**

| Hypothesis / Defect | Tier | Cheapest Discriminating Test | Status |
| :--- | :--- | :--- | :--- |
| **Isolate facial-rig / blendshape CS & MS hash** | **T0** | After `#185`–`#190` shortens the pipeline, compare desired vs current output end-to-end on the exact facial morph/skinning dispatch & bound descriptors. | **Next probe after refactor (upgrades T0 → T2)** |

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

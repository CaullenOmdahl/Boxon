# Active Unknowns Ledger

Tracks unresolved defects with verified observations, ruled-out hypotheses (do not repeat), and next falsifiable experiments. Update this file before and after every diagnostic pass (`AGENTS.md` Rule 11).

---

## U1 — Persistent Character Mouth / Jaw Deformation (`#207`, `#154`)

- **Observed Symptom:** Character mouth/jaw remains visibly deformed/stuck open on live `series-x` monitor validation (`eefd629` and `6c81f57`).
- **Verified Fixes Already Landed (Keep):**
  1. `halves::find` now uses `ir::operand_reads`, handles `v_fma_mix*` (`opsel_hi` checked before `ends_with("_f16")`), wave broadcasts/permutes, SDWA `src_sel <= 5`, and float-modifier disqualification (`b78f9a3`, `6c81f57`).
  2. `fmt::raw_u16_twin` excludes `_UNORM`/`_SNORM`; `SLOT_STRIDES` bit 28 (`VIEW_RAW_TWIN`) branches `half_views` loads to `bufferLoad.f32` + `legacyF32ToF16` for normalized formats (`6c81f57`).
  3. Surgical same-entry buffer-UAV coherency across `s_barrier` restored in `lower.rs` (`6c81f57`).
- **Ruled-Out Hypotheses (Do Not Repeat):**
  - *Disabling `BOXON_HALF_VIEWS=0` globally:* Tested (`BOXON_HALF_VIEWS=0 BOXON_GROUP_SYNC=0 BOXON_SHADER_OPT=0 BOXON_COHERENT_VIEWS=all`); blows out HDR exposure/tonemapping to solid white, proving `half_views` is required.
  - *Loop 4 `Wave32` heuristic (`pipejob.rs`):* Audited all 398 CS shaders in DB matching `min == 0 && heuristic_max == 32`; all have `threads <= 32` and zero `SubgroupSize` reads.
  - *Loop 7 `descjob` 48B / `ZeroStride` / `BufJob::kind: u8`:* Verified exact parity on `SLOT_STRIDES`, `VIEW_ADDRESSES`, and `RAW_TWIN`.
- **Remaining Top Hypotheses & Next Falsifiable Experiments:**
  1. **Bindless `ResourceHeap` UAVs missed by `find_coherent()` + `OpDecorate NonWritable` in `coherent.rs` (`#154`/`#171`):** `self.entry(src)` returns `None` for `ResourceHeap`-indexed UAVs in `lower.rs:3692, 13361`, and `coherent.rs` no longer removes `OpDecorate NonWritable` on cross-barrier compute shaders (`#171` reverted `OpNop` overwrites).
     - *Test:* Splice out (delete, never `OpNop`) `OpDecorate NonWritable` in `coherent.rs` for cross-`OpControlBarrier` `GLCompute` shaders with writes, validate with `spirv-val`, and test on monitor 1 (12s `libvkback_unix.so` rebuild, `VKB_PCACHE_OFF=1`).
  2. **Isolate the exact facial/morph shader hash:** Capture a 1-frame `vk-replay` / draw list on a close-up character face and inspect the exact skinning/morph compute & mesh shaders instead of running blind full-game sweeps.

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

# Target Abstractions & Refactor Blueprint (`#185`–`#190`, `#194`–`#207`)

Blueprint synthesized from the 8-domain codebase audit covering `greenfield/` and `crates/`. Every refactor below preserves the numbered invariants in [obligations.md](obligations.md) and follows `AGENTS.md` Rules 11–13 (obligation ledger, differential/unit parity + `spirv-val` *before* deleting legacy paths, and inline `//!` / `///` / `// INVARIANT (<issue>):` docs).

---

## 1. Executive Summary & Combined Execution Order

Overlapping structural refactors (`#185`–`#190`) and performance/correctness items (`#194`–`#207`, `#70`, `#71`) share single architectural boundaries and should land together in ordered slices rather than via piecemeal patches:

1. **Pre-Slice — Attribution Probes & Immediate Bug Fixes (`#207`, IPC drift, Path 2 cache):** Run read-only T0→T2 attribution probes for `#207`, then fix the concrete lowering (`T1`/`T2`), `vkback-bridge` `OP_UNVIEW`, and Path 2 `MissAct::Stale` bugs before structural code moves.
2. **Slice 1 — Vulkan-Only Cut, Workspace Unification, Hygiene & Policy (`#187`, `#189`, `#190`):**
   - **Vulkan-only architecture (drop legacy D3D12 `#71`):** Port missing `d16`/16-bit fixes from `crates/boxon-shader` into `greenfield/vkshader`, then **delete `crates/boxon-shader`**, **delete `crates/boxon-gpu`**, and **delete legacy D3D12 HLE modules** (`xmem`/`dstorage`/`d3d12x`/dead `video` + `is_vulkan_backend()` branching) in `crates/boxon-hle` — promoting `vk_hle/*` as the sole HLE path while keeping native Windows Vulkan parity (`#70` via `umem::os_win.rs` + `vkback-bridge`).
   - Prune 51 settled/dead toggles (`toggles.txt`), merge the 4 `greenfield` Cargo workspaces into root `Cargo.toml`, eliminate remaining compiler/doc warnings, deduplicate `vkback-bridge`/`umem-unix`, and expand `policy.rs` gates (`vkshader` caps, full wire contracts, `spirv-val`, `//!` headers).
3. **Slice 2 — Consolidated Descriptor & Command Execution (`#185` + `#197`, `#186` + `#199`):**
   - Replace the 4+1 slot resolution paths with a single pure `plan_slot` (`SlotResolvePlan`) + `ViewBlobCache` (`#197`) and thin parallel/serial drivers.
   - Replace the 3 command-list engines (`live`, `fastlist`, `execworker`) + per-op heap `TapeData` with `CmdStream -> ListTranslator<R: RecordEnv> -> flat CmdTape -> eager Replay`, plus sharded fill setup tapes and partial `CachedFillPlan` caching (`#199`).
4. **Slice 3 — Monolith Decomposition & Memory Pooling (`#188`, `#194`, `#195`):**
   - Decompose `VulkanBackend` (`lib.rs`) into 6 cohesive sub-structs, split `greenfield/vkshader/src/emit/lower.rs` (15,699 LOC) into `impl<'a> Lower<'a>` child modules `<= 1,500` non-test LOC each, and split all 8 near-cap (`~1,469–1,499` LOC) files.
   - Add `DirectBufferPins` + `umem::Memory::migrate_range` + `compact_sparse_vram_chunks` (`#194`) and `imgpool.rs` pre-bound `VkImage` pooling (`#195`).
   - Automate `VKB_POST_SPV_HASH` (`spv_pass/`) + move pipeline-independent `coherent::device_scope` into shader translation/probe (`#196`).

### High-Priority Bugs Surfaced During Audit

| Bug / Drift | Exact Location | Observed Defect | Linked Issue(s) |
| :--- | :--- | :--- | :--- |
| **`v_pk_fmac_f16` inline constant** | `greenfield/vkshader/src/emit/lower.rs:11006` | `fmac_half` calls `self.operand()` instead of `self.f16_operand()`, feeding 32-bit `f32` bits (e.g. `0x3F80_0000`) instead of `f16` bits (`0x3C00`) for inline float constants. | `#207` |
| **`raw_twin_view` / `slot_word` fallthrough** | `greenfield/vkshader/src/emit/lower.rs:8779-8805, 13788-13816` | `slot_word` returns `Ok(None)` for `Phi`/`Select`/`Lanes`/`LanePhi`/`Fetched` descriptors; `buffer()` then falls through to unconditional `index + VKBACK_RAW_VIEWS` (`R16*_UINT`), returning `0.0` on `_UNORM`/`_SNORM`. | `#207`, `O2` |
| **Missing `d16` integer-view branching** | `greenfield/vkshader/src/emit/lower.rs:12556, 13581-13625, 13788-13887` | `buffer_load_format_d16_*`, `buffer_store_format_d16_*` (which also rejects `count != 4`), and `d16` `image_load`/`image_store` emit `.f32` instead of `.i32` on integer views (already fixed in `crates/boxon-shader`). | `#207`, `#189` |
| **`ResourceHeap` & image UAV coherency** | `greenfield/vkshader/src/emit/lower.rs:3568-3718, 12298, 13359-13363` | `entry()`/`used_kind()` return `None` for `ResourceHeap` UAVs (so `buffer_load_*` emits `uav = false` and omits `0x4000`), and `image_with_sampler()` never wires `self.coherent` (`0x4000`). | `#207`, `#154` |
| **`f16_operand` & `v_fmac_f16` mods** | `greenfield/vkshader/src/emit/lower.rs:4479-4484, 10734-10750` | `f16_operand` places inline constants in the low half only (vs both halves in `crates/boxon-shader`), and `v_fmac_f16` ignores `src2` `abs`/`neg` modifiers (`mac_acc_bits`). | `#207`, `#189` |
| **`vkback-bridge` `OP_UNVIEW` drift** | `greenfield/wine/vkback-bridge/src/lib.rs:228-230` | Drops `c.a[2] & 1` (`umem::timeline::left_by_failed_remap`) that `vk_hle/umem.rs:361-365` sends and `umem-unix/src/lib.rs:185-188` handles. | `#189` |
| **Path 2 `MissAct::Stale` over-caching** | `greenfield/vkback/src/live/slots.rs:976, 1105` | Caches `BeyondTable`/`BadShape` in `slot_cache`, contradicting `should_cache_resolved` (`live/slots.rs:1313`). | `#185` |
| **Dead `BOXON_AB` & broken lockfile** | `crates/boxon-gpu-vk/src/ab.rs:26,30`; `greenfield/tools/isa-disasm/Cargo.lock` | `ab::BITS` is never mutated (forcing switched paths `false`); `isa-disasm` fails `cargo check --locked`. | `#187`, `#190` |

---

## 2. Domain 1: Shader Fork Unification & Divergences (`#189`, `#207`)

### Dependency Graph
- **Root workspace:** `crates/boxon-shader` is used by `crates/boxon-gpu` and `apps/boxon` (`shader-info`, `translate`), while `crates/boxon-gpu-vk` (active when `BOXON_BACKEND=vulkan`, the GUI default) already depends directly on `boxon-vkshader` (`greenfield/vkshader`) across workspace boundaries (`crates/boxon-gpu-vk/Cargo.toml:17`).
- **Greenfield workspace:** `boxon-vkshader` powers `vkback`, `vk-store`, `translate-dir` (`features = ["diagnostics"]`), and `isa-disasm`.

### Key Divergences (`crates/boxon-shader` vs `greenfield/vkshader`)
- **Missing in `vkshader`:**
  - `d16` integer-view `bufferLoad.i32` / `bufferStore.i32` branching + `count == 1..=4` typed stores (`crates/boxon-shader/src/emit/lower.rs:13476-13591, 13668-13747`), `heap_slot` resolution for `Phi`/`Select`/`Lanes`/`LanePhi` (`8374-8425`), and `d16` `image_load`/`image_store` integer handling.
  - `d16_channels` `f16_toward_zero` / `mode16` tracking (`crates/boxon-shader/src/emit/lower/half.rs:16-223`), `v_fmac_f16` `src2` `abs`/`neg` (`mac_acc_bits`), and `f16_operand` dual-half inline-constant replication (`3867-3874`).
  - Untyped subword `_d16` / `_d16_hi` buffer ops (`13167-13172, 13342-13380`), 16-bit integer/packed VALU (`v_mad_i16`/`u16`, `{min,max,med}3_{i,u}16`, `{add,sub}_nc_i16`, `v_cvt_pk_*`, `v_sat_pk_u8_i16`, `v_mad_{i32_i16,u32_u16}`, `v_dot*`, `v_lerp_u8`), scalar `s_pack_*`/`s_sext_*`/`s_cmov*`, `scratch_load_*`/`scratch_store_*` (`saddr == 0x7F`), `f64.rs`, and `HwStage::As`.
- **Present in `vkshader` only:** `#143`/`#160`/`#207` `halves.rs` (658 lines), full DXR 1.1 `bvh.rs`/`rayquery.rs`/`intersect.rs`, `buffer_atomic_*` & non-`d16` `image_load` integer-view detection (`#146`/`#147`), `ds_swizzle_b32`/`ds_bpermute_b32` wave64-on-32 emulation, `coherent` WGP UAV marking, `spill.rs`, `memory_flat.rs`, and `bitcode/opt.rs` (`EXTRA`/`simplify_cfg`).

### Target Abstraction (Vulkan-Only — Delete Forked D3D12 Crates)
1. Port the missing instruction handlers and `d16`/integer/half fixes from `crates/boxon-shader` into `greenfield/vkshader` first (verified with unit tests + `spirv-val` per Rule 12).
2. **Delete `crates/boxon-shader` and `crates/boxon-gpu`** outright (closing `#71` as superseded by Vulkan-only; no `HostAbi::{Vkback, D3d12}` shim or `boxon-d3d12x` split needed). Rewire `apps/boxon` CLI tools (`shader-info`, `translate`) directly onto `boxon-vkshader`, and delete `crates/boxon-gpu-vk/build.rs`'s redundant source hash walk.

---

## 3. Domain 2: `lower.rs` Decomposition, Cache Keys & SPIR-V Validation (`#188`, `#196`, `#207`)

### `greenfield/vkshader/src/emit/lower.rs` Split Map (15,699 LOC -> `<= 1,500` non-test LOC per file)
Mirror the existing child-module pattern (`intersect.rs`, `dispatch_threads.rs`, `memory_flat.rs` at `lower.rs:25-37`) with `impl<'a> Lower<'a>` and `pub(super)` fields so no borrow-splitter boilerplate is introduced:

| Target Module | Responsibilities | `lower.rs` Line Ranges | Approx LOC |
| :--- | :--- | :--- | :--- |
| `lower.rs` | `Lower<'a>`, `Lowered`/`Parts`, `run`, `lift_bvh_loop`, `inst` dispatch | `1..=171, 304..=480, 1749..=2192, 2796..=3053, 6475..=6588` | ~1,150 |
| `wave_analysis.rs` + `wave_ops.rs` + `ds.rs` | Wave64-on-32 lane/region analysis, mask ops, sections, LDS (`ds_bpermute`/`ds_swizzle`/`lds_float_*`) | `481..=1581, 2362..=2794, 4256..=4444, 4935..=5397, 5558..=5726, 5823..=6473, 6590..=6695` | <=1,500 each |
| `io.rs` | Stage I/O, signatures, `mesh_prologue`, `interp`, `export`, `emit_indices` | `1583..=1747, 3055..=3493, 5728..=5821, 11823..=12150, 13908..=14229, 14619..=14629` | ~1,330 |
| `coherency.rs` | `find_coherent`, `entry`, `ordered_section`, `is_counter`, `image_load_is_integer` | `192..=233, 3495..=3718` | ~265 |
| `handles.rs` (+ `smem.rs`) | Descriptors, samplers, `slot_word`/`slot_stride`/`raw_twin_view`, title-memory views | `3720..=4010, 7279..=7931, 8330..=8981` | <=1,500 each |
| `memory.rs` | Flat, SMEM, code-table, cbuffer loads (complements `memory_flat.rs`) | `2194..=2360, 4012..=4254, 7279..=7532, 7933..=8007` | ~730 |
| `buffer.rs` | Typed/raw/structured/`d16`/`half_view` buffer ops & format helpers | `244..=302, 8009..=8328, 13161..=13906` | ~1,125 |
| `image.rs` | Image sample/load/store/atomic/cube helpers (`image_with_sampler`) | `12152..=13159` | ~1,010 |
| `valu.rs` + `valu_ops.rs` | Operand decode (`f16_operand`), SALU/VALU, `valu16`, `packed16`, `f64`, integer/compare | `237..=241, 4446..=4933, 5399..=5553, 5999..=6019, 6697..=7277, 8983..=11821` | <=1,500 each |
| `control_flow.rs` | Exits, WQM kill branches, loop bounds, critical edges, `fill_phis` | `14231..=14615` | ~385 |

### Cache-Key & SPIR-V Validation Architecture (`#196`, `O4`)
1. **Eliminate pipeline-independent post-pass drift:** Move `coherent::device_scope` out of `vkback/src/pipejob.rs:199` into `shader/tools.rs:probe_one` (right after `dxil-probe` emits `out.spv`, before `shaderdb` commit) and fold its hash into `shader::cache_folder` so `tr-<key>.sqlite` holds the final module.
2. **Automate `VkPipelineCache` invalidation (`VKB_POST_SPV_HASH`):** Group pipeline-dependent SPIR-V passes into `greenfield/vkback/src/spv_pass/` (`dualsrc.rs`, `valdump.rs`, `pipestate.rs`), generate `VKB_POST_SPV_HASH` in `greenfield/vkback/build.rs` (plus `VKB_VALDUMP` active prefix), and replace the manual `include_bytes!` FNV hash in `pipejob.rs:694-706`. Assert in `policy.rs` that `pipejob.rs` only invokes SPIR-V mutators from `spv_pass/`.
3. **Lock `in_process` fingerprint parity:** In `shader/tools.rs:308`, assert `boxon_vkshader::emit::translation_fingerprint() == translate-dir --fingerprint` (or key `cache_folder` on `emit::translation_fingerprint()` directly when `in_process == true`).
4. **Hard `spirv-val` gate:** Add integration/policy tests that run real DXIL-compiled SPIR-V through `coherent::device_scope`, `dualsrc::apply`, and `valdump::maybe_patch` and validate with `spirv-val --target-env vulkan1.3` (failing loudly when missing/invalid under `VKB_STRICT=1` and gate runs, with optional `probe_one` validation in debug/strict mode).

---

## 4. Domain 3: Unified Descriptor `SlotResolvePlan` & View-Identity Blob Cache (`#185`, `#197`)

### Current Duplication Map (4 Paths + Stage-1 Dry Check)
1. **Path 1 (`live/slots.rs:194-311` + `slotprep.rs`):** Parallel prep over immutable `SlotPrepSnap` + `commit_fast_parallel` (`idx >> 15` sharded commit) + `bail_chunk_sharded` (`live/slots.rs:349`).
2. **Path 2 (`live/slots.rs:884-1124`):** `slot_reads_fast_serial` classifying `MissAct` inline via `slotwrite.rs` fast helpers (with the `MissAct::Stale` over-caching divergence at `:976, 1105`).
3. **Path 3 (`live/slots.rs:1127-1278`):** `slot_read_one` / `slot_read_miss` (`TableFast`), also called by `execpar.rs:907`.
4. **Path 4 (`live/slots.rs:1279-1309` + `slotwrite.rs:267-790`):** Canonical `write_slot` enforcing `Exit` discipline, `exact_view`/`exact_texel`, placed image creation, `hold_new_keep_prev`, and `texback_slot`.
5. **5th Duplicate (`live/execpar.rs:435-568`):** `slot_slice_pure` re-decodes `ResolvedRef`, `decode_buf_view`, `alias_at_ro`, and hook checks to gate Stage-2 parallel list recording.

### Target Abstraction: `SlotPlanSnap` + `ViewBlobCache` + Pure `plan_slot`
`ViewTable` (`frame/src/views.rs:204-229`) already encodes universal 64-bit view identities in `words[1..=2]` when `words[0] == VIEW_TAG`: `kind == 0` -> `(view_id, gen)` (dense table index + ABA-safe generation), `kind == 1` -> `(addr, size)`, `kind == 2` -> `(shape_id, addr)`. Ring-buffer descriptor copies change `r.addr` every frame (missing `slot_cache`) while `(view_id, gen)` and `(shape_id, addr)` repeat.

1. **`ViewBlobCache` (`greenfield/vkback/src/`):**
   - **Primary O(1) table:** `table_blobs: Vec<CachedViewEntry>` indexed directly by `view_id` for `kind == 0`, tagged with `(gen, umem_epoch, tex_epoch, res_id)`.
   - **Secondary map:** `FxMap<u64, CachedViewEntry>` for placed `kind == 2` `(shape_id, addr)` and hot CBVs, guarded by `(umem_epoch, tex_epoch)`.
   - **`CachedViewEntry`:** Stores pre-encoded descriptor bytes (`[u8; 64]` + `len` covering 32B RDNA4 and 64B RDNA2) + `res_id`, `stride`, `view_addr`, and image/sampler state (`srv`, `image`, `known_placed`, `clamped`).
   - **Invalidation:** `ViewForget` bumps `gen`; `gone_ids` rejects freed `res_id` in O(1); `umem` unmap/free bumps `umem_epoch`; image destroy/evict/`supersede_placed`/`targets_at`/`held_from`/`partial_min_lod`/`fresh` completion bumps `tex_epoch`; samplers use `sampler_epoch`.
2. **Single Pure Planner (`plan_slot(snap: &SlotPlanSnap, r: &SlotRead) -> SlotResolvePlan`):**
   - **Stage A:** `slot_cache.fast_holds` -> `Hit`.
   - **Stage B:** `DEDUPED` / `stale_words` / `watch` -> `Slow`.
   - **Stage C (`#197` Blob Hit):** On `VIEW_TAG` + `pure_fast_idx` + `!retry_bloom` + `!structure_views.contains(idx)` + valid `ViewBlobCache` hit (and `!fresh_images.contains(&image)`, `!uav_image_slots` binding-mode flip, `!texback` wanted UAV, `!paced_set`), emit `WriteCachedBuf` / `WriteCachedTex` / `WriteCachedSampler` directly via `Job::Bytes` + `FastCommit` — bypassing `ViewTable`, `buffers`/`images`, `decode_buf_view`, `umem::locate_span`, `view_range`, and `vkGetDescriptorEXT`.
   - **Stage D (Cold Unified Classifier):** One `resolve_ref` / `decode_buf_view` / `resolve_placed_tex_id` / `resolve_existing_{srv,uav}_view` yielding `Null`, `BufMiss` (carries `view_key` so `descjob` populates `BlobFill` back into `ViewBlobCache`), `TexCold`, `StructView`, or `Slow` (`write_slot`).
3. **Thin Execution Drivers:**
   - **Parallel driver** (`slotprep` + `commit_prepared_chunks`) and **Serial driver** (replacing both `slot_reads_fast_serial` and `TableFast`) execute the exact same `plan_slot` decisions; `execpar::slot_slice_pure` inspects `plan_slot` variants instead of duplicating decoding.

### Preserved Invariants & Differential Tests (`O1`, `O2`, `O8`, `O11`, `O12`)
- **Invariants:** Keep `RAW_TWIN` (`1 << 21`) / `VIEW_RAW_TWIN` (`1 << 28`) & `DESC_SHARDS = 4` `slot_key` co-sharding; keep `uav_image_slots` separate from `read_hooks` and force SRV<->UAV transitions through `TexPresharded`; keep `fast_commit_shard` `(idx >> 15) & 7`; reject `fresh_images` and `structure_views` (`RT_NULLED_VIEW_ADDR`) in Stage C so `hold_new_keep_prev` and `clear_structure_view_slot` always run; arm `texback_slot` strictly on non-null wanted UAVs after `hold_new_keep_prev`; preserve 48B `descjob::Job` (`JOB_BYTES_MAX = 32`); enforce `should_cache_resolved` (`View`/`NotAView`/`Stale` only).
- **Differential Parity Tests (before deletion):**
  1. Feed every view kind (`NotAView`, `AddrZero`, `BeyondTable`/`BadShape`, inline/table CBV, 16-bit `RAW_TWIN` vs `_UNORM`, unaligned `exact`, `FirstElement != 0`, `alias_at`, `held_from`, `min_lod`, `texback` UAV, `fresh` SRV vs target, `SRV_STRUCTURE` with `BOXON_RT=0/1`, samplers) through legacy Paths 1–4 and `plan_slot` parallel/serial drivers; assert identical `Job` bytes, `SlotBits`, `view_addr`, `slot_cache`, `texback`, `exact`, and `SlotPre` purity.
  2. Ring-buffer rotation test asserting `#197` hits emit identical descriptor/stride bytes with zero `vkGetDescriptorEXT`/`locate_span` calls and immediately invalidate on every epoch/`ViewForget`/`gone_ids` trigger.

---

## 5. Domain 4: Unified `CmdStream -> CmdTape -> Replay` & Fill Prepare (`#186`, `#199`)

### Current Engines & `#199` Stalls
- **3 Engines (`ClosedList` from `liststage.rs`):** Engine 1 (`live.rs` serial `decode_call`), Engine 2 (`fastlist.rs` zero-alloc stack fast-path), and Engine 3 (`execpar.rs` Stage 1 + `execpool.rs`/`execworker.rs`/`execworker_copy.rs` Stage 2 duplicating `push_block`, `draw_call`, `dispatch_call`, `execute_indirect`, `pre_op`, `close_clamps`, `clear_*`, `copy_*`).
- **`#199` Hotspots:**
  1. **2-hop recording + serial setup CB:** `execpar` produces heap-allocated `Op` (`Vec`/`Box` per op) `TapeData` on `vkback-list*`, merges on `vkback-live`, and only wakes `vkback-rec*` at `submit()`; `take_setup` (`submit.rs:78-94`) packs up to 256 fills (64 MiB) into a single `fcb` replayed by one worker; `submit.rs:271-281` blocks on `descjob::Ticket::wait()` before resolving `vkback-rec*` tapes (`own[1]` stall).
  2. **`tex: fill prepare` burst spikes (`fill.rs`, `refresh.rs`):** `CachedFillPlan` skips partial textures (`gaps > 0`), re-walking `umem::locate_span` + `backing_held` + `partial_shape` + `first_mapped_mip` per 64 KiB page on every refresh; multi-piece fills rebuild split `words` into `run_ring` every time; `used_now` drains the entire `texw.dirty` queue mid-`Copy*`; `submit_async_fills` bails to serial `setup_fills` whenever `setup.is_some()` or `!setup_fills.is_empty()` or `!texw.has_pending_img_setup()`.

### Target Abstraction: `CmdStream -> ListTranslator<R> -> CmdTape -> Eager Replay`
1. **Single Zero-Alloc `CmdStream` Cursor:** One cursor over `ClosedList` (`Rec`, `args_buf`, `slots_buf`, `targets_buf`) returning `Cmd<'a>` with stack scratch for small slices, wrapping `VKB_LIVE_SHOT.trace` cleanly as a thin decorator and deleting `fastlist.rs` plus duplicate decoders.
2. **Single Generic `ListTranslator<R: RecordEnv>`:** Parameterize shared recording logic (`draw`, `dispatch`, `execute_indirect`, `pre_op`, `clamp_pro`, `clear`, `copy`) over `DirectSerialEnv(&mut VulkanBackend)` and `SnapParallelEnv(&BackendSnap, &mut Stage1Cursors)`.
3. **Flat Zero-Allocation `CmdTape`:** Store command words (`ops: Vec<u32>`) and raw inline payloads (`arena: Vec<u8>`, `Copy` structs only — zero per-op `Vec`/`Box`), eliminating heap allocs on `vkback-list*` and heap drops on `vkback-rec*` (naturally fulfilling `O10`).
4. **Eager Streaming & Fill Optimizations (`#199`):**
   - Eagerly push completed `CmdTape`s to `vkback-rec*` as each `end_cb`/`execpar` chunk finishes (before `submit()`).
   - Shard `take_setup` fills across up to `REC_THREADS` small `CmdTape`s (16–32 fills/tape) with explicit detile-to-copy barrier ordering.
   - Overlap `tape::resolve` with `descjob::Ticket::wait()` in `submit.rs` (recording CBs only needs `[dbuf0.addr, dbuf1.addr]`, not finished descriptor bytes).
   - Extend `CachedFillPlan` (`fill.rs:132-139`) to cache `gaps > 0` plans (keyed by `(image, address, tiled_bytes, map_gen)`) and cached split run-table descriptors; change `used_now` to refresh only the forced ID (`refresh_one_forced(id)`); flush setup barriers ahead of async fills to stop `submit_async_fills` bailouts.

### Preserved Invariants & Differential Tests (`O4`, `O10`)
- **Invariants:** Preserve `list_commands_go_through_the_tape` (`policy.rs:255-289`, raw `dev.cmd_*` confined to `tape.rs` and `present*`); `INDIRECT_CLASS -> step_to_cs` + `pro_uav_overlaps` split + disjoint `scratch_base`/`clamp_head_base` + `epoch_copies` inline fallback (`#196`); `ClosedList::is_skippable` (`liststage.rs:590`); Stage-1 `sim_op` == Stage-2 `pre_op` parity and Stage-3 submission-order merge; `O10` wakeup-before-drop; `#102` `async_reader_reserve(next)` *before* `queue_call` + dual-timeline `fill_ring` ordering.
- **Differential Parity Tests (before deletion):** Feed synthetic `ClosedList` streams covering every `Entry` type through Legacy Serial/`fastlist`/`execpar`, `ListTranslator<DirectSerialEnv>`, and Stage 1 + `ListTranslator<SnapParallelEnv>`, asserting bit-for-bit identical `CmdTape` sequences, barriers, `clamp_pro` splits, `pstate`, and `issues`; round-trip test flat `CmdTape` vs legacy `Op`; verify partial `CachedFillPlan` (`gaps > 0`) parity and `map_gen` invalidation.

---

## 6. Domain 5: `VulkanBackend` Decomposition & Near-Cap Files (`#188`)

### `VulkanBackend` Split (~145 Fields -> 6 Cohesive Sub-Structs, `lib.rs` < 1,500 LOC)
Separating `VulkanBackend` (`lib.rs:279-696`) along thread/borrow boundaries eliminates 7–9 `Cell`/`RefCell` interior-mutability workarounds caused by `&self` methods (`flush_held`, `queue_call`, `over_line`, `pf`) and overlapping closures (`descjob::Aside::ctx.take()`, `pipewait::Hold::window`):

| Sub-Struct | Owned Domain & Fields | Borrow / Threading Win |
| :--- | :--- | :--- |
| **`CoreSubmit` (`core`)** | `d`, `cfg`, `host*`, `tm`, `tex`, `live`/`batch`/`lost`/`cur_seq`, timeline/serials (`async_wait_pending: u64`), `inflight`, `held`, `held_failed`, `submitter`, `lat_pool`/`lat_next`/`lat_pending`, `vk: tape::Tape` | Removing `pipewait::Hold` collision lets `flush_held` & `queue_call` take `&mut CoreSubmit`, dropping 5 `Cell`/`RefCell`s (`held`, `held_failed`, `async_wait_pending`, `lat_next`, `lat_pending`). |
| **`ExecSync` (`sync`)** | `rec`, `cb`, `ended`, `dirty`, mode flags (`precise`, `direct`, `narrow`, `merge_pass`, `clear_convert`), `pass_open`, `bound`, `SyncScopes`/epochs, `clamp_pro`, `pro_root_uavs`, `scratch*`, `rect*`, `stamps`, `gpu_clock` | Split-borrows `&mut self.sync` against `&self.pipe`, `&self.res`, `&self.desc`. |
| **`DescState` (`desc`)** | Layouts, `dbx`/`dsz`, `dbuf0`/`dbuf1`, staging/pending, sampler caches, heaps/`view_addr`, `SlotBits`, `twins*`, `exact*`, `aside: descjob::Aside` | Splitting `DescBufs` from `aside` eliminates `aside: RefCell` (`ctx.take()` hack in `descjob.rs:892, 983`). |
| **`ResidencyState` (`res`)** | `images`, `graveyard`, `retired`, `arena`, `arena_of`, `attach_*`, `views*`, `target_bytes: (Option<Instant>, u64, u64)`, `placed_*`, `shown*`, residency cadence, `fill_ring`/`life`/`run_ring`/`upload_ring`/`texw`/`setup*`, `rtas`/`accel_fn` | Changing `over_line(&mut self)` removes `target_bytes: Cell`; keeps RTAS retirement cleanly in `ResidencyState::retire()`. |
| **`PipeState` (`pipe`)** | `pipelines`, `built`, `pcache*`, `workers`, `gpl`, `hold`, `sstore`, `warm*`, internal compute pipes (`clamp`, `rect`, `writeback`, `detile`, `translating`) | Isolates `pipewait::Hold` from `CoreSubmit` and `DescState`. |
| **`DiagState` (`diag`)** | `status`, `issues`, `hot_counts`, `prof*`, `ts_pool`/`mk_pool`, `pstate`, `clamp_rep`, `flat_past*`, `texback`, `watch`, `qpool`, `probe` | Isolates diagnostics/counters (`pf` becomes `&mut DiagState` across hot paths). |

Keep `struct VulkanBackend` wiring, `new`/`with_dev`, `Backend` trait impl, and `Drop` in `lib.rs` (~700–900 LOC), moving internal helpers into cohesive modules (`lat.rs`/`gpuprof.rs`, `submit.rs`, `sync.rs`, `pipewait.rs`, `dump.rs`/`census.rs`).

### Near-Cap File Split Plan (`FAIL_LINES = 1500` in `policy.rs`)

| File | Current Non-Test / Total LOC | Cleanest Split Points |
| :--- | :--- | :--- |
| **`greenfield/umem/src/lib.rs`** | **1,499 / 1,524** | Extract `Memory::new` + capability/budget getters -> `umem/src/device.rs` (~380 LOC); extract lock-free queries (`gpu_address_of`, `locate_span`, `backing_of`, `span_of`) -> `umem/src/query.rs` (~145 LOC). |
| **`greenfield/vkback/src/slotwrite.rs`** | **1,498 / 1,606** | Move heap registry/slot addressing (`106-196`) -> `slotheap.rs`; move pure view resolvers (`1378-1497`) -> `imgview.rs`; move fast inline writers (`798-1180`) -> `slotfast.rs` (~380 LOC). |
| **`greenfield/umem/src/mapping.rs`** | **1,486 / 1,803** | Extract `create_pool`/`pool_view*`/batch ops (`767-1315`) -> `umem/src/pool.rs` (~550 LOC); extract pure interval math & coalescing (`1316-1487`) -> `umem/src/intervals.rs` (~170 LOC). |
| **`greenfield/vkback/src/live/slotprep.rs`** | **1,485 / 1,485** | Extract `SlotPrepPool` + `FastCommitCtx` parallel dispatch/commit (`1143-1485`) -> `live/slotpool.rs` (~345 LOC). |
| **`greenfield/vkback/src/live.rs`** | **1,473 / 1,473** | Extract queue hold/wait/remap scheduler (`82-123, 792-1039`) -> `live/queue.rs` (~290 LOC); extract serial `run_list_inner` -> `live/execserial.rs` (~250 LOC); move `rdc_*` -> `present.rs`. |
| **`greenfield/vkback/src/present.rs`** | **1,473 / 1,675** | Extract held-image/FSR/swapchain lifecycle into `present/swapchain.rs`, keeping the swapchain/present boundary clean for future Vulkan upscaler/FG middleware (FSR 3.1/FG, NVIDIA Streamline Vulkan / `VK_NV_low_latency2`). |
| **`greenfield/vkback/src/live/execpar.rs`** | **1,470 / 1,470** | Extract Stage-1 `SyncCarry`/`sim_op`/slot precheck + `BackendSnap` (`35-350`) -> `live/execprep.rs` (~315 LOC). |
| **`greenfield/vkback/src/live/execworker.rs`** | **1,469 / 1,833** | Mirror `execworker_copy.rs`: extract draw/dispatch/push-constant/clear recording (`414-1121`) -> `live/execworker_draw.rs` (~705 LOC). |

---

## 7. Domain 6: `umem <-> Arena` Residency Separation & `ImgPool` (`#194`, `#195`)

### `#194`: Eliminating `>= 2 GB` Raw-Texture Double Residency
Currently, `0x2404` heaps and `WRITE_COMBINED` pools (`viewspace.rs:28-43`) mix VB/IB/BVH buffers with raw swizzled placed textures in `Kind::Vram` (`~2-3 GiB`), while `vkback` creates a second `VK_IMAGE_TILING_OPTIMAL` copy in `Arena` (`imgmake.rs:87-105`), tripping `VK_EXT_memory_budget` (`over_line()`).

1. **Direct-GPU-Use Pinning (`DirectBufferPins`, 64 KiB granularity in `vkback`):** Mark 64 KiB pages served by `locate_span`/`memory_of` for buffer descriptors (`bufview.rs`/`slotprep.rs`), VB/IB/indirect args (`draw.rs`/`execworker.rs`), RTAS BLAS/TLAS inputs (`rtas/live_build.rs`), and `make_linear_in_place`. Enqueue `demote_candidates` from `fill.rs` only for placed non-linear textures (`address != 0`, `(flags & 7) == 0`, `gaps == 0`), clamped inward to `[align_up_64k(addr), align_down_64k(addr + tiled_bytes))` and excluding any page in `DirectBufferPins`, `targets_at`, or `texback`.
2. **Sparse Migration in `umem` (`Memory::migrate_ranges(&[(addr, len, to_kind)])`, batched by `#235`; `migrate_submit` + `migrate_complete` are its halves, `to_kind == Vram` compacts):** Under `Memory::state`, `claim` the range and chunk mappings, `os::protect_range(..., Prot::Read)` if `m.cpu == true` (coordinating with `boxon-gpu-vk` fault handling), allocate slices in dedicated `GttWriteCombined` chunks, GPU-DMA copy `vkCmdCopyBuffer` (`old_chunk -> new_chunk`, ordered after `reader_submitted`/`async_submitted`), rebind sparse `Window` via `carve_with(unbind: false)` + `insert_mapping_with(overwrite: true)` (`binds.rs:488-534`, bumping `map_gen()`), restore CPU mapping protections (`Prot::ReadWrite` or `TexWatch` `PROT_READ`), and `free_piece` (`bury`) the old `Vram` slice. Re-promote back to `Kind::Vram` if a pinned buffer later reuses a demoted 64 KiB page.
3. **Whole-BO Reclamation (`Memory::compact_sparse_vram_chunks()`):** Cadenced at `Present()` when `Vram` chunks have `>= 64 MiB` free holes and `< 50%` occupancy, migrate surviving non-texture slices out of sparse `Vram` chunks into denser `Vram` chunks so `free_bytes() == size` frees whole 64 MiB BOs back to RADV (`O7`). Tag heavily demoted pools with `demote_hint` so new allocations start in `GttWriteCombined`.
4. **`vkback` Cache & `TexWatch` Sync:** `insert_mapping_with` bumps `map_gen` (invalidating `runs.plan_cache`), and `vkback` calls `texw.set_dev(tex_id, new_backing_ranges)` (`texwatch.rs:199-213`) so `by_dev` write-matching stays intact when `chunk.device_address` changes.

#### Deferral & Verified Safety Preconditions (`#194`)
Commit `6c81f57` already achieved `0` VRAM refusals (`-355 MB` VRAM), so implementing `#194` sparse `umem::Memory::migrate_ranges` (then `migrate_range`) + `DirectBufferPins` is **deferred** unless post-refactor live profiling shows VRAM pressure. Before implementing `#194`, all 5 audited safety preconditions must be satisfied:
1. Defer `free_piece` suballocation reuse in `binds::Order` (`DeadPiece` in `graveyard` gated on `tl` + `reader` + `async_reader`).
2. Handle aliased `Mapping`s (`view()`, `pool_view*`) and `PoolState::backing` chunk coherence atomically.
3. Record `Prot` per `Mapping` + add `watch.rs` VEH fence while `Prot::Read` is held during DMA copy.
4. Pin static `slot_cache` buffer descriptors persistently (not decaying frame TTLs).
5. Pin `make_linear_in_place` (`umem::memory_of`) backing ranges for the image's retired lifetime.

### `#195`: Pre-Bound `VkImage` Pooling (`greenfield/vkback/src/imgpool.rs`)
Because `vkBindImageMemory` is immutable (`VUID-vkBindImageMemory-image-01044`), pool **pre-bound `(VkImage, arena::Piece, mem_ty)`** entries for non-target sampled textures (`(desc.flags & 7) == 0 && !is_depth && !linear_inplace`), keyed by `(image_type, format, extent, mips, layers, samples, usage, flags, sharing_concurrent, mem_ty)`. Keep `imgpool.rs` as its own module outside `lib.rs` (within the `1,500`-line policy cap).

- **Preserve `O5`:** Only park in `ImgPool` from `VulkanBackend::retire()` once `done >= retire_serial` and `block_ready <= done` (after views/`attach_cache`/`life` are cleared and `arena_of.remove` yields `piece`). On `imgpool.take(key)` hit in `imgmake.rs`, call `arena.made(image, self.last_draw_serial)` + `fresh_mem.remove` so `hold_new_keep_prev` gates descriptor publication behind `self.last_draw_serial` (zero `vkWaitSemaphores`), queue `UNDEFINED -> GENERAL` in `texw`, re-insert `arena_of`, and restore `life.in_gtt` (without re-incrementing `spilled`).
- **Preserve `O7`:** Track `pooled_bytes_by_block[blk]` in `ImgPool`, subtract it in `block_used_bytes_snapshot` so `let_go_idle` does not skip nearly-empty blocks, drain a block's pooled images before `reclaim_empty_under_pressure`, drain oldest VRAM pooled images before `make_image` spills to GTT or allocates a new `Arena` block, enforce hard caps (`<= 512` images, `<= 192 MiB`, 3s TTL), and drain all pooled images in `VulkanBackend::drop` before `arena.destroy`.

---

## 8. Domain 7: Vulkan-Only HLE Cut, IPC Contract & Windows Vulkan Parity (`#189`, `#201`, `#70`)

### HLE & Bridge Simplification (`#189`)
- **`crates/boxon-hle` (~13.2k LOC deleted):** Delete the legacy D3D12 `xmem`, `dstorage`, `d3d12x`, and dead undeclared `modules/video` modules along with `is_vulkan_backend()` runtime branching (`modules/mod.rs:53-95`, `host.rs:97-107`). Promote `vk_hle/*` to be the single HLE implementation.
- **`greenfield/wine/vkback-bridge` vs `umem-unix`:** `vkback-bridge` duplicates all 22 `umem` ops (`OP_HELLO..=OP_LAST_ERROR`) and carries an active bug in `OP_UNVIEW` (`vkback-bridge/src/lib.rs:228-230` ignores `c.a[2] & 1` `left_by_failed_remap`); route `umem` ops through shared dispatch helpers and fix `OP_UNVIEW`.
- **`texback`:** Deleting `crates/boxon-gpu` removes the legacy D3D12 CPU-tiling `texback.rs`, leaving `vkback/src/texback.rs` (GPU `detile.comp` into `umem`) as the single implementation.

### Preserved Contracts (`codes.rs`, `#70`, `#201`)
- **PE <-> Unix IPC (`greenfield/wine/codes.rs`):** `Call { a: [u64; 6], o: [u64; 6], ret: i64 }` across `__wine_unix_call_dispatcher` (Wine) and `bridge_dispatch` (in-process Windows / `BOXON_VKBACK_UNIX_DISABLE=1`), with ops `0..=21` (`UMEM_OP_COUNT`) and `22..=33` (`LIVE_OP_COUNT`) and `INSIDE`/`CLOSED` 2s shutdown drain in `unixgate.rs`.
- **Windows Vulkan `umem::os_win.rs` (`#70`):** Preserve `Mutex<VmTracker>` (`VirtualAlloc2` `MEM_RESERVE_PLACEHOLDER` / `MEM_COALESCE_PLACEHOLDERS` + `MapViewOfFile3` vs `vk_hle/xmem.rs` `in_proc` flag), `WIN_GRAN = 64 KiB`, `vk_owned` deferred `VirtualFree` until `release_handle()` (preventing `amdgpu` HMM userptr races), and `VK_EXT_external_memory_host` private imports. When hardening Windows NVIDIA/AMD drivers (`#70`), account for emulator-specific quirks in `VK_EXT_descriptor_buffer` (per-vendor `32B`/`64B` payload alignment) and `VK_EXT_external_memory_host` WDDM host-import limits (with explicit staging fallback when required).
- **`#201` Guest Timing Boundaries:** Audited three async/timing boundaries for future `water` session variance investigation: `vk_hle/dstorage` `page_list` 1500 ms spin & priority scheduling, 50 ms `OP_LIVE_DONE` / CPU-clock `GpuTimestamp` write latency, and `XTaskQueue` `ThreadPool` + 50 ms `OP_LIVE_REMAPS` polling.

---

## 9. Domain 8: Toggles, Workspaces & Mechanical Policy Gates (`#187`, `#190`)

### Env Toggle Pruning (`#187`: 161 -> 110 Entries in `greenfield/tools/policy/toggles.txt`)
- **Keep (110 total):** **65** user/runtime/path/tune/hardware/external/test switches (reclassifying `VKB_SHADER_OVERLAY` -> `option`, `BOXON_DATA_DIR`/`BOXON_UMEM_SO` -> `path`, `BOXON_FAST_CORES`/`BOXON_VIEW_THREADS`/`BOXON_GUARD_REST` -> `tune`, display/cache/port-descriptor flags -> runtime controls) + **45** active diagnostic/bisect flags (31 `vkback`/`umem` `debug` + 7 active A/Bs + 7 `boxon-gpu-vk` diagnostics).
- **Prune (51 total):** **16** settled A/B switches (`VKB_MERGE_PASS`, `VKB_NARROW`, `VKB_ROOT_VRAM`, `VKB_CLEAR_CONVERT`, `VKB_FILL_PARTIAL`, `VKB_XOR_DETILE`, `VKB_LINEAR_INPLACE`, `VKB_PRESENT_CALL`, `VKB_TEXTURE_ROOM`, `VKB_TEXTURE_SWEEP`, `VKB_TEX_POLL`, `UMEM_BIND_COALESCE`, `UMEM_BIND_MERGE`, `VKB_NO_RTBUILD`, `VKB_TEX_LAZY`, `VKB_TITLE_KIND`); **10** dead/one-off/CLI-only probes (`VKB_DBUF0_SENTINEL`, `VKB_POOL_TRIM_MS`, `VKB_ARENA_BLOCK_MB`, `VKB_KEEP_DESTROYED`, `VKB_FAULT_SITES`, `BOXON_DESERIALIZE_CENSUS`, `VKB_NOP_TIMING`, `VKB_PREAPPLY`, `VKB_PROBE`, `VKB_TEST_SHADER`); **25** dead/settled `boxon-gpu-vk` toggles (including broken `BOXON_AB`, compile-time `BOXON_TRANSLATOR`, and `BOXON_VKBACK_DEDUPE` + 22 settled switches). (The 39 `vkshader`-only `BOXON_*` switches stay auto-tracked via `BOXON_SHADER_SWITCHES` in `vkshader/build.rs`.)

### Workspace Consolidation & Warning Zeroing (`#190`)
1. **Unify 5 non-fixture Cargo workspaces into root `Cargo.toml`:** Remove `greenfield` from `exclude`, add all 11 `greenfield/*` packages (including `wine/*`, `translate`, `isa-disasm`) to `members` with `default-members = ["crates/*", "apps/*", "xtask"]` so `translate-dir`'s `boxon-vkshader/diagnostics` feature never bleeds into release/live builds. Delete `greenfield/{Cargo,wine/Cargo,vkback/translate,tools/isa-disasm}/Cargo.{toml,lock}` (resolving 47 drifted crates and fixing broken `isa-disasm/Cargo.lock`), align `edition = "2024"`, centralize shared `[workspace.dependencies]`, keep `tests/fixtures/hle-probe` isolated, and drop `--manifest-path` from build scripts/docs.
2. **Eliminate compiler & doc warnings:** Deleting `crates/boxon-gpu` and `crates/boxon-shader` immediately eliminates 82+ root warnings; fix the remaining **9** `greenfield` warnings, **23** `greenfield` `cargo doc` warnings, `boxon-gpu-vk` (28), `boxon-hle` (`vk_hle/viewspace.rs` 25 + 3), `boxon-loader` (2), and ~62 `allow(dead_code)` annotations (removing module-wide `#![allow(dead_code)]` in `rayquery.rs`, `bitcode.rs`, `console_insn_decode.rs`), then enable `dead_code = "deny"` / `unused_imports = "deny"`.

### 4 New Mechanical `policy.rs` Gates (`greenfield/vkback/tests/policy.rs`)
1. **Include `vkshader` in size ratchets:** Stop skipping `vkshader` at `policy.rs:63`, exclude `*_tests.rs` from non-test line counting, and ratchet `lower.rs`, `resource.rs`, `ir.rs`, `opt.rs`, `structure.rs`, and `rayquery.rs` downward via `oversize.txt` as modules split; skip `env!("...")` literals in `toggles_in()`.
2. **Enforce complete wire contracts:** Assert `VIEW_AS`, `SLOT_STRIDES*`, `VIEW_ADDRESSES`, `FLAT_*`, `TITLE_ADDRESS_BITS`, and `size_of::<descjob::Job>() == 48` alongside `RAW_TWIN`/`VIEW_*` in `policy.rs`.
3. **Deterministic `spirv-val` gate:** Run `halves`, `rayquery`, `coherent`, and `valdump` rewrites over valid SPIR-V fixtures and assert `spirv-val --target-env vulkan1.3` exits `0` (failing loudly when `spirv-val` is missing under gate/strict mode).
4. **Module header & `cargo doc` gate (`Rule 13`):** Require `//!` headers across `greenfield/*/src/**/*.rs` and `crates/boxon-gpu-vk/src/**/*.rs` (fixing the 5 currently missing headers) plus warning-free `cargo doc --no-deps` for `greenfield` crates.

---

## 10. Quad Sample Masks: Pixel-Shader Prologue (`#215`, `O29`)

**Problem.** The title sets a 64-bit mask (list slot `0x470`) that is four 16-bit sample lanes, one per pixel of a screen-aligned 2x2 quad. Vulkan's `pSampleMask` and `vkCmdSetSampleMaskEXT` are one value for every pixel, so neither can express it.

**Chosen mechanism.** `spv_pass/quadmask.rs` adds a prologue to each pipeline's own copy of the pixel shader: it reads `gl_FragCoord`, picks the pixel's lane from two push words, and for 1 sample demotes the invocation to a helper when bit 0 is clear (derivatives stay valid; no colour, depth, stencil or UAV write), or for several samples stores the lane to `gl_SampleMask[0]`.

**Why this and not the alternatives.**
- *Per-mask pipeline variants* (a specialization constant or a rebuilt module per value): rejected, 11 values and growing, and they would multiply the pipeline count (`AGENTS.md` rule 8 spirit; the issue forbids it).
- *Dynamic state:* none exists per pixel-in-quad.
- *Mask in a descriptor or buffer:* needs a new binding in every layout and a buffer write per change; the push block already travels with every draw.
- *Push words 62-63* (offset 248): pixel stages start at word 32 and the translator declares only the members a shader uses, so a shader's push struct ends well below 248. The pass appends two members to the existing struct (or adds a new block), and leaves a module alone when its members reach 248. A real set of 300 translated pixel shaders all had room and validated in both modes.
- *Always inject, push all ones when off:* the setting changes live with no rebuild; the cost is a few ALU ops and one push (8 bytes) per draw, both measured by the `partial mask` counter and the live frame time.

**Single source for serial and parallel.** Both draw paths push through `quadmask::push_bytes` (`draw.rs`, `execworker/draw.rs`); `ListRec.quad_sample_mask` carries the state and the stage-1 classifier treats the entry as state, so no list falls back to serial.

**Pipeline caches.** The pass file is hashed into `VKB_POST_SPV_HASH` (`spv_pass/mod.rs`), so `VkPipelineCache` files made before it are not reused.

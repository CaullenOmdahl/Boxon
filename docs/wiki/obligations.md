# Behavioral Obligation & Invariant Ledger

Every refactor or performance pass MUST preserve all obligations below. Each obligation maps a cross-subsystem contract to its in-code `// INVARIANT (<issue>):` anchor and mechanical test.

## Cross-Crate Wire Contracts

| Contract | Producer | Consumer | Mechanical Check |
| :--- | :--- | :--- | :--- |
| `RAW_TWIN == VKBACK_RAW_VIEWS` (`1 << 21`) | `greenfield/vkback/src/lib.rs` | `greenfield/vkshader/src/emit/lower.rs` | `vkback::t255_tests`, `policy.rs` |
| `SLOT_STRIDES` flags (`VIEW_INTEGER` bit 31, `VIEW_SIGNED` bit 30, `VIEW_AS` bit 29, `VIEW_RAW_TWIN` bit 28) | `greenfield/vkback/src/fmt.rs` (`view_kind`) | `greenfield/vkshader/src/emit/shader.rs`, `lower.rs` | `fmt::tests::view_kind_marks_integer_formats`, `policy.rs` |
| `TRANSLATOR_VERSION` & env fingerprint | `greenfield/vkshader/src/lib.rs` | `vk-store`, `vkback/src/shader.rs`, `boxon-gui` | `policy::vkshader_env_switches_and_shader_cache_fingerprint_are_tracked` |
| `size_of::<descjob::Job>() == 48` | `greenfield/vkback/src/descjob.rs` | `slotprep.rs`, `ShardPool` | Compile-time `const _: () = assert!(...)` |
| Non-test file size caps & toggle registry | `greenfield/tools/policy/{oversize,toggles}.txt` | All `greenfield/` & `crates/boxon-gpu-vk/` | `cargo test -p vkback --test policy` |

## Behavioral Obligations

| ID | Issue(s) | Obligation | Code Anchor(s) | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **O1** | `#143`, `#162` | `half_views` typed 16-bit buffer loads use immutable `R16*_UINT` companion slots at `index + RAW_TWIN`—never serial `slotprep` bailouts or env-gating off. | `descjob.rs`, `slotprep.rs`, `halves.rs` | `live::slots::tests`, `halves::tests` (`spirv-val`) |
| **O2** | `#160`, `#207` | `fmt::raw_u16_twin` twins `_FLOAT`, `_UINT`, `_SINT` only—never `_UNORM`/`_SNORM` (`11, 13, 35, 37, 56, 58`). `lower.rs` checks `VIEW_RAW_TWIN` in `SLOT_STRIDES` and branches to `bufferLoad.f32` + `legacyF32ToF16` when unset. | `fmt.rs`, `lower.rs` | `fmt::tests::raw_u16_twin_maps_16bit_formats_to_unsigned_int_twins`, `halves::tests` |
| **O3** | `#207` | `halves::classify_consumer` checks mixed-precision `v_fma_mix*` (`opsel_hi`) *before* `ends_with("_f16")`, checks `sdwa_subword` *before* `v_mov_b32`/`v_xor_b32`, and disqualifies `v_mov_b32`/`v_cndmask_b32` with float modifiers. | `halves.rs` | `boxon-vkshader` lib tests (`278/278`) |
| **O4** | `#154`, `#166`, `#171`, `#196` | Cross-`s_barrier` compute UAVs must preserve WGP visibility across dual-CU RDNA L0 caches without emitting illegal `OpNop` in SPIR-V annotations section. Post-translation SPIR-V passes must remain `spirv-val` legal and invalidate pipeline caches when changed. | `lower.rs` (`find_coherent`), `coherent.rs` | `coherent::tests`, `spirv-val` |
| **O5** | `#101`, `#192` | Suballocation from fresh arena blocks (`b.ready > done`) must pair `arena.made_unready` + `hold_new_keep_prev` instead of blocking `vkWaitSemaphores` (`wait_fresh`) or bypassing `Got::Wait` into `own_memory`. | `arena.rs`, `slotwrite.rs` | `arena::tests::adopted_maker_block_keeps_post_alloc_ready_serial` |
| **O6** | `#193` | `Present()` housekeeping (`rtas_maintain_at_present`, `let_go_idle`, `source_sweep`) stays strictly cadenced (`frame_no % 4 == 0`) with 50 ms TTL `cached_vram_budget` so steady `present: pipelines` stays `< 5 ms/60f`. | `pipewait.rs`, `residency.rs`, `rtas/live_build.rs` | Multi-scenario `vk.log` gate |
| **O7** | `#194` | `let_go_idle` prioritizes lowest-occupancy arena blocks so `reclaim_empty_under_pressure` frees whole 64 MiB BOs back to RADV; `index_slots` frame pacing never increments `refused (VRAM budget)`; `refused_slots` drains on VRAM or GTT recovery. | `arena.rs`, `residency.rs`, `slotwrite.rs`, `lib.rs` | `arena::tests`, live desktop VRAM check |
| **O8** | `#197` | `fast_commit_shard` maps shards via `idx >> 15` (32k slots = disjoint 64-byte `SlotBits::summary` cache lines); `uav_image_slots` stays separate from `read_hooks`. | `live/slotprep.rs`, `live/slots.rs` | `fast_commit_shard_maps_shards_to_disjoint_summary_cache_lines` |
| **O9** | `#198` | `umem::os_unix` caches persistent `PROT_READ` `MAP_SHARED` chunk mappings and unmaps before `close` in `release_handle`; `rtas` `inst_ring` never wraps over uncompleted GPU reads (`#131`). | `umem/src/os_unix.rs`, `rtas/live_build.rs` | `cached_read_backing_maps_once_and_unmaps_on_release` |
| **O10** | `#199` | Tape replay workers signal `b.rem` / `b.cv.notify_all()` *before* dropping `TapeData` so heap frees stay off `vkback-submit`'s wakeup path. | `tape.rs`, `texwatch.rs`, `refresh.rs` | `vkback` unit tests + `vk.log` |
| **O11** | `#201` | `texback` hooks **only UAV descriptor slots**—never `OMSetRenderTargets` or `CopyTextureRegion` (transient placed RTVs alias character vertex/morph heaps and corrupt faces). `SW_64KB_R_X` supports 1/2/4/8/16B elements for both Series X and Series S. | `crates/boxon-formats/src/xor.rs`, `texback.rs`, `slotwrite.rs` | `boxon-formats` tests (`50/50`), `texback::tests` |
| **O12** | `#202`, `#203` | `RT_NULLED_VIEW_ADDR` suppresses `ERROR rule32` on `BOXON_RT=0`; 0-length views fast-null; `hold_new_needs_sync_bind` gates non-target SRVs only. | `slotprep.rs`, `bufview.rs`, `arena.rs` | `arena::tests::hold_new_needs_sync_bind_gates_only_non_target_srvs` |

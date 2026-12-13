# Boxon Engineering Wiki

Living architecture reference, behavioral obligation ledger, and diagnosis playbook for the Boxon Vulkan runtime (`greenfield/`) and PE/HLE frontend (`crates/`).

> **Hard Repo Policy:** Follow [AGENTS.md](../../AGENTS.md) Rules 11–13 and [docs/asset-policy.md](../asset-policy.md) on every fix and refactor. Never place third-party title names, proprietary binary names/paths, or save-slot identifiers in any wiki page, test, or commit.

## Wiki Index

- **[Target Abstractions & Refactor Blueprint](abstractions.md)** — Synthesized 8-domain architecture map, immediate lowering/bridge bugs surfaced during audit, combined refactor slices (`#185`–`#190`, `#194`–`#207`), and differential parity test plans.
- **[Obligation & Invariant Ledger](obligations.md)** — Cross-crate wire contracts and numbered behavioral obligations (`O1`–`O24`) that must survive every optimization and refactor, each linked to its `// INVARIANT (<issue>):` anchor and mechanical test.
- **[Active Unknowns Ledger](unknowns.md)** — Unresolved rendering/behavior defects (`#207`, `#201`), ruled-out hypotheses, and next falsifiable experiments so dead ends are never re-run.
- **[Diagnosis & Visual Gates Playbook](diagnosis-and-visual-gates.md)** — Required workflow for isolating shader, descriptor, residency, and visual bugs using `smoke-gate.sh`, `shot.gpuprof`, `shot.texcheck`, and `vk-store`.
- **[Contributor Contract](../../CONTRIBUTING.md)** — Non-negotiable rules for upstream and downstream contributors, including the issue **Definition of Ready** ([research and reinforcement gate](../issue-reporting.md#5-definition-of-ready--research-and-reinforcement-gate)), commit/PR format, AI accountability, and validation gates.

## Crate & Subsystem Map

| Area | Path | Responsibility | Thread / Ownership Model |
| :--- | :--- | :--- | :--- |
| Unified Memory | `greenfield/umem/` | Guest VA reservations (`device.rs`, `query.rs`), sparse Vulkan BO pools (`pool.rs`, `intervals.rs`, `Vram`/`GttCached`/`GttWriteCombined`), persistent `PROT_READ` chunk maps (`os_unix.rs`, `os_win.rs`), DMA chunk migration & `DeadPiece` reclaim (`migrate.rs`, `binds.rs`) | `Memory::lock_state()` mutex; reader/async timeline reservations |
| Shader Translator | `greenfield/vkshader/` | Console ISA -> IR -> DXIL -> SPIR-V (via `dxil-probe`), `emit/lower/` (`lower.rs` + 18 child modules including `valu16.rs`, `io_export.rs`, `bvh_lift.rs`), `emit/sig_parse.rs`, `halves.rs` 16-bit views, `rayquery/` BVH lifting, WGP coherency | Stateless per-shader translation (`translate-dir` / `vk-store warm`) |
| Frame & Formats | `greenfield/frame/`, `crates/boxon-formats/` | Command stream decode, `SW_64KB_R_X` Series X / Series S XOR tiling tables, texture metadata | Pure CPU data structures & decoders |
| Direct Vulkan Backend | `greenfield/vkback/` | `VulkanBackend` (`lib.rs`, `state.rs` `{DescriptorState, ResidencyState, SyncState, PipelineState}`, `backend_init.rs`, `backend_ops.rs`, `backend_diag.rs`), descriptor heap (`slotplan.rs`, `viewcache.rs`, `SlotBits`, `descjob`, `slotprep`, `slots_serial.rs`, `slotwrite_ext.rs`), unified `live/cmdstream.rs` + `execpar_run.rs` + `tape.rs`, `spv_pass/` (incl. `quadmask.rs`, `#215`), `Arena` + `imgpool.rs` (`#195`), `DirectBufferPins` + clean-texture demotion (`pins.rs`, `demote.rs`), `residency`, `rtas` (`live_build.rs`, `live_slab.rs`, `live_util.rs`) | `vkback-live` (renderer), `vkback-desc*` (4 descriptor shards), `vkback-submit` + 8 tape workers |
| Wine / Unix Bridge | `greenfield/wine/vkback-bridge/`, `vkback-unix/`, `umem-ops/` | PE <-> Unix IPC call codes (`codes.rs`), shared `umem-ops` dispatch helpers, and live session bootstrap | Cross-boundary IPC |
| PE Runtime & GUI | `crates/boxon-hle/`, `crates/boxon-gpu-vk/`, `apps/boxon-gui/` | Single `vk_hle/*` Vulkan HLE path (legacy D3D12 `crates/boxon-gpu`/`boxon-shader` removed), DirectStorage, launcher UI | Guest process + launcher |

## Active Refactor Roadmap (`#185`–`#190`, `#194`–`#199`)

Detailed target designs, invariants, and differential parity suites for every domain live in [Target Abstractions & Refactor Blueprint](abstractions.md).

| Slice | Issue(s) | Scope | Status |
| :--- | :--- | :--- | :--- |
| **1A** | `#187` | Env toggle pruning (`toggles.txt`) | Completed (`390efc0`) |
| **1C** | `#189` | Vulkan-only cut (deleted `crates/boxon-gpu`, `crates/boxon-shader`, and legacy D3D12 HLE) | Completed (`c52ce44`) |
| **1B** | `#190` | Root workspace unification, `umem-ops`, 0 warnings, expanded `policy.rs` gates | Completed (`ec26660`) |
| **2A** | `#185` + `#197` | Unified `SlotResolvePlan` + `ViewBlobCache` + `tex_epoch` | Completed (`1ee10a3`) |
| **2B** | `#186` + `#199` | Unified `CmdStream`, submit overlap + fill sharding, partial `CachedFillPlan`, single-ID `used_now` | Completed (`8b6868c`) |
| **3A-1** | `#196` + `#188` | `spv_pass/` + `VKB_POST_SPV_HASH` + 5 `vkshader` splits | Completed (`b1e1c2a`) |
| **3A-2** | `#188` | `emit/lower.rs` split into 15 child modules (`emit/lower/*`) | Completed (`2b2fe5f`) |
| **3B-1** | `#188` | Remaining oversize & near-cap splits (`backend_init.rs`/`backend_ops.rs`/`backend_diag.rs`, `umem`, `slotwrite`, `live`, `present`); `oversize.txt` cleared to zero | Completed (`9f89a04`) |
| **3B-2** | `#195` | Pre-bound `ImgPool` (`greenfield/vkback/src/imgpool.rs`, preserving `O5`/`O7`) | Completed (`main` `f4dff24`) |
| **4B–4C** | `#197`, `#199` | `ResourceTex` `FastCommit`, eviction smoothing, `HoldAction::GpuOrdered` eliminating `wait: fresh memory` (`p95 161.7 ms`) | Completed (`perf/slice-4b-slots-and-sweeps`) |
| **5A–5B** | `#194` | `umem::Memory::migrate_range` + `DeadPiece` + `DirectBufferPins` + PE `migrate_freeze` VEH fence + `MigratePauseGuard` + clean placed-texture/target `Vram -> GttWriteCombined` demotion + sparse arena/chunk compaction (`heap 1 = 10.77 GiB`, `-3.41 GiB`, `0` refusals) | Completed (`ec55b3b`) |
| **5B+** | `#235` | Batched demotion migration: `umem::Memory::migrate_ranges` / `migrate_submit` / `migrate_complete` (one claim, one command buffer, one submit, one wait per scan class), `OP_UMEM_MIGRATE` modes 4/5, the `boxon-demote` thread off the title's send path, renderer pause shortened to plan + submit for demotions; per-range `migrate_range` / `compact_vram_range` / `MigratePauseGuard` removed | In review (live Series S A/B pending) |
| **5C** | `#218`, `#195`, `#210` | End-to-end `BOXON_FRAME_INTERVAL_MS` & uncapped clock (`#218`), async `ImgPrecreator` + `ViewEntry` pre-detile + `<= 128x128` tail-mip fallback + active-draw root-table pacing (`#195`, `#210`) | Completed (`2f2f11e`, `b379ff0`) |
| **5D** | `#196` | Dynamic BLAS in-place `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` refits (`compute_blas_topo_sig`), concurrent multi-TLAS setup recording, and `image_usage_and_flags` + `VkImageFormatListCreateInfo` enabling RADV color DCC | Completed (`28f499a`) |
| **5E** | `#188` | Split all remaining `>1,350`-LOC modules (`<= 1,334` max non-test LOC repo-wide, `oversize.txt` empty) and decomposed `VulkanBackend` into `DescriptorState`, `ResidencyState`, `SyncState`, and `PipelineState` (`vkback/src/state.rs`) | Completed (`feat/v0.5.0`) |

# Boxon Engineering Wiki

Living architecture reference, behavioral obligation ledger, and diagnosis playbook for the Boxon Vulkan runtime (`greenfield/`) and PE/HLE frontend (`crates/`).

> **Hard Repo Policy:** Follow [AGENTS.md](../../AGENTS.md) Rules 11–13 and [docs/asset-policy.md](../asset-policy.md) on every fix and refactor. Never place third-party title names, proprietary binary names/paths, or save-slot identifiers in any wiki page, test, or commit.

## Wiki Index

- **[Target Abstractions & Refactor Blueprint](abstractions.md)** — Synthesized 8-domain architecture map, immediate lowering/bridge bugs surfaced during audit, combined refactor slices (`#185`–`#190`, `#194`–`#207`), and differential parity test plans.
- **[Obligation & Invariant Ledger](obligations.md)** — Cross-crate wire contracts and numbered behavioral obligations (`O1`–`O12`) that must survive every optimization and refactor, each linked to its `// INVARIANT (<issue>):` anchor and mechanical test.
- **[Active Unknowns Ledger](unknowns.md)** — Unresolved rendering/behavior defects (`#207`, `#201`), ruled-out hypotheses, and next falsifiable experiments so dead ends are never re-run.
- **[Diagnosis & Visual Gates Playbook](diagnosis-and-visual-gates.md)** — Required workflow for isolating shader, descriptor, residency, and visual bugs using `smoke-gate.sh`, `shot.gpuprof`, `shot.texcheck`, and `vk-store`.

## Crate & Subsystem Map

| Area | Path | Responsibility | Thread / Ownership Model |
| :--- | :--- | :--- | :--- |
| Unified Memory | `greenfield/umem/` | Guest VA reservations, sparse Vulkan BO pools (`Vram`, `GttCached`, `GttWriteCombined`), persistent `PROT_READ` chunk maps | `Memory::lock_state()` mutex; reader/async timeline reservations |
| Shader Translator | `greenfield/vkshader/` | Console ISA -> IR -> DXIL -> SPIR-V (via `dxil-probe`), `halves.rs` 16-bit views, `rayquery.rs` BVH lifting, WGP coherency | Stateless per-shader translation (`translate-dir` / `vk-store warm`) |
| Frame & Formats | `greenfield/frame/`, `crates/boxon-formats/` | Command stream decode, `SW_64KB_R_X` Series X / Series S XOR tiling tables, texture metadata | Pure CPU data structures & decoders |
| Direct Vulkan Backend | `greenfield/vkback/` | Descriptor heap (`SlotBits`, `descjob`, `slotprep`), `Arena` image suballocation, `residency`, `rtas`, `tape` replay, `coherent` | `vkback-live` (renderer), `vkback-desc*` (4 descriptor shards), `vkback-submit` + 8 tape workers |
| Wine / Unix Bridge | `greenfield/wine/vkback-bridge/`, `vkback-unix/` | PE <-> Unix IPC call codes (`codes.rs`) and live session bootstrap | Cross-boundary IPC |
| PE Runtime & GUI | `crates/boxon-hle/`, `crates/boxon-gpu-vk/`, `apps/boxon-gui/` | D3D12.X / HLE shim, DirectStorage, launcher UI | Guest process + launcher |

## Active Refactor Roadmap (`#185`–`#190`)

Detailed target designs, invariants, and differential parity suites for every domain live in [Target Abstractions & Refactor Blueprint](abstractions.md).

1. **Slice 1 (`#187`, `#189`, `#190`):** Toggle pruning complete (`#187`, `390efc0`); next execute the Vulkan-only cut (`#189`: delete legacy D3D12 crates/HLE after porting missing 16-bit/`d16` fixes) and workspace unification / warning zeroing / expanded mechanical gates (`#190`).
2. **Slice 2 (`#185`, `#186`):** Consolidate the 4 descriptor-slot resolution paths onto a single `SlotResolvePlan` core and unify the 3 command-list engines, verified with differential parity tests *before* deleting legacy paths.
3. **Slice 3 (`#188`):** Decompose `greenfield/vkshader/src/emit/lower.rs` and `VulkanBackend` (`greenfield/vkback/src/lib.rs`) into cohesive modules with full `//!` / `///` rustdoc coverage.

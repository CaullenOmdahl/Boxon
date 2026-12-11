# Boxon Platform & Launcher Roadmap

Boxon is architected as a **Custom Software Runtime** and proving ground for homebrew development and testing on the **D3D12.X / unified-memory / RDNA2 shader framework** (Scarlett / GDK ABI). Its architecture cleanly separates core generic runtime subsystems (`apps/`, `crates/boxon-{core,pe,loader,hle,gpu,gpu-vk,pipeline,shader,formats}`, and `greenfield/`) from optional external profile and module extension hooks (`crates/boxon-game`), all fail-open when running standard D3D12.X or homebrew binaries.

---

## Architecture Boundary: Core Runtime vs. External Runtime Configuration

```mermaid
flowchart TB
    GUI["apps/boxon-gui (Developer Runtime & Workload Launcher)"] -->|"spawns workload process"| CLI["apps/boxon (CLI / Headless Runner)"]
    CLI --> Core["Core D3D12.X / Unified-Memory Runtime"]
    Core --> UMem["umem + boxon-pe + boxon-loader (PE64 / Unified VA / TLS)"]
    Core --> HLE["boxon-hle (XUser, XGameSave, XStorage, GameInput, Audio, DirectStorage)"]
    Core --> Shader["vkshader / boxon-shader (RDNA2 ISA & Xbox DXIL -> SPIR-V / PC DXIL)"]
    Core --> GPU["vkback / boxon-gpu-vk / boxon-gpu (D3D12.X Descriptors, Surfaces, Present)"]
    CLI -->|"matched by (title_id, pe_blake3)"| Profile["crates/boxon-game · Optional External Configuration"]
    Profile --> Hooks["Declarative Runtime Hooks & ConfigSchema"]
    Profile --> OverlaySchema["Optional Module Extension Tabs & Metadata Inspectors"]
```

### What Belongs in Each Layer
- **Core Runtime:** PE64 loading & Scarlett CPU instruction traps, unified CPU/GPU memory (`umem`), `d3d12_x` command/descriptor translation, RDNA2/DXIL shader compilation, GDK OS shims (`xgameruntime`), generic Tier 1/Tier 2 quality overlay (`~/.config/boxon/overlay.conf`), generic `XGameSave` storage, and Linux/Windows host integration.
- **Optional External Runtime Configuration (`crates/boxon-game`):** Declarative `TitleProfile` definitions loaded from external user configuration (`~/.local/share/boxon/profiles/` or `%LOCALAPPDATA%\Boxon\profiles\`), keyed by `(title_id, pe_blake3)`, providing structural site matchers, optional `ConfigSchema` module extension tabs, and pluggable metadata inspectors. Standard GDK and homebrew workloads boot cleanly on the generic runtime without any external profile.

---

## Milestone & Release Convention

Boxon's GitHub milestones follow a **capability-gated** scheme rather than a fixed countdown to `v1.0.0`:

- **`v0.x.0` (`v0.5.0`, `v0.6.0`, `v0.7.0`, `v0.8.0`, `v0.9.0`, `v0.10.0`, `v0.11.0`, …):** Focused incremental development and tuning waves, ordered **top-down by active critical path** so each wave peels the dominant ceiling before attacking masked work (`AGENTS.md` Rule 17):
  - **`v0.8.0`:** Tail-latency & console parity wave (VRS `#214`, quad sample mask fades `#215`, batched demotion migrations `#235`, CPU-only sparse-bind skip `#236`, `#228` audit/TLAS fix).
  - **`v0.9.0`:** GPU-wall wave (`28.5 ms/f`, 61.6% of Series X frame time) — host-to-GPU submission bubbles (`#258` `inter_cb_gap` + transfer-queue overlap) and hot compute shader SGPR spills (`#259` exec-mask guard re-derivation).
  - **`v0.10.0`:** CPU-ceiling & remaining streaming wave — GPU-driven descriptor scatter (`#209`, `8.5 ms/f`) and lazy/copy-only GPU sparse binding (`#260`).
  - **`v0.11.0`:** Visual, display, audio, and input fidelity wave — linear-light 2-plane UI (`#216`), HDR10 (`#217`), `XDsp` reverb (`#219`), Opus pitch-ramp (`#221`), and impulse triggers (`#222`).
- **`v1.0.0`:** Not a sequential version number after `v0.9.0` — it represents reaching a **100% playable state** (complete core Xbox Series X|S hardware, GDK, audio, input, and visual parity).
- **`v1.x`:** Post-1.0 enhancements beyond core Xbox Series X|S parity (e.g., closed-loop DRS governor, native Windows host Vulkan backend, Apple Silicon portability, XMP mods).

---

## Phased Roadmap

### Phase 1 — Clean Platform Separation & Metadata (`P2`)
1. **External Runtime Configuration & Module Extension Hooks (`#43` — *Implemented*):**
   - Isolate optional declarative `TitleProfile` metadata and `ConfigSchema` module extension tabs under `crates/boxon-game` keyed by `(title_id, pe_blake3)`.
   - Guarantee core `boxon-loader`, `vkback`, and `apps/boxon-gui` contain zero hardcoded target addresses or engine-specific schemas.
2. **`MicrosoftGame.config` Discovery & Multi-Year GDK Coverage (`#44` — *In Progress*):**
   - Parse `MicrosoftGame.config` automatically from unpacked workload directories (Title ID, SCID, display name, splash/logo assets, executables, console tier hints).
   - Expand `xgameruntime` COM `IID` / vtable coverage across `2020–2026` GDK SDK generations, plus offline stubs and structured missing-`IID` diagnostics for `XSAPI` / `Xbl*`, `Party`, `GameChat2`, and `XAccessibility`.
3. **Generic D3D12.X Benchmark Harness & Structured `XGameSave` Inspector (`#40` — *In Progress*):**
   - Scope benchmark runners (`apps/boxon-bench`) and telemetry logs by `(title_id, workload_key)` across D3D12.X and homebrew workloads, following [release-benchmark-policy.md](release-benchmark-policy.md).
   - Standardize structured `XGameSave` container inspection (`apps/boxon-save-tool`: `inspect-saves`, `import-save`) with pluggable per-`title_id` metadata formatter traits.

### Phase 2 — Direct Vulkan & Native Windows Parity (`P1` / `P2`)
1. **Direct Vulkan Linux Runtime (`BOXON_BACKEND=vulkan` — *Implemented*):**
   - Execute `D3D12.X` workloads directly through `umem` (`dma-buf` zero-copy unified memory), `vkshader` (RDNA2/DXIL → SPIR-V), `libvkback_unix.so`, and parallel `vkback` command/descriptor recording (`execpar` + `tape` + `SlotPrepPool` + `descjob`).
2. **D3D12 Parity & Heap Limits (`#31`, `#32`, `#33` — *Implemented*):**
   - Handle `>1,000,000` direct-indexed `ResourceDescriptorHeap` views and `>2,048` sampler heaps ([view-heap-limit.md](view-heap-limit.md)), backport `vkback` UI/descriptor/readback fixes to `crates/boxon-gpu`, and validate with synthetic PE test fixtures.
3. **Native Windows Vulkan Backend (`#30` — *Planned*):**
   - Support native `VirtualAlloc2` unified memory + `VK_EXT_external_memory_host` + in-process `vkback` bridge on Windows 10/11 (zero Wine/Proton required on Windows).

### Phase 3 — Developer Runtime & Workload Launcher GUI (`#42` — *In Progress*, `P3`)
1. **Launcher Shell (`apps/boxon-gui` — *In Progress*):**
   - Multi-title desktop GUI built with **Tauri 2** (Rust backend + web frontend) acting as a parent controller that spawns `boxon run` as an isolated child workload process for clean restarts, live log streaming, and GPU-fault recovery.
2. **Core Launcher Capabilities (*In Progress*):**
   - **Workload Library:** Scan user workload directories via `MicrosoftGame.config`, display Title ID / GDK generation / compatibility status / runtime stats, and trigger 1-click per-workload `boxon warm` shader pre-compilation.
   - **Global + Per-Workload Settings Inheritance (`boxon.toml` + `profiles/<title_id>.toml`):** Configure Backend (`Vulkan`/`D3D12`), Console Tier (`Series X`/`Series S`), Resolution, Render Scale, Upscaler, FPS Cap, Present Mode, AF/CAS, Streaming Budget, Display / Gamescope, `BOXON_XUID` (`#39`), and advanced developer overrides.
   - **Extensions & Hooks Tab:** Declarative toggle cards generated from optional external `TitleProfile` / `ConfigSchema` manifests.
   - **Universal `XGameSave` & Benchmark Tabs:** Container browser/backup/import/export and per-workload FPS / frame-time / VRAM / draw-count comparison charts.
3. **Single-Artifact Distribution (*Planned*):**
   - **Windows:** Single standalone `boxon.exe` (post-`#30`).
   - **Linux / SteamOS:** Self-contained AppImage / Flatpak bundling `boxon.exe` + `libvkback_unix.so` with automatic Proton/Wine runtime detection.

### Phase 4 — D3D12.X Hardware Breadth (`#45`, `P3`)
1. **Ray Tracing (`DXR 1.1` — *Software Lowering Implemented / Hardware Acceleration Planned*):**
   - Software RDNA2 BVH ray-tracing instruction lowering (`rt_enabled = true`) runs on Direct Vulkan (`vkback` + `vkshader`). Native hardware acceleration via `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` for `BuildRaytracingAccelerationStructure` / `image_bvh64_intersect_ray` is planned.
2. **Mesh Shaders, VRS & Sampler Feedback (*In Progress*):** Complete `vkshader` + `vkback` support for `DispatchMesh` (implemented), Variable Rate Shading, and sampler feedback tiers.
3. **Hardware Video & Audio Offload (*Planned*):** Implement `ID3D12VideoDecodeCommandList` (HEVC / VP9 / AV1) and hardware `XMA2` / Opus decoding paths.
4. **Virtual Package & Host VFS I/O (*Planned*):** Read-only virtual package/content mounting and `XPackageMount` host VFS directory mapping without redundant asset duplication.

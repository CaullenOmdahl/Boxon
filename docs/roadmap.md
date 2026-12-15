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

- **`v0.x.0` (`v0.5.0`–`v0.15.x`, …):** Focused incremental development and tuning waves, ordered **top-down by active critical path** so each wave peels the dominant ceiling before attacking masked work (`AGENTS.md` Rule 17):
  - **`v0.8.0`–`v0.11.0`:** Tail-latency & console parity (VRS `#214`, quad sample mask fades `#215`, submission overlap `#258`, exec-mask spills `#259`), linear-light 2-plane UI (`#216`), HDR10 (`#217`), `XDsp` reverb (`#219`), Opus pitch-ramp (`#221`), and impulse triggers (`#222`).
  - **`v0.12.0`–`v0.15.x`:** Native Slint **Pit Wall** unified Desktop/Leanback/Quick Menu shell (`#339`, `#405`), audio DSP `memtype=7` fix (`#310`), UMA/APU runtime fast-path (`#362`), and continuous `#228` shader/dispatch waterfall reductions (`REGIONS`, BVH box lowering, `flatbda`).
- **`v1.0.0`:** Capability-gated release representing a **100% playable, desktop-ready state** meeting every formal gate below.
- **`v1.x`:** Post-1.0 enhancements beyond core desktop parity (handheld/APU live sign-off, XMP mods `#229`, Apple Silicon `#230`, GPU descriptor scatter `#209`, non-SSE4a/locale peripheral matrix, hardware RT default).

---

## `v1.0.0` Release Gates

Every gate below must pass before tagging `v1.0.0` (in addition to [release-benchmark-policy.md](release-benchmark-policy.md) and `cargo xtask policy`):

| Gate | Requirement | Tracking |
|---|---|---|
| **1. Platforms & GPUs** | Full **Linux (AMD)** + **Native Windows (AMD Adrenalin & NVIDIA)** desktop dGPU parity live-verified on real hardware (`0` faults, clean swapchain present, working launcher & Quick Menu). *(Integrated APUs / Handhelds deferred to `v1.x`.)* | `#449` (`#70`, `#378`, `#339`) |
| **2. Performance Floor** *(reference rig: RX 6800 16 GB / 5900X)* | Console-parity 30 FPS lockable: **`Series X` (`4K @ 0.67×`, RT on) `>= 30 FPS` p50 & `>= 24 FPS` 1% low**; **`Series S` `>= 35 FPS` p50**; zero major streaming hitches; full `tools/bench-scenarios.sh` sweep + README update with no uninvestigated regression. | `#228`, `#233` |
| **3. Stability, Visual & Audio Soak** | **30–60 min** live soak across cutscenes, open world, driving, save/load, and mid-save Quick Menu Quit (`#397`); **`0` crashes, `0` GPUVM faults, `0` dropped lists, `0` unresolved targets, `0.0 s` warm PSO stalls, `texcheck_dirty = 0`**; `0` open P0/P1 visual/audio bugs; live **SDR + HDR10** visual sign-off. | `#449` (`#397`) |
| **4. First-Run UX & Distribution** | Zero-friction install: **`#373` one-click managed Wine/Proton runtime installer** on Linux (backed by a published `CaullenOmdahl/boxon-radv-runtime` versioned release + SHA-256 manifest), standalone Windows `boxon-gui.exe` + native `vkback`, working in-app auto-updater, verified portable Linux & Windows packages, and primary controller (**Xbox / DualSense**) live sign-off (`#284`, `#296`, `#394`). | `#373`, `#449` |
| **5. `v1.x` Boundary (Non-Blocking)** | Explicitly deferred out of `v1.0.0`: Handheld/APU live sign-off (`#362`, `#272`, Leanback), XMP mods (`#229`), Apple Silicon (`#230`), GPU descriptor scatter (`#209`), steady-state TLAS readback (`#270`, unless needed for Gate 2), shelved-masked queue (`#450`), non-SSE4a Intel (`#271`), AZERTY/QWERTZ (`#274`), and Switch Pro/IMU calibration (`#297`). | `v1.x` milestone, `#449`, `#450` |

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

### Phase 3 — Unified Pit Wall Launcher & Quick Menu (`#339`, `#405` — *Implemented*, `#373` — *In Progress*)
1. **Native Slint Shell (`apps/boxon-gui` + `crates/boxon-ui` — *Implemented*):**
   - Native Slint **Pit Wall** Desktop, 10-foot Leanback, and in-game Quick Menu (`OverlayShm`) shell acting as a parent controller that spawns `boxon` as an isolated child process (`ProcessSupervisor`) with clean restarts, live log streaming, and GPU-fault recovery.
2. **Core Launcher Capabilities (*Implemented*):**
   - **Workload Library:** Scan user workload directories via `MicrosoftGame.config` (with package artwork `#358`), display Title ID / status / measured FPS, and trigger 1-click per-workload shader pre-compilation.
   - **Global + Per-Workload Settings & Portable Presets:** Configure Console Tier (`Series X`/`Series S`), Resolution, Render Scale, Upscaler, FPS Cap, Present Mode, AF/Sharpen, Streaming Budget, Display / Gamescope, Dynamic Profile governor (`#211`), controller mapping/prompt styles, and measured Vulkan Auto-Tune.
   - **Universal `XGameSave` & Diagnostics:** Safe save backup/restore/import and opt-in telemetry / hardware diagnostics export.
3. **Zero-Friction Distribution (`#373` — *In Progress for `v1.0.0`*):**
   - **Linux:** One-click managed Wine/Proton runtime installer in `boxon-gui` backed by versioned `CaullenOmdahl/boxon-radv-runtime` releases, alongside portable tarballs, `.deb`/`.rpm`/Arch packages, and in-app auto-updates.
   - **Windows:** Standalone `boxon-gui.exe` + native `vkback` (`os_win.rs`, zero Wine/Proton required).

### Phase 4 — D3D12.X Hardware Breadth (`#45`, `P3`)
1. **Ray Tracing (`DXR 1.1` — *Software Lowering Implemented / Hardware Acceleration Planned*):**
   - Software RDNA2 BVH ray-tracing instruction lowering (`rt_enabled = true`) runs on Direct Vulkan (`vkback` + `vkshader`). Native hardware acceleration via `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` for `BuildRaytracingAccelerationStructure` / `image_bvh64_intersect_ray` is planned.
2. **Mesh Shaders, VRS & Sampler Feedback (*In Progress*):** Complete `vkshader` + `vkback` support for `DispatchMesh` (implemented), Variable Rate Shading, and sampler feedback tiers.
3. **Hardware Video & Audio Offload (*Planned*):** Implement `ID3D12VideoDecodeCommandList` (HEVC / VP9 / AV1) and hardware `XMA2` / Opus decoding paths.
4. **Virtual Package & Host VFS I/O (*Planned*):** Read-only virtual package/content mounting and `XPackageMount` host VFS directory mapping without redundant asset duplication.

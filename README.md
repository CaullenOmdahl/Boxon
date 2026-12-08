<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/hero-light.svg">
  <img alt="Boxon — Custom Software Runtime" src="brand/readme/hero-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="#benchmarks"><kbd>BENCHMARKS</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#architecture"><kbd>ARCHITECTURE</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#key-efficiency-gains"><kbd>EFFICIENCY</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#quick-start-linux--proton"><kbd>QUICK START</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="docs/roadmap.md"><kbd>ROADMAP</kbd></a>
</p>

**Boxon** is a clean-room **Custom Software Runtime** for the **D3D12.X / unified-memory / RDNA2 shader framework** (`vkback` + `umem`, and `vkd3d-proton` under Wine/Proton + Mesa RADV). It implements a PE64 loader, `umem` sparse `dma-buf` unified-memory allocator, GDK OS shims, `D3D12.X` command/descriptor translator, RDNA2/DXIL → SPIR-V compiler, and `vkback` Vulkan 1.3 backend without modifying user-supplied binaries.

> [!IMPORTANT]
> **Zero proprietary assets, keys, executables, downloads, or third-party artwork are included.** Supply your own homebrew workloads or user-owned D3D12.X binaries. Boxon is an independent open-source project and is not affiliated with or endorsed by any hardware manufacturer or software publisher.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Benchmarks

> **Reference Rig:** `CachyOS Linux` · Custom Wine + Mesa RADV · `AMD Radeon RX 6800 16 GB (RDNA2)` · `Ryzen 9 5900X` · `62 GiB RAM` · Direct Vulkan (`vkback` + `umem`)

| Preset | Mean | Median (p50) | p95 | p99 | 1% Low | VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bare** | **`12.5 FPS`** (`80.3 ms`) | **`17.8 FPS`** (`56.2 ms`) | `234.0 ms` | `337.4 ms` | **`2.47 FPS`** (`404.9 ms`) | `7.3 / 14.4 GB` |
| **Series S** | **`25.0 FPS`** (`40.1 ms`) | **`25.2 FPS`** (`39.6 ms`) | `47.5 ms` | `53.7 ms` | **`13.60 FPS`** (`73.5 ms`) | `8.4 / 14.2 GB` |
| **Series X** | **`16.5 FPS`** (`60.6 ms`) | **`16.5 FPS`** (`60.5 ms`) | `78.9 ms` | `86.3 ms` | **`9.95 FPS`** (`100.5 ms`) | `13.4 / 14.1 GB` |
| **Max** | **`15.8 FPS`** (`63.5 ms`) | **`15.8 FPS`** (`63.2 ms`) | `79.3 ms` | `93.5 ms` | **`10.19 FPS`** (`98.1 ms`) | `13.5 / 14.1 GB` |

`≤1.3 s` warm PSO cache · `≤0.1 s` shader stalls · `0` dropped lists

### Frame Time Breakdown (Series X)

```mermaid
xychart-beta
    title "Steady 60-Frame Budget (60.5 ms/f median)"
    x-axis ["GPU / Sync", "Descriptor Slots", "List Recording", "Texture Refills", "Present / Signal"]
    y-axis "ms per frame" 0 --> 30
    bar [26.9, 18.1, 10.3, 1.2, 4.0]
```

| Stage | ms / frame | Share | Subsystem |
| :--- | :--- | :--- | :--- |
| **GPU / Sync / Title** | **`26.9 ms`** | `44.5%` | RADV GPU execution & frame pacing |
| **Descriptor Slots** | **`18.1 ms`** | `29.9%` | `SlotPrepPool` prep, `commit`, `fast_serial` |
| **List Recording** | **`10.3 ms`** | `17.0%` | `execpar` Stage 1–3 list translation |
| **Texture Refills** | **`1.2 ms`** | `2.0%` | `TexWatch` write-watch + `refresh_dirty` |
| **Present / Signal / Other** | **`4.0 ms`** | `6.6%` | Swapchain blit, `vkQueuePresent`, `Signal` |

Overlapped off-thread work (outside `vkback-live` critical path): `liststage` `17.2 ms/f` · `descjob` `6.8 ms/f` · `tape` replay `3.2 ms/f`

### Benchmark Preset Standards

| Preset | Console | Output / `render_scale` | `rt_enabled` | `mip_drop` | `shadow_scale` | `streaming_budget_mb` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bare** | `series-s` | `1920×1080` @ `0.50×` | `false` | `2` | `half` | `1024` |
| **Series S** | `series-s` | `1920×1080` @ `1.00×` | `false` | `0` | `native` | `auto` |
| **Series X** | `series-x` | `3840×2160` @ `0.67×` | `true` | `0` | `native` | `auto` |
| **Max** | `series-x` | `3840×2160` @ `1.00×` | `true` | `0` | `native` | `auto` |

All presets run uncapped (`fps_limit = 0`) on Direct Vulkan (`vkback` + `umem`) with a warmed PSO cache. · See [docs/release-benchmark-policy.md](docs/release-benchmark-policy.md) for pre-release gate criteria.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Architecture

Boxon is organized around five core subsystems — a **PE64 loader**, **`umem` sparse `dma-buf` allocator**, **GDK OS shims**, **`D3D12.X` command/descriptor translator**, **RDNA2/DXIL → SPIR-V compiler**, and **`vkback` Vulkan 1.3 backend** — plus optional external configuration (`crates/boxon-game`) keyed fail-open by `(title_id, pe_blake3)`.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#14171f', 'primaryTextColor': '#f6f8fa', 'primaryBorderColor': '#5b6579', 'lineColor': '#f59e0b', 'secondaryColor': '#0b0d12', 'tertiaryColor': '#14171f' }}}%%
flowchart LR
    Runner["apps/boxon · CLI & Launcher"] --> Core["Core D3D12.X / Unified-Memory Runtime"]
    Core --> Loader["boxon-loader · boxon-pe · umem (PE64 / Sparse dma-buf VA)"]
    Core --> HLE["boxon-hle (XUser · XGameSave · XStorage · GameInput · Audio · DirectStorage)"]
    Core --> Shader["vkshader / boxon-shader (RDNA2 ISA & Xbox DXIL → SPIR-V / PC DXIL)"]
    Core --> GPU["vkback / boxon-gpu-vk / boxon-gpu (D3D12.X · >1M Bindless Heap · Present)"]
    Runner -. "optional (title_id, pe_blake3)" .-> Profile["crates/boxon-game · External Config & Extension Hooks"]
```

- **Deep Dives:** [docs/architecture.md](docs/architecture.md) · [docs/direct-vulkan-backend.md](docs/direct-vulkan-backend.md) · [docs/view-heap-limit.md](docs/view-heap-limit.md) · [docs/wave64-on-wave32.md](docs/wave64-on-wave32.md) · [docs/roadmap.md](docs/roadmap.md)

| Repository | Role | Highlights |
| :--- | :--- | :--- |
| [`CaullenOmdahl/Boxon`](https://github.com/CaullenOmdahl/Boxon) | Core HLE, `D3D12.X` & RDNA2 → Vulkan / DXIL | Direct Vulkan `vkback` + zero-copy `dma-buf` unified memory `umem` |
| [`CaullenOmdahl/boxon-radv-runtime`](https://github.com/CaullenOmdahl/boxon-radv-runtime) | Runtime builder | Reproducible `ntdll.so` / `vkd3d-proton` builds and patch exports |
| [`CaullenOmdahl/wine-cachyos-boxon-radv`](https://github.com/CaullenOmdahl/wine-cachyos-boxon-radv) | Custom Wine (`cachyos-11.0` base) | `vm_prot_stripes`, lockless `PAGEMAP_SCAN`, `VK_EXT_map_memory_placed` |
| [`CaullenOmdahl/vkd3d-proton-boxon-radv`](https://github.com/CaullenOmdahl/vkd3d-proton-boxon-radv) | Custom `vkd3d-proton` (`3.2.0` base) | `VK_KHR_map_memory2` + `VK_EXT_map_memory_placed` placed heap wiring |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Key Efficiency Gains

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#14171f', 'primaryTextColor': '#f6f8fa', 'primaryBorderColor': '#5b6579', 'lineColor': '#f59e0b', 'secondaryColor': '#0b0d12', 'tertiaryColor': '#14171f' }}}%%
flowchart LR
    Stream["Title D3D12.X Stream"] --> Slots["SlotPrepPool (12T)"]
    Stream --> Exec["execpar (Parallel List Translation)"]
    Slots --> Desc["descjob (4-Way Sharded Writes)"]
    Desc --> Heap["Bindless Descriptor Heap (>1M Slots)"]
    Exec --> Tape["tape (Parallel Vulkan Emission)"]
    Tape --> Submit["vkback-submit + FrameRing"]
    Umem["umem (Zero-Copy Sparse dma-buf)"] --> GPU["RADV GPU"]
    Shader["vkshader (Zero-Spill SPIR-V + 2 GiB PSO Cache)"] --> GPU
    Heap --> GPU
    Submit --> Present["Present (Triple-Buffered)"]
    GPU --> Present
```

- **Parallel Command-List & Tape Recording (`execpar` + `tape`):** Multi-threaded D3D12.X command-list translation and parallel Vulkan command-buffer emission off the renderer thread, with narrowed `SyncScopes` barriers and triple-buffered present rings.
- **Parallel Bindless Descriptor Resolution (`SlotPrepPool` + `descjob`):** 12-thread descriptor preparation across `>1M` bindless slots with 4-way sharded descriptor writes, key-only diffing, and zero-write null/stale-slot elision.
- **Zero-Copy Unified Memory (`umem`):** Sparse `dma-buf` VA allocation with outside-lock chunk creation, lock-free host range caching (`umem` lock contention reduced `795×`, `3,022 → 3.8 ms`), and ReBAR upload heaps.
- **RDNA2 / DXIL → SPIR-V Compiler (`vkshader`):** Wave-wide `v_readlane_b32` lowering with zero `kept_per_lane` spills, 2-bank ping-pong LDS, vectorized SMEM, and a `2 GiB`-capped `VkPipelineCache` (`<0.5 s` warm load, `0.0 s` shader stalls).
- **VRAM-Aware Residency & Async Streaming:** Lifetime-split arena pools with hysteresis, GPU detile compute passes with batched dirty-texture refills, and optional async compute/transfer queue offload (`VKB_ASYNC_QUEUES`).
- **Custom Wine / Proton Stack:** 128-way `vm_prot_stripes`, lockless `PAGEMAP_SCAN`, and native `VK_EXT_map_memory_placed` support.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Quick Start (Linux + Proton)

> [!NOTE]
> **Requirements:** Linux `x86_64`, Rust toolchain (`rust-toolchain.toml`), `cargo-xwin`, a Vulkan 1.3+ GPU with Shader Model 6.6 & mesh shaders (Mesa RADV / AMD RX 6800), and Proton (`vkd3d-proton` for the `d3d12` backend).

```bash
# 1. Cross-compile the Windows MSVC binary from Linux
cargo xwin build --release --target x86_64-pc-windows-msvc -p boxon

# 2. Copy boxon.example.toml -> boxon.toml (git-ignored) and run
BOXON_BACKEND=vulkan boxon.exe run <path/to/target.exe> --execute --console series-x
```

- **Backend Selection:** `BOXON_BACKEND=vulkan` (default direct path) or `BOXON_BACKEND=d3d12` (`vkd3d-proton` oracle path with `WINEDLLOVERRIDES="d3d12,d3d12core,dxgi,d3dcompiler_47=n"` and ambient RT fallback).
- **GPU Selection:** `BOXON_GPU=pci:0000:03:00.0` or `[gpu] device` in `boxon.toml`; run `boxon config` to inspect detected GPUs ([docs/gpu-selection.md](docs/gpu-selection.md)).
- **Controls & Overlay:** XInput / DualSense controllers, keyboard fallback (`WASD`/`IJKL`, `Enter`/`O`, `Alt+Enter`/`F11` fullscreen), and **`F10` / 250 ms `View + Menu` hold** (or `boxon-gui`) for frame limiter, resolution/shadow scale, `rt_enabled`, and VRAM presets.

## Attribution & License

**Boxon** is an independent clean-room project adapted from upstream **D3D12.X** and **direct-Vulkan / unified-memory** `GPL-3.0-or-later` work, with selected upstream PR and contributor fork fixes. See [CREDITS.md](CREDITS.md) for full attribution and [LICENSE](LICENSE) for license terms (`GPL-3.0-or-later`).

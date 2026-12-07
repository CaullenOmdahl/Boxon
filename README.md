<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/hero-light.svg">
  <img alt="Boxon — Custom Software Runtime" src="brand/readme/hero-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="#telemetry"><kbd>TELEMETRY</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#platform-architecture"><kbd>ARCHITECTURE</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#the-boxon-runtime-stack"><kbd>RUNTIME STACK</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#key-optimization-milestones"><kbd>MILESTONES</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#quick-start-linux--proton"><kbd>QUICK START</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="docs/roadmap.md"><kbd>ROADMAP</kbd></a>
</p>

**Boxon** is a clean-room **Custom Software Runtime** and proving ground for homebrew development and testing on the **D3D12.X / unified-memory / RDNA2 shader framework** (`vkback` + `umem`, and `vkd3d-proton` under Wine/Proton + Mesa RADV). It implements a PE64 loader, `umem` sparse `dma-buf` unified-memory allocator, GDK OS shims, `D3D12.X` command/descriptor translator, RDNA2/DXIL → SPIR-V compiler, and `vkback` Vulkan 1.3 backend so custom software and D3D12.X target binaries run natively without modifying user-supplied files.

> [!IMPORTANT]
> **Zero proprietary assets, keys, executables, downloads, or third-party artwork are included.** Supply your own homebrew test workloads or user-owned D3D12.X target binaries. Boxon is an independent open-source project and is not affiliated with or endorsed by any hardware manufacturer or software publisher.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

<a id="telemetry"></a>
<!-- BOXON:BENCH:START -->
<!-- boxon_best_fps=47.1 best_label=vkback-bindless -->
## Telemetry Pit Wall (`2026-12-02`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/pitwall-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/pitwall-light.svg">
  <img alt="Boxon Split Telemetry Pit Wall — Direct Vulkan vs D3D12" src="brand/readme/pitwall-dark.svg" width="100%">
</picture>

<br>

> **Reference Rig:** `CachyOS Linux (7.3.6)` · Custom Wine + Mesa RADV · `AMD Radeon RX 6800 16 GB (RDNA2)` · `Ryzen 9 5900X` · `62 GiB RAM` · `1920×1080` (`Series S + TAA`) & `2560×1440` (`Series X`)

| GPU Rendering Workload | Direct Vulkan (`vkback` + `umem`, RT ON) | D3D12 (`vkd3d-proton`, RT OFF) |
| :--- | :--- | :--- |
| **High-Density Skinned Geometry & Bindless Pass (`>4k draws/frame`, `1080p TAA`)** | **`47.1 fps`** med (**`51.3–52.4 fps`** tail, `0` faults) — **`2.0×`** over D3D12 | Up to **`22.9 fps`** (`43.6 ms/f`) |
| **Heavy Compute + Software BVH Ray Tracing (`1080p TAA`, RT ON vs. RT OFF)** | **`~38.0 fps`** steady mean (`26.3 ms/f`, `35.8–38.6 fps`, `0` drops, `0` GPUVM faults) | **`38.1 fps`** peak (`26.2 ms/f` ref · `34.6 fps` med `1:1`) |
| **Heavy Compute + Software BVH (`1440p` Series X `2/3` upscaled)** | **`32.4 fps`** steady mean (**`33.6 fps`** peak, `10.7 / 14.4 GB` VRAM) | `—` |
| **Heavy Compute + Software BVH (`1440p` Series X `1.0×` native)** | **`25.4 fps`** steady mean (**`26.0 fps`** peak, `11.3 / 14.4 GB` VRAM) | `—` |
| **Async Streaming & Heavy Shader-Switch Stress (`1080p TAA`)** | **`31.8–36.7 fps`** Tier B parallel (`0` faults) — **`2.4×`** over D3D12 | **`12.4 fps`** med (ref) · **`19.4 fps`** med (`1:1`) |
| **Validation, Descriptors & PSO Cache** | **`0`** GPUVM faults · **`0`** `rule32` (`VKB_STRICT=1`) · `<0.5 s` warm PSO cache · `0.0 s` stalls · `>1M` bindless descriptor heap | **`0`** GPUVM faults (`~262` dropped draws/f) |
| **Memory Footprint (`dma-buf` unified memory)** | `9.4–9.6 GB` VRAM (`1080p`) · `10.7 GB` (`1440p` up) · `11.3 GB` (`1440p` nat) | `~5.6 GiB` commit (`~10.9 GiB` private, `~19.9 GiB` mapped) |

### 1:1 Direct Vulkan vs. D3D12 Workload Matrix

All runs use the warmed Release binary (`--series-s-taa` at `1920×1080` or `--series-x` at `2560×1440`). Direct Vulkan runs full software BVH ray tracing (**RT ON**, `UMEM_LAZY_UNBIND=0`) with Tier B parallel `execpar`, 3-slot `FrameRing`, symmetric `SyncScopes` barriers, selective root-UAV indirect prologues, lock-free `HostCache` + outside-lock `umem` allocation, 4-way sharded `descjob` with `[VIEW_TAG, i, gen]` key-only sync diffing, Wine Unix `.so` auto-discovery, `A8_UNORM_KHR` UI alpha masks, XOR-swizzled UAV readback, zero-`kept_per_lane` RDNA2/DXIL → SPIR-V lowering, `F10` / `View+Menu` Quality Overlay, and a `2 GiB`-capped `VkPipelineCache` (`<0.5 s` warm, `0.0 s` stalls). D3D12 runs use the constant ambient fallback (**RT OFF**).

| Workload | Backend | Settled Med / Mean | Peak | Range / Tail | Frame Time (`Prep` / `GPU` / `Copy`) | Faults |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Heavy Compute + SW BVH (`1080p` TAA)** | **Direct Vulkan** (`RT ON`) | **`38.0 fps`** mean | **`38.1 fps`** | `35.8–38.6 fps` steady | `26.3 ms` (`~17.5–19.2` / `~24` / `0.0`) | `0` |
| **Heavy Compute + SW BVH (`1440p` Series X `2/3`)** | **Direct Vulkan** (`RT ON`) | **`32.4 fps`** mean | **`33.6 fps`** | `31.6–33.6 fps` steady | `30.9 ms` (`17.5` / `37.9` serial / `0.0`) | `0` |
| **Heavy Compute + SW BVH (`1440p` Series X `1.0×`)** | **Direct Vulkan** (`RT ON`) | **`25.4 fps`** mean | **`26.0 fps`** | `25.0–26.0 fps` steady | `39.4 ms` (`15.1` / `40.3` serial / `0.0`) | `0` |
| **Heavy Compute (`1080p`, `~4,540` draws/f)** | **D3D12** (`RT OFF`) | **`34.6 fps`** med | **`36.6 fps`** | `27.9 fps` min (`38.8 ms` `p99`) | `28.9 ms` (`22.6` / `—` / `1.9`) | `0` |
| **Heavy Compute (`1080p` Ref, `>4k` draws/f)** | **D3D12** (Ref, `RT OFF`) | **`34.5 fps`** med | **`38.1 fps`** | `27.6 fps` `p99` (`36.2 ms`) | `26.2 ms` (`20.0` / `—` / `1.8`) | `0` |
| **Skinned Geometry & Bindless Pass (`>4k` draws/f, `1080p` TAA)** | **Direct Vulkan** (`RT ON`) | **`47.1 fps`** med | **`60.0 fps`** | `52.4 fps` host / `51.3` vk tail | `~19.0 ms` (`12.8` / `19.0` / `0.0`) | `0` |
| **Async Streaming & Shader-Switch Stress (`1080p` TAA)** | **Direct Vulkan** (`RT ON`) | **`31.8–36.7 fps`** | **`36.7 fps`** | `16.7–17.1 ms` prep (`30.3` prev) | `~29.4 ms` (`16.7` / `~29` / `0.0`) | `0` |
| **Async Streaming & Shader-Switch Stress (cold→warm)** | **D3D12** (`RT OFF`) | **`19.4 fps`** med | **`23.4 fps`** | `12.4 fps` (Ref med) | `51.6 ms` (`27.9–42.8` / `—`) | `0` |

<details>
<summary><b>Historical D3D12 reference workload loops</b></summary>

| Loop | Peak FPS | Frame Time | CPU Prep | Proton / Sync | GPU (RADV) | Faults |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Loop 6** | **`29.6 fps`** | `33.8 ms` | `25.1 ms` | `6.0 ms` | `0.0 ms` | `0` |
| **Loop 5** | **`36.4 fps`** | `27.5 ms` | `20.7 ms` | `5.1 ms` | `0.0 ms` | `0` |
| **Loop 4** | **`37.9 fps`** | `26.4 ms` | `21.0 ms` | `3.6 ms` | `0.0 ms` | `0` |
| **Loop 3** | **`37.5 fps`** | `26.6 ms` | `18.8 ms` | `5.9 ms` | `0.0 ms` | `0` |
| **Loop 2** | **`28.4 fps`** | `35.2 ms` | `23.3 ms` | `9.9 ms` | `0.0 ms` | `0` |
| **Loop 1** | **`31.3 fps`** | `32.0 ms` | `21.5 ms` | `8.7 ms` | `0.0 ms` | `0` |

</details>
<!-- BOXON:BENCH:END -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Platform Architecture

Boxon is organized cleanly around five core subsystems — a **PE64 loader**, **`umem` sparse `dma-buf` allocator**, **`D3D12.X` command/descriptor translator**, **RDNA2/DXIL → SPIR-V compiler**, and **`vkback` Vulkan 1.3 backend** — plus GDK OS shims (`boxon-hle`) and optional external runtime configuration (`crates/boxon-game`) keyed fail-open by `(title_id, pe_blake3)`.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#14171f', 'primaryTextColor': '#f6f8fa', 'primaryBorderColor': '#5b6579', 'lineColor': '#f59e0b', 'secondaryColor': '#0b0d12', 'tertiaryColor': '#14171f' }}}%%
flowchart LR
    Runner["apps/boxon · CLI & Developer Launcher (#42)"] --> Core["Core D3D12.X / Unified-Memory Runtime"]
    Core --> Loader["boxon-loader · boxon-pe · umem (PE64 / Sparse dma-buf VA)"]
    Core --> HLE["boxon-hle (XUser · XGameSave · XStorage · GameInput · Audio · DirectStorage)"]
    Core --> Shader["vkshader / boxon-shader (RDNA2 ISA & Xbox DXIL → SPIR-V / PC DXIL)"]
    Core --> GPU["vkback / boxon-gpu-vk / boxon-gpu (D3D12.X · >1M Bindless Heap · Present)"]
    Runner -. "optional (title_id, pe_blake3)" .-> Profile["crates/boxon-game · External Config & Extension Hooks"]
```

- **Architecture & Deep Dives:** [docs/architecture.md](docs/architecture.md) · [docs/direct-vulkan-backend.md](docs/direct-vulkan-backend.md) · [docs/view-heap-limit.md](docs/view-heap-limit.md) · [docs/wave64-on-wave32.md](docs/wave64-on-wave32.md)
- **Platform Roadmap & Design System:** [docs/roadmap.md](docs/roadmap.md) (launcher GUI `#42`, Windows Vulkan parity `#30`–`#33`, GDK matrix `#44`, hardware breadth `#45`) · [brand/README.md](brand/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## The Boxon Runtime Stack

| Repository | Role | Highlights |
| :--- | :--- | :--- |
| [`CaullenOmdahl/Boxon`](https://github.com/CaullenOmdahl/Boxon) | Core HLE, `D3D12.X` & RDNA2→Vulkan / DXIL | Direct Vulkan `vkback` + zero-copy `dma-buf` unified memory `umem`, ReBAR upload heap, relay batching, and placed-memory Vulkan layer support |
| [`CaullenOmdahl/boxon-radv-runtime`](https://github.com/CaullenOmdahl/boxon-radv-runtime) | Runtime builder & A/B harness | Reproducible `ntdll.so` / `vkd3d-proton` builds, patch exports, and `flock`-serialized A/B benchmarking |
| [`CaullenOmdahl/wine-cachyos-boxon-radv`](https://github.com/CaullenOmdahl/wine-cachyos-boxon-radv) | Custom Wine (`cachyos-11.0` base) | 128-way 2 MiB `vm_prot_stripes`, lockless `PAGEMAP_SCAN`, AVX2 `vm_tree_state` queries, native `VK_EXT_map_memory_placed` |
| [`CaullenOmdahl/vkd3d-proton-boxon-radv`](https://github.com/CaullenOmdahl/vkd3d-proton-boxon-radv) | Custom `vkd3d-proton` (`3.2.0` base) | `VK_KHR_map_memory2` + `VK_EXT_map_memory_placed` wiring for zero-copy placed heap placement |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Key Optimization Milestones

| Milestone | Highlight | Measured Workload Result | Ref |
| :--- | :--- | :--- | :--- |
| **Vulkan Residency, Streaming, Pacing & Shader Wave (`#58`–`#90`)** | Runtime `VK_EXT_graphics_pipeline_library` fast-linking & selective async PSOs, lifetime-split `(mem_type, is_target)` VRAM-scaled arena pools & budget hysteresis, parallel `slot_reads` + `CopyTextureRegion` + narrowed `slots` fallbacks, dedicated async `VK_QUEUE_TRANSFER` (SDMA) / `VK_QUEUE_COMPUTE` queue handoff, `umem` coalesced `mmap`/`map_none` + `unview_batch` (`UMEM_LAZY_UNBIND_MS=250`), 2-bank ping-pong LDS & vectorized SMEM + `TextureCubeArray`/`d16` integer-view fixes in `vkshader`, XOR RT/depth skip & `TexWatch` next-frame dirty coalescing, `VK_KHR_present_wait` scanout pacing + hybrid sleep+spin `FramePacer`, `VKB_ULTRAWIDE` / `VKB_HDR10`, F10 & `boxon-gui` quality/Low-VRAM preset controls, and `boxon-bench` scripted routes | Unit, policy & shader suites green across `vkback` / `umem` / `boxon-vkshader` / `boxon-gui` (queued for live pre-release validation) | `#58–#90` |
| **Wine `.so` Discovery, Key-Diffing & Determinism (`#34`–`#38`)** | `resolve_unix_so` (`Z:`/`HOME` normalization), tail-byte `[12..32]` skip on `[VIEW_TAG, i, gen]` slots, overlapping `memmove` & self-copy suppression, deterministic `sparse_mode`, clean async dispatch | **`1.5–1.9`** missed view records/f (from `~190`, **`-99%`**) · **`0`** self-copy noise · `umem` sparse tests clean | `S34–S38` |
| **Root-UAV Split, Sharded Stores, `2 GiB` Cache & Hygiene (`#24`–`#29`)** | Split `vkback/src/lib.rs`, `SlotCache`/`SENT` canonicalization, `2 GiB` `VkPipelineCache` + `vk-store gc`, decoupled `Arena` holds, selective indirect split, full descriptor store coverage | **`36.7 fps`** (`26.4 ms` GPU) · **`<0.5 s` warm PSO cache** (`0.0 s` stalls) · **`0`** `VKB_STRICT=1` errors | `S24–S29` |
| **Multi-Span `exact_copy_due` & Full-Store Warm (`#20`, `#22`)** | Sparse 64 KiB `umem` spans (`exact_copy_spans`), `vk-store warm` full-corpus pre-translation, proactive `warm_title_created`, scaled `VKB_TRANSLATE_THREADS` (`<= 8`) | **`0` `kept_per_lane` regressions** · **`~38.0 fps`** steady mean | `S20, S22` |
| **Static Hook Tables & Pre-Patched DLLs (`#21`)** | `static` site registries + `site_matches_expected_or_patched` for cached image DLLs | All hook sites validated (`0` warnings) | `S21` |
| **`port_descriptors` WARN Throttle & `RtlMoveMemory` (`#19`)** | Global `MISSED_ALL` throttling, `RtlCopyMemory`/`RtlMoveMemory` hooks, compute stream isolation | Warnings **`6,900 → 39`** (**`-99.4%`**) | `S19` |
| **XOR-Tiled UAV Readback (`#18`)** | `SW_64KB_R_X` `R32`/`R32G32` UAV writeback + post-reset `slot_read_hooks` | **`34`** live UAV texbacks · `0` stale readbacks | `S18` |
| **In-Runtime Quality Overlay (`#17`) & `A8_UNORM` UI (`#16`)** | `F10` / `View + Menu` 3-tier overlay (`overlay.conf` + atomic external config target) + native `A8_UNORM_KHR` | Live tuning + alpha-masked overlay UI (`0` `rule32` errors) | `S16–S17` |
| **Zero-`kept_per_lane` Compute & Lock-Free `umem` (`#12`–`#15`)** | `v_readlane_b32` wave-wide lowering, outside-lock `make_chunk`, batched setup barriers, 4-way sharded `descjob` | **`0`** `kept_per_lane` · **`0`** `rule32` hits | `S12–S15` |
| **Tier B Parallel Lists, `FrameRing`, `HostCache` & Barriers (`#4`–`#11`)** | 4-thread `execpar`, triple-buffered `PresentSlot`, `SyncScopes` narrowing, `host_range` cache, `pool_window` stripes | **`< 18 ms/f`** CPU prep · `umem` lock **`3,022 → 3.8 ms`** (`795×`) · `1:1` presents | `S4–S11` |

<details>
<summary><b>Early D3D12 foundation milestones &amp; runtime environment flags</b></summary>

| Milestone | Highlight | Measured Workload Result | Ref |
| :--- | :--- | :--- | :--- |
| **Relay Stages & CPU Prep** | Loop 226 relay submission stages, `card_awake`, single-submit batching & CPU prep reductions | **`16.4 fps`** (`0` faults) | `HEAD` |
| **Wait-Free `ShapeArena` & Sharded Kept Slots** | Segmented wait-free `ShapeArena`, word-hash `ViewHash`/`ShapeKey`, and sharded `KeptPiece` | **`7.60 fps`** med (`131.2 ms/f`, `0` faults) | `Phase A` |
| **Lock-Free Watch Bitmap & Batch Release** | Lock-free `PUBLISHED` 64 KiB block bitmap + batched `release_dynamic_batch` (`watches -73.3%`) | **`7.45 fps`** med (`134.4 ms/f`, `0` faults) | `Phase A` |
| **Lock Contention Reduction** | Per-pipeline wait `Condvar`, skip `RETIRED` lock when slot keeps same resource | **`7.40 fps`** med (`-12.2 ms / +8.27%`, `0` faults) | `Phase A` |
| **Pure `--release` Baseline** | `--release` (`lto=thin`) verified on `proton-patched` | **`6.70 fps`** (`150.0 ms/f`, `0` faults) | `Baseline` |
| **WC Copy-Back Bypass & Placed L0 VRAM** | `BOXON_WC_NO_BACK=1` (`23.5 → 1.7 ms/f`) + placed-memory Vulkan layer + ReBAR `GPU_UPLOAD` | **`7.0–7.2 fps`** (`0` faults) | `Phase A` |
| **Custom Proton Runtime** | `ntdll` `vm_prot_stripes` + lockless `PAGEMAP_SCAN` (`prot lock` `>6×` faster) | **`+6–10%`** A/B uplift (`copies -33%`, `watches -38%`) | [`boxon-radv-runtime`](https://github.com/CaullenOmdahl/boxon-radv-runtime) |

- **Proton (`vkd3d-proton` + Mesa RADV) fixes:** Page-aligned `vkMapMemory` view offsets, batched `UpdateTileMappings`, null-blob `ID3D12PipelineLibrary`, Wine stack unwind guards, `LoaderLock` unwind `Drop` guard, and remap/guard/descriptor fixes eliminating `0x887A0005` GPUVM faults.
- **Memory & copy-back flags:** `BOXON_PORT_PLACED=1`, `BOXON_WC_NO_BACK=1`, `BOXON_GPU_UPLOAD` (default on), `BOXON_COPY_BACK_BESIDE` (default on), `BOXON_INDIRECT_REST=0`, `BOXON_COLD_SKIP=1`, `BOXON_CCD=1`, `BOXON_CARD_FETCH_INFLIGHT=1`, `BOXON_HEAP_WORKER=1`.
- **Shader correctness:** `ForceEarlyDepthStencil`, console DXGI formats 189–191, `R9G9B9E5` mapping, directed `f16` rounding, `d16_channels` nearest-even rounding, and 16-bit typed buffer view preservation (`268/268` shader tests passing).

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Quick Start (Linux + Proton)

> [!NOTE]
> **Requirements:** Linux `x86_64`, Rust toolchain (`rust-toolchain.toml`), `cargo-xwin`, a Vulkan 1.3+ GPU with Shader Model 6.6 & mesh shaders (tested on Mesa RADV), and Proton (`vkd3d-proton` for the `d3d12` backend).

```bash
# 1. Install asset-policy commit hook and run host tests (no target binaries required)
cargo xtask install-hooks
cargo test --workspace

# 2. Cross-compile the Windows MSVC binary from Linux
cargo xwin build --release --target x86_64-pc-windows-msvc -p boxon
# Or with diagnostics telemetry:
cargo xwin build --profile diag --target x86_64-pc-windows-msvc -p boxon --features diagnostics
```

Copy [`boxon.example.toml`](boxon.example.toml) to `boxon.toml` (git-ignored) and configure external binary/cache paths outside the repository. Runtime overrides use `BOXON_*` environment variables:

```bash
BOXON_BACKEND=vulkan boxon.exe run <path/to/target.exe> --execute --console series-x
```

- **Backend Selection:** `BOXON_BACKEND=vulkan` (default fast path) or `BOXON_BACKEND=d3d12` (`vkd3d-proton` oracle path with `WINEDLLOVERRIDES="d3d12,d3d12core,dxgi,d3dcompiler_47=n"` and external `VKD3D_SHADER_CACHE_PATH`).
- **GPU Selection (`vulkan` path):** `BOXON_GPU=pci:0000:03:00.0` or `[gpu] device` in `boxon.toml` picks the GPU by PCI address, device UUID or name; by default the first discrete GPU able to run the engine, else an integrated one. `boxon config` lists the GPUs and the choice ([docs/gpu-selection.md](docs/gpu-selection.md)).
- **Input, Presentation & Overlay:** XInput controllers, DualSense / DualSense Edge (USB or Bluetooth HID), keyboard fallback (`WASD`/`IJKL` sticks, arrows D-pad, `Enter`/`O` A/B, `Backspace`/`X`/`Y` face buttons, `Q`/`E`/`Z`/`C` shoulders/triggers, `Esc`/`Tab` Menu/View), **`Alt+Enter` / `F11`** for borderless fullscreen, **`VKB_ULTRAWIDE=1`** / **`VKB_HDR10=1`** presentation toggles, **`VKB_PRESENT_WAIT`** scanout pacing, **`VKB_ASYNC_QUEUES`** compute/transfer offload, and **`F10` / 250 ms `View + Menu` hold** (plus `boxon-gui` Launcher settings) for the Quality Overlay (`48 FPS` limiter, `mip_drop`, `streaming_budget_mb`, `shadow_scale`, `rt_enabled`, and `"Low-VRAM (<=6 GB)"` preset).
- **CLI Utilities:** `inspect`, `census`, `translate`, `warm`, `config` (details in [docs/architecture.md](docs/architecture.md) and [docs/direct-vulkan-backend.md](docs/direct-vulkan-backend.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/divider-light.svg">
  <img alt="" src="brand/readme/divider-dark.svg" width="100%">
</picture>

## Known Limitations

- Ray-traced indirect lighting uses a constant ambient fallback on D3D12 (software BVH traversal is active on Direct Vulkan).
- Tested primarily on `AMD Radeon RX 6800` under Linux Proton + Mesa RADV; untested on NVIDIA or Intel GPUs.
- Long-duration multi-hour soak runs and broader multi-target GDK SDK coverage (`#44`, `#45`) are tracked on the [roadmap](docs/roadmap.md).

## Attribution, Credits & License

**Boxon** is an independent clean-room Custom Software Runtime and Vulkan/RADV stack whose architecture diverges substantially from upstream `GPL-3.0-or-later` D3D12.X trees (direct Vulkan `vkback` backend, `dma-buf` unified memory `umem`, lock-free descriptor/memory caches, and Linux Proton tooling). See [CREDITS.md](CREDITS.md) and [brand/README.md](brand/README.md) for full attribution and visual brand rules.

- Derived from the upstream **D3D12.X runtime project** (`GPL-3.0-or-later`; clean-room orphan repository root).
- Direct Vulkan renderer (`greenfield/vkback`), unified memory (`greenfield/umem`), and unixlib bridge adapted from upstream **direct-Vulkan / unified-memory** `GPL-3.0-or-later` work.
- Includes selected fixes referenced from upstream PRs and upstream contributor forks.
- Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).

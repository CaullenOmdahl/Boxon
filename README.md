<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="brand/readme/hero-light.svg">
  <img alt="Boxon — Custom Software Runtime" src="brand/readme/hero-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="#benchmarks"><kbd>BENCHMARKS</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#architecture"><kbd>ARCHITECTURE</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#key-efficiency-gains"><kbd>EFFICIENCY</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="#quick-start-linux--wineproton"><kbd>QUICK START</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="CONTRIBUTING.md"><kbd>CONTRIBUTING</kbd></a>&nbsp;&nbsp;·&nbsp;
  <a href="docs/roadmap.md"><kbd>ROADMAP</kbd></a>
</p>

**Boxon** is a clean-room **Custom Software Runtime** for the **D3D12.X / unified-memory / RDNA2 shader framework** (`vkback` + `umem` under Wine/Proton + Mesa RADV). It implements a PE64 loader, `umem` sparse `dma-buf` unified-memory allocator, GDK OS shims, `D3D12.X` command/descriptor translator, RDNA2/DXIL → SPIR-V compiler, and `vkback` Vulkan 1.3 backend without modifying user-supplied binaries.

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
| **Bare** | **`31.2 FPS`** (`32.1 ms`) | **`31.4 FPS`** (`31.8 ms`) | `38.3 ms` | `42.0 ms` | **`22.1 FPS`** (`45.2 ms`) | `6.8 / 14.2 GB` |
| **Series S** | **`29.4 FPS`** (`34.0 ms`) | **`29.4 FPS`** (`34.0 ms`) | `40.3 ms` | `43.7 ms` | **`21.7 FPS`** (`46.1 ms`) | `7.8 / 14.2 GB` |
| **Series X** | **`23.4 FPS`** (`42.7 ms`) | **`23.5 FPS`** (`42.6 ms`) | `47.3 ms` | `49.4 ms` | **`19.2 FPS`** (`52.1 ms`) | `11.1 / 14.2 GB` |
| **Max** | **`23.5 FPS`** (`42.6 ms`) | **`23.5 FPS`** (`42.6 ms`) | `47.5 ms` | `49.1 ms` | **`19.8 FPS`** (`50.5 ms`) | `10.7 / 14.2 GB` |

`0.0 s` warm shader stalls · `0` GPUVM faults · `0` dropped lists

### Frame Time Breakdown (Series X)

```mermaid
xychart-beta
    title "Steady 60-Frame Budget (42.1 ms/f median)"
    x-axis ["Descriptor Slots", "GPU / Sync", "List Recording", "Texture Refills", "Present / Signal"]
    y-axis "ms per frame" 0 --> 30
    bar [8.8, 24.2, 5.2, 1.4, 2.5]
```

| Stage | ms / frame | Share | Subsystem |
| :--- | :--- | :--- | :--- |
| **GPU / Sync / Title** | **`24.2 ms`** | `57.5%` | RADV GPU execution & frame pacing |
| **Descriptor Slots** | **`8.8 ms`** | `20.9%` | `SlotPrepPool` prep, `commit`, `fast_parallel` |
| **List Recording** | **`5.2 ms`** | `12.4%` | `execpar` Stage 1–3 list translation |
| **Present / Signal / Other** | **`2.5 ms`** | `5.9%` | Swapchain blit, `vkQueuePresent`, `Signal`, submit |
| **Texture Refills** | **`1.4 ms`** | `3.3%` | `TexWatch` write-watch + `refresh_dirty` |

Overlapped off-thread work (outside `vkback-live` critical path): `liststage` `8.3 ms/f` · `descjob` `6.4 ms/f` · `tape` replay `1.9 ms/f`

### Benchmark Preset Standards

| Preset | Console | Output / `render_scale` | `rt_enabled` | `mip_drop` | `shadow_scale` | `streaming_budget_mb` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Bare** | `series-s` | `1920×1080` @ `0.50×` | `false` | `2` | `half` | `1024` |
| **Series S** | `series-s` | `1920×1080` @ `0.67×` | `true` | `0` | `native` | `auto` |
| **Series X** | `series-x` | `3840×2160` @ `0.67×` | `true` | `0` | `native` | `auto` |
| **Max** | `series-x` | `3840×2160` @ `1.00×` | `true` | `0` | `native` | `auto` |

`streaming_budget_mb = auto` is sized from the card's real VRAM heap at launch (an idle-texture pool floor of `1800 MiB` below `6200 MiB`, `2048 MiB` above; no change on 12 GiB and larger cards); a number overrides it. See [docs/release-benchmark-policy.md](docs/release-benchmark-policy.md#streaming_budget_mb--auto-272). Title ray tracing (`rt_enabled`) is on in every preset except Bare, and runs through software BVH traversal by default; hardware ray query / RTAS is opt-in with `BOXON_HW_RT=1` (default `0` since v0.9.0, see `greenfield/vkback/README.md`). All presets run uncapped (`fps_limit = 0`) on Direct Vulkan (`vkback` + `umem`) with a warmed PSO cache. All presets run Variable Rate Shading `native` (`vrs_mode = native`, `VKB_VRS_MODE`); `off` (force 1x1) is a Custom-profile choice for A/B only. · See [docs/release-benchmark-policy.md](docs/release-benchmark-policy.md) for pre-release gate criteria.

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
| [`CaullenOmdahl/boxon-radv-runtime`](https://github.com/CaullenOmdahl/boxon-radv-runtime) | Runtime builder | Reproducible custom Wine `ntdll.so` builds and patch exports |
| [`CaullenOmdahl/wine-cachyos-boxon-radv`](https://github.com/CaullenOmdahl/wine-cachyos-boxon-radv) | Custom Wine (`cachyos-11.0` base) | `vm_prot_stripes`, lockless `PAGEMAP_SCAN`, `VK_EXT_map_memory_placed` |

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

## Quick Start (Linux + Wine/Proton)

> [!NOTE]
> **Requirements:** Linux `x86_64` (glibc 2.35+: Ubuntu 22.04+, Debian 12+, Fedora 40+, Arch / CachyOS) and an **AMD RDNA2 or newer GPU on Mesa RADV** (Vulkan 1.3, Shader Model 6.6, mesh shaders). That is the only Linux GPU configuration Boxon is built and tested on. NVIDIA and Intel GPUs are **not supported yet**: they run 32-lane waves where the console's shaders assume 64, and that work is tracked in [docs/wave64-on-wave32.md](docs/wave64-on-wave32.md). You also need a Wine-family runtime: Steam / UMU **Proton** works as is, and a system **Wine** is optional (the packages recommend it rather than require it). The custom Wine from [`boxon-radv-runtime`](https://github.com/CaullenOmdahl/boxon-radv-runtime) gives the lowest frame-time overhead; release packages also ship a universal `boxon_vkback.dll` builtin unixlib fallback for Wine 8/9/10 and Proton.

### Option A — Install a Release Package (Recommended)

Download the package for your distro from the GitHub Releases page: `.pkg.tar.zst` for Arch/CachyOS, `.deb` for Ubuntu 22.04+, `.rpm` for Fedora 40+, a `.AppImage`, or the portable `boxon-linux-x86_64.tar.gz` (run `./install-desktop-entry.sh` in the extracted folder to add a menu entry). The Linux binaries are built in an Ubuntu 22.04 container, so they need glibc 2.35 or newer. Each package installs:

- `/usr/bin/{boxon,boxon-gui,boxon-bench,boxon-save-tool}`
- `/usr/lib/boxon/{boxon-release.exe,libvkback_unix.so,libboxon_input_unix.so,vk-store,translate-dir,rect-gs,dxil-probe,libdxil-spirv-c-shared.so.2}` (plus a bundled `libSDL3.so.0` when the build host had one) and the Wine builtin unixlib stub (`/usr/lib/boxon/wine/`)

The GTK 3, webkit2gtk-4.1, libsoup 3 and Vulkan loader libraries come from your distro (package dependencies; the AppImage uses the host's). Launch **`boxon-gui`**, point it at your user-supplied D3D12.X executable, pick a console profile (`Series S`, `Series X`, or `Custom`), and click **Launch**.

### Option B — Build & Run from Source

Requires the pinned Rust toolchain ([`rust-toolchain.toml`](rust-toolchain.toml)), `cargo-xwin`, `cmake`, `ninja`, `g++` (for `dxil-probe`), and Wine or Proton.

```bash
# 1. Build the Vulkan runtime, Windows guest binary (boxon-release.exe), and shader tools
#    (dxil-probe + libdxil-spirv-c-shared.so.2, relocatable via RUNPATH $ORIGIN)
#    Staged into ~/.cache/boxon-vulkan/bin/ (override with BOXON_BIN_DIR)
./tools/build-boxon-vulkan.sh

# 2. Build the native Linux GUI launcher and CLI
cargo build --release --locked -p boxon -p boxon-gui

# 3. Launch via the GUI (handles Wine/Proton discovery, unixlib wiring, and overlay config)
./target/release/boxon-gui
```

For headless or direct Wine CLI runs, copy `boxon.example.toml` to `boxon.toml` (git-ignored) and run the staged guest binary under Wine (or use [`scripts/boxon-steam-launch.sh`](scripts/boxon-steam-launch.sh) for Steam/Proton):

```bash
BOXON_BIN_DIR="$HOME/.cache/boxon-vulkan/bin" \
  wine "$HOME/.cache/boxon-vulkan/bin/boxon-release.exe" \
  run <path/to/target.exe> --execute --console series-x
```

- **GPU Selection:** `BOXON_GPU=pci:0000:03:00.0` or `[gpu] device` in `boxon.toml`; run `boxon config` (or `./target/release/boxon config`) to inspect detected GPUs ([docs/gpu-selection.md](docs/gpu-selection.md)).
- **Controls & Overlay:** XInput, DualSense / Edge, DualShock 4 / 3 and Switch Pro controllers, plus any HID pad with an `SDL_GameControllerDB`-format line in your own file (`BOXON_PAD_DB`); per-family remapping, Nintendo label swap, player LEDs and prompt-style preference in `boxon-gui` Settings -> Controllers (`BOXON_PAD_REMAP`, `BOXON_PAD_NINTENDO_LABELS`, `BOXON_PAD_LEDS`, `BOXON_PROMPT_STYLE`); **per-device stick and trigger calibration** in the same panel (`BOXON_PAD_CAL`, keyed by `vendor:product[:serial]` or `all`): per-axis centre and range captured live from the pad (the launcher's Gamepad API reading; the capture buttons say why when it cannot see the pad), radial dead zone, anti-dead zone, outer range, gate shape (circle / square / octagon), trigger dead zone and full point, and reset to factory; the defaults pass readings through unchanged, full diagonals included; a Switch Pro's own factory stick calibration is read from its flash on the HID path (`BOXON_INPUT_BACKEND=hid` / native Windows) and applied by SDL3 under `unixlib`, never both; `BOXON_PAD_DEADZONE` (#284) is replaced and its saved value moves to `all`; DualSense / DualShock 4 rumble and lightbar, DualSense adaptive triggers (`BOXON_DS_TRIGGER_STRENGTH=strong|medium|weak|off`, `BOXON_DS_LIGHTBAR=dynamic|off|blue|red|green|white|purple`, `BOXON_HAPTICS_GAIN_DB=-30..6`; the launcher's Custom panel sets the first two), Xbox One / Series / Elite impulse triggers at the same strength through `Windows.Gaming.Input` on native Windows, **under Wine / Proton through Boxon's native SDL3 input library** (`libboxon_input_unix.so`, a Wine unix library like `libvkback_unix.so`; it loads the system's SDL3 at run time and reads each physical pad once, with impulse triggers, paddles, the DualSense mic / Series share button, adaptive triggers, lightbar, player LEDs and hot-plug; gyro is not passed on; `BOXON_INPUT_BACKEND=auto|unixlib|hid|native`, Settings -> Controllers -> Input backend; `auto` falls back to Wine's HID / XInput path when the library or SDL3 is missing and the log says why), connected-pad detection in the launcher on Linux (sysfs) and Windows (HID + XInput), keyboard fallback (`WASD`/`IJKL`, `Enter`/`O`, `Alt+Enter`/`F11` fullscreen; bound by physical key position, so the movement and D-pad keys are the same keys on AZERTY and QWERTZ; the keyboard layout setting (`auto` = the host's, `qwerty`, `azerty`, `qwertz`) moves only the defaults named after a letter (X, Y, left trigger follow the key with that label, e.g. Y and left trigger swap on QWERTZ), never a key you rebound; rebindable in `boxon-gui` Settings -> Keyboard or with `BOXON_KEY_BINDINGS`, e.g. `layout=qwertz;a=39`), and **`F10` / 250 ms `View + Menu` hold** (or `boxon-gui`) for frame limiter, resolution/shadow scale, `rt_enabled`, `vrs_mode` (Variable Rate Shading, `native`|`off`, disabled on GPUs without `VK_KHR_fragment_shading_rate`), and VRAM presets.

## Contributing

Boxon is built to a strict, local-first contribution contract. Every
contributor — human or AI-assisted — follows the same rules:

- **[CONTRIBUTING.md](CONTRIBUTING.md)** — the ten non-negotiable rules, setup,
  validation loop, and merge gates.
- **[docs/contributing/](docs/contributing/README.md)** — the rule registry:
  workflow, commits, pull requests, code review, validation, AI policy, and
  downstream fork requirements.
- **[docs/issue-reporting.md](docs/issue-reporting.md)** — the issue standard,
  including the **Definition of Ready**: reproduce, research prior art, isolate
  the causal chain, state competing hypotheses, map the blast radius, and name
  the kill switch *before* implementation.
- **[docs/asset-policy.md](docs/asset-policy.md)** — Rule #1. No proprietary
  assets, target binaries, captures, or derived data, ever.
- **[SECURITY.md](SECURITY.md)** — private vulnerability and asset-leak reporting.
- **[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)** — expected behaviour.

Every commit is checked for Conventional Commit format, a DCO sign-off, and an
`AI-Assisted:` disclosure. Every PR is checked for a linked issue, complete
evidence, and an explicit human reviewer:

```bash
cargo xtask install-hooks
cargo xtask check-commit --file .git/COMMIT_EDITMSG
cargo xtask check-pr --body-file /tmp/pr-body.md --base origin/main
```

Downstream forks must preserve the licence, attribution, asset policy, and
commit provenance; see [docs/contributing/downstream.md](docs/contributing/downstream.md).

## Local CI & Release Builds

GitHub Actions is disabled on purpose: checks and release artifacts are produced on the developer machine.

- **Checks:** [`tools/ci-local.sh`](tools/ci-local.sh) is the authoritative CI. It runs clippy (Linux and Windows, default and `--all-features`), `cargo test --workspace`, the `vkback` policy test, the `xtask` validator tests and `cargo xtask policy`, prints `PASS` / `FAIL` per step and exits non-zero when any step fails. Add `--wine-tests` to also build and run `boxon-hle`'s Windows tests under Wine: one Wine process per test in a prefix of its own, a `PASS` / `FAIL` / `TIMEOUT` / `CRASH` / `SKIP` verdict per test in `$LOG_DIR/wine-boxon-hle.summary`, failure logs in `$LOG_DIR/wine-failures/`, and cleanup that only kills the Wine processes the run started (uses the GPU, so keep it away from a benchmark sweep).
- **Release artifacts:** [`packaging/stage-release.sh`](packaging/stage-release.sh) builds every target from the release commit (Linux apps, Windows exes via `cargo xwin`, the Vulkan runtime) and [`packaging/build-release-packages.sh`](packaging/build-release-packages.sh) packages them. [`packaging/build-linux-portable.sh`](packaging/build-linux-portable.sh) is the release entry point: it builds every Linux binary in an Ubuntu 22.04 container ([`packaging/Dockerfile.ubuntu2204`](packaging/Dockerfile.ubuntu2204), podman or docker) so they run on glibc 2.35+, fails the build if a binary needs a newer glibc ([`packaging/check-glibc-floor.sh`](packaging/check-glibc-floor.sh)), and produces the `.AppImage`, `.deb`, `.rpm`, `.pkg.tar.zst` and `.tar.gz`.
- **Benchmarks:** [`tools/bench-scenarios.sh`](tools/bench-scenarios.sh) drives a preset sweep from a scenario manifest (see [`tools/bench-scenarios.example.json`](tools/bench-scenarios.example.json)) and warms every shader-cache key the plan needs before the first timed run; [`docs/release-benchmark-policy.md`](docs/release-benchmark-policy.md) defines the presets, protocol and release gate.

## Attribution & License

**Boxon** is an independent clean-room project adapted from upstream **D3D12.X** and **direct-Vulkan / unified-memory** `GPL-3.0-or-later` work, with selected upstream PR and contributor fork fixes. See [CREDITS.md](CREDITS.md) for full attribution and [LICENSE](LICENSE) for license terms (`GPL-3.0-or-later`).

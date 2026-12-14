# Credits, Attributions & Derived Abstractions

**Boxon** is an independent clean-room **Custom Software Runtime** and proving ground for homebrew development and testing on the **D3D12.X / unified-memory / RDNA2 shader framework** (licensed under `GPL-3.0-or-later`). Because this architecture diverges substantially from upstream D3D12-only trees—introducing direct Vulkan execution (`vkback`), dma-buf zero-copy unified memory (`umem`), Wine unixlib dispatch, and RADV-focused memory/descriptor optimizations—the project is named **Boxon** so its behavior and scope are not confused with upstream repositories.

This page serves as both our **attribution & thank-you page** and a consolidated catalog of the algorithms, tables, runtime ideas, and technical abstractions integrated or adapted from open-source projects across the stack.

---

## 1. Foundational Upstream Projects (`GPL-3.0-or-later`)

Boxon stands directly on the work of two foundational upstream open-source projects:

1. **Upstream D3D12.X Runtime Project** (`GPL-3.0-or-later`; including contributions and fixes from upstream contributor forks)
   - Clean-room PE32+ image loader (`crates/boxon-loader`, `crates/boxon-pe`), console import resolution & HLE system libraries (`crates/boxon-hle`), initial `D3D12.X` object model (`crates/boxon-gpu`), GFX10 RDNA2-to-DXIL shader compiler (`crates/boxon-shader`), console texture/BCPack/XMA format decoders (`crates/boxon-formats`), offline asset pipeline (`crates/boxon-pipeline`), strict asset-policy tooling (`xtask`), and fast-core CPU affinity helpers (`crates/boxon-gpu-vk/src/cores.rs`).
2. **Upstream Direct-Vulkan & Unified-Memory Runtime (`vkback` / `umem`)** (`GPL-3.0-or-later`)
   - Direct Vulkan 1.3 renderer (`greenfield/vkback`), dma-buf zero-copy unified memory manager (`greenfield/umem`), frame capture/replay tools (`greenfield/frame`, `greenfield/boxrec`), Wine unixlib transport (`greenfield/wine/vkback-unix`), and software RDNA2 ray-tracing BVH instruction lowering.

---

## 2. Derived Algorithms, Tables & Technical Abstractions

Where Boxon implements or adapts algorithms, lookup tables, or Vulkan/D3D12 semantics studied from external open-source codebases, the sources and integration points are documented below:

| Project & License | Derived Abstraction / Component | Integration Points in Boxon |
| :--- | :--- | :--- |
| **[MiniXS](https://github.com/Androtim/MiniXS)** (Androtim & Contributors)<br>`GPL-3.0-or-later` | **Shader compiler:** Hardware ray-query (`VK_KHR_ray_query`) lifting (`#61`), 2-bank ping-pong LDS & `exchange_halves_pair` (`#66`), Wave64-in-Wave32 barrier reduction (`made` / `alike` / `pairs`, `#140`), cross-page SMEM split (`#67`), `v_movrels_b32` log2 select tree & constant-selector `v_perm_b32` (`#142`), post-lowering bitcode passes (`guarded_facts`, `simplify_cfg`, float-PHI retyping, uniform descriptor reuse & compiler speedups, `#139`, `#155`), literal-counted loop detection (`#141`), `half_views` raw 16-bit integer views (`#143`), cross-`s_barrier` UAV coherency / AMD WGP aliasing fix (`#154`), in-process translation (`#137`), source/switch-hashed cache invalidation (`#138`), and selective per-shader lowering rules (`#145`).<br>**Renderer, VRAM & Platform:** Selective non-blocking async graphics PSOs (`#68`), bounded lazy pipeline RAM (`#144`), empty command-list skipping & PSO waiter priority inheritance (`#135`), low-VRAM arena block auto-scaling (`#84`), ultrawide & HDR10 PQ swapchain support (`#87`), FSR 3.1 upscaler hook (`#63`), CubeArray/d16/NaN/texback fixes (`#85`), Windows AMD PSO worker cap & MMCSS Pro Audio priority (`#86`), guest `SetThreadPriority` clamping (`#134`), DualSense PS5 full feature parity (`#159`), the design of physical-scancode keyboard bindings with an `auto / qwerty / azerty / qwertz` layout selector and layout-aware keycap labels (`#274`; design only, the implementation in `crates/boxon-core/src/key_bindings.rs` is our own), and the VRAM-tier stream-pool floor idea behind `streaming_budget_mb = auto` (`1800 MiB` below `6200 MiB`, from MiniXS v2.1.2; the numbers are a lead, re-derived against Boxon's own soft cap in `#272`, no code copied). | `greenfield/vkshader/`, `greenfield/vkback/`, `crates/boxon-hle/`, `apps/boxon-gui/` |
| **AMD Address Library (`addrlib` / PAL, via Mesa `src/amd/addrlib`)**<br>`MIT` — © 2007–2026 Advanced Micro Devices, Inc. | GFX10.3 RDNA2 tiled surface sizing (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`, `GetMipTailDim`, `GetMaxNumMipsInTail`), `gfx10SwizzlePattern.h` 256-byte RB+ micro-tile patterns, and `SW_64KB_R_X` pipe/bank XOR address derivation (`Addr2ComputeSurfaceAddrFromCoord`). | [texture.rs](crates/boxon-formats/src/texture.rs), [xor.rs](crates/boxon-formats/src/xor.rs), `greenfield/frame/src/tiling.rs` |
| **Mesa 3D (`RADV` & `ACO`)**<br>`MIT` — © 2018 Valve Corporation & Mesa Contributors | GFX10 opcode-to-mnemonic tables generated from `src/amd/compiler/aco_opcodes.py` (`mesa-22.3.0`), plus RADV sparse VA/PRT addressing semantics and ACO wave-permute / waterfall lowering references. | [opcodes.rs](greenfield/vkshader/src/gfx10/opcodes.rs), `greenfield/vkshader/src/emit/`, `greenfield/umem/src/lib.rs` |
| **`vkd3d-proton`** (Hans-Kristian Arntzen & Valve Contributors)<br>`LGPL-2.1-or-later` | Sparse-bind flush synchronization (`d3d12_command_queue_flush_sparse`), contiguous sparse range compaction (`vkd3d_compact_sparse_bind_ranges`), heap retirement ordering, Vulkan device feature/extension enablement (`ResourceMinLODClamp`, `vkCmdBindIndexBuffer2KHR`, conservative raster, depth clip, custom border colors), command-buffer pool sizing, caller-thread list recording, dynamic viewport/scissor dirty-flag tracking (`update_dynamic_state`), DXGI-to-Vulkan format reference tables (`utils.c`), and the `BOXON_BACKEND=d3d12` reference parity path (alongside `vkd3d-proton-boxon-radv`). | [binds.rs](greenfield/umem/src/binds.rs), [device.rs](greenfield/umem/src/device.rs), [cbpool.rs](greenfield/vkback/src/cbpool.rs), [liststage.rs](greenfield/vkback/src/live/liststage.rs), [pipestate.rs](greenfield/vkback/src/pipestate.rs), [vk-texdiff.rs](greenfield/vkback/src/bin/vk-texdiff.rs) |
| **FFmpeg (`libavcodec/wmaprodec.c` & `wmaprodata.h`)**<br>`LGPL-2.1-or-later` (used under `GPL-3.0-or-later`) | XMA2 audio frame decoder structure, VLC prefix-code initialization (`ff_vlc_init_from_lengths`), inverse MDCT, windowing (`vector_fmul_window`), and Huffman/scalar tables. | [xma.rs](crates/boxon-formats/src/xma.rs), [tables.rs](crates/boxon-formats/src/xma/tables.rs) |
| **`dxil-spirv`** (Hans-Kristian Arntzen)<br>`MIT` | DXIL-to-SPIR-V translation probe/tooling integration and DXIL shader-flag / memory-coherency reference semantics (`ForceEarlyDepthStencil`, GFX12 CU/device scope behavior). | [build-dxil-probe.sh](tools/build-dxil-probe.sh), [shader/tools.rs](greenfield/vkback/src/shader/tools.rs), [vk-scopetest.rs](greenfield/vkback/src/bin/vk-scopetest.rs) |

---

## 3. Design Inspiration & Architectural References *(Zero Code Copied)*

Several core Boxon designs draw architectural inspiration from documentation and design notes in other emulation and translation projects without copying code:

- **[MiniXS-Launcher](https://github.com/Androtim/MiniXS-Launcher)** (Androtim & Contributors)
  - GPU/VRAM-aware launcher presets, upscaler configuration workflows, and diagnostic ergonomics inspiring [apps/boxon-gui](apps/boxon-gui).
- **XCL (`github.com/ivall/xcl`) & Bathyal** (`GPL-2.0-only`, design notes only)
  - Pairing two 32-lane waves through groupshared memory (`LDS`) to emulate console Wave64 semantics on Wave32 GPUs, as well as accounting for non-consecutive 3D thread-ID wave formation on NVIDIA hardware. Documented in [docs/wave64-on-wave32.md](docs/wave64-on-wave32.md).
- **Controller calibration (`#297`)** — design references only, no code copied:
  - **SDL3** (`zlib`): the Switch Pro stick-calibration handling Boxon's HID path matches so both backends feel the same — full deflection at 0.7 of the factory range, the fallbacks for unset `0xFFF` values, the user block taking precedence over the factory block when its magic is present, and reading the pad in full-report mode for calibrated 12-bit sticks ([switch_hid.rs](crates/boxon-hle/src/modules/switch_hid.rs)).
  - **Dolphin** (`GPL-2.0-or-later`, design only): the gate-shape (circle / square / octagon) and capture-centre / capture-range calibration flow of its controller dialog ([calibrate.rs](crates/boxon-core/src/controller/calibrate.rs), the launcher's Controllers panel).
  - **jstest-gtk / `jscal`** (design only): per-axis centre and range correction as a piecewise-linear map.
  - **Switch controller reverse-engineering notes (community documentation)**: the subcommand / SPI-read report layout, the factory (`0x603D`) and user (`0x8010`) stick-calibration addresses and 9-byte blob layouts, and the full-report (`0x30`) button and stick packing, used as published facts.
  - **Linux `hid-nintendo` / `hid-playstation`** (`GPL-2.0-only`): consulted as a reference for the same facts only; no code copied or adapted.
- **Xenia & RPCS3**
  - The external, repository-free, fail-open TOML title configuration and patch profile architecture (`crates/boxon-game`), modeled on Xenia `.patch.toml` and RPCS3 `patch.yml` conventions ([lib.rs](crates/boxon-game/src/lib.rs), [profile.rs](crates/boxon-game/src/profile.rs)).

---

## 4. Runtime Stack, Tooling & Open-Source Ecosystem

Thank you to the maintainers and contributors of the broader Linux gaming, Vulkan, and Rust ecosystems that make Boxon possible:

- **Wine, Wine-CachyOS & Valve Proton / `ntsync`:** PE64/Win32 execution environment, `ntsync` synchronization primitives, and the `cachyos-11.0` base powering `wine-cachyos-boxon-radv`.
- **Khronos Group (Vulkan & SPIRV-Tools):** The Vulkan 1.3+ specification (`VK_KHR_dynamic_rendering`, `VK_KHR_ray_query`, `VK_EXT_descriptor_indexing`, `VK_EXT_map_memory_placed`) and `spirv-val` validation tooling used across our compiler gates.
- **SDL3 (Simple DirectMedia Layer 3, `zlib` licence — © 1997–2026 Sam Lantinga & SDL contributors):** Boxon's native controller backend under Wine / Proton (`#296`, `greenfield/wine/input-unix`) loads SDL3 at run time (`dlopen`: `BOXON_SDL3_LIB`, else the `libSDL3.so.0` next to `libboxon_input_unix.so`, else the system's) for gamepad input, rumble, trigger rumble, LEDs and DualSense effects. The release packages (tarball, Arch, deb, rpm) **redistribute the build host's unmodified `libSDL3.so.0` binary** next to the library, because Steam's runtime container may not expose the host's, with SDL3's licence as `SDL3-LICENSE.txt` (`packaging/licenses/SDL3-LICENSE.txt`). SDL3 is not vendored or linked at build time; no SDL source is copied (the event and enum values used are the public `SDL3/*.h` API). Its licence:

  > Copyright (C) 1997-2026 Sam Lantinga <slouken@libsdl.org>
  >
  > This software is provided 'as-is', without any express or implied
  > warranty.  In no event will the authors be held liable for any damages
  > arising from the use of this software.
  >
  > Permission is granted to anyone to use this software for any purpose,
  > including commercial applications, and to alter it and redistribute it
  > freely, subject to the following restrictions:
  >
  > 1. The origin of this software must not be misrepresented; you must not
  >    claim that you wrote the original software. If you use this software
  >    in a product, an acknowledgment in the product documentation would be
  >    appreciated but is not required.
  > 2. Altered source versions must be plainly marked as such, and must not be
  >    misrepresented as being the original software.
  > 3. This notice may not be removed or altered from any source distribution.

- **Rust & Desktop Libraries:** `ash`, `slint` (`GPL-3.0-only`), `ed25519-dalek`, `arboard`, `rusqlite`, `opus-pure` (`BSD-3-Clause`), `miniz_oxide`, `object`, `windows` / `windows-sys`, `serde` / `toml`, and `cargo-xwin`.

---

## 5. Brand Assets

- The Boxon wordmark in `brand/logos/` is outlined from **[Barlow Condensed](https://github.com/jpt/barlow)** Bold, © 2017 The Barlow Project Authors, licensed under the SIL Open Font License 1.1.
- The app UI (`crates/boxon-ui/ui/fonts/`, #405) **redistributes three unmodified typefaces**, compiled into `boxon-gui`, each under the **SIL Open Font License 1.1**. Their licence texts ship beside them and in the release packages under `usr/share/licenses/boxon/fonts/` (`font-licenses/` in the tarball):
  - **[Barlow Condensed](https://github.com/jpt/barlow)** Bold and ExtraBold, © 2017 The Barlow Project Authors.
  - **[Inter](https://github.com/rsms/inter)** 4.1 Medium, SemiBold and Bold, © 2016 The Inter Project Authors.
  - **[JetBrains Mono](https://github.com/JetBrains/JetBrainsMono)** 2.304 SemiBold and Bold, © 2020 The JetBrains Mono Project Authors.

---

## 6. Community & Supporters

Thank you to everyone who has supported Boxon with collaboration, ideas, hardware testing, benchmark captures, crash reports, and architectural discussions:

- **[PEVsufferer](https://github.com/PEVsufferer/)** — Collaboration, ideas, testing, and ongoing support.

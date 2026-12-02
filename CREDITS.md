# Credits & Upstream Attribution

**Boxon** is an independent clean-room **Custom Software Runtime** and proving ground for homebrew development and testing on the **D3D12.X / unified-memory / RDNA2 shader framework** (licensed under `GPL-3.0-or-later`). Because this architecture diverges substantially from upstream D3D12-only trees—introducing direct Vulkan execution (`vkback`), dma-buf zero-copy unified memory (`umem`), Wine unixlib dispatch, and RADV-focused memory/descriptor optimizations—the project is named **Boxon** so its behavior and scope are not confused with upstream repositories.

Boxon stands directly on the work of two foundational upstream open-source projects:

1. **Upstream D3D12.X Runtime Project** (`GPL-3.0-or-later`; including contributions and fixes from upstream contributor forks)
   - Clean-room PE32+ image loader (`boxon-loader`, `boxon-pe`), console import resolution & HLE system libraries (`boxon-hle`), initial `D3D12.X` object model (`boxon-gpu`), GFX10 RDNA2-to-DXIL shader compiler (`boxon-shader`), console texture/BCPack/XMA format decoders (`boxon-formats`), offline asset pipeline (`boxon-pipeline`), and strict asset-policy tooling (`xtask`).

2. **Upstream Direct-Vulkan & Unified-Memory Runtime (`vkback` / `umem`)** (`GPL-3.0-or-later`)
   - Direct Vulkan 1.3 renderer (`greenfield/vkback`), dma-buf zero-copy unified memory manager (`greenfield/umem`), frame capture/replay tools (`greenfield/frame`, `greenfield/vicrec`), Wine unixlib transport (`greenfield/wine/vkback-unix`), and software RDNA2 ray-tracing BVH instruction lowering.

## Brand assets

- The Boxon wordmark in `brand/logos/` is outlined from **[Barlow Condensed](https://github.com/jpt/barlow)** Bold, © 2017 The Barlow Project Authors, licensed under the SIL Open Font License 1.1. No font files are redistributed.

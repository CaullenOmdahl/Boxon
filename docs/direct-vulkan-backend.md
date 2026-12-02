# Direct Vulkan Host Backend (`BOXON_BACKEND=vulkan`)

> **Status:** Active Implementation (`main` / `perf/vkback-sparse-refresh`)  
> **Scope:** `crates/boxon-gpu`, `crates/boxon-hle`, `crates/boxon-shader`, `greenfield/` (`vkback`, `umem`, `frame`, `vicrec`, `wine/vkback-unix`)

## 1. Objective

Eliminate the double graphics translation (`D3D12` + `vkd3d-proton`) while preserving **Boxon**'s D3D12 reference path (`BOXON_BACKEND=d3d12`) for side-by-side A/B parity:

```text
Legacy D3D12 Oracle (BOXON_BACKEND=d3d12):
  Title (D3D12.X + GFX10)
    -> boxon-gpu / boxon-shader (Host D3D12 + SM 6.6 DXIL)
    -> vkd3d-proton + dxil-spirv   (Vulkan 1.3 + SPIR-V)
    -> Linux RADV

Direct Vulkan Path (BOXON_BACKEND=vulkan):
  Title (D3D12.X + GFX10 + XMem*)
    -> boxon-hle (umem) + boxon-gpu (vklive / record)
    -> Wine unixlib (__wine_unix_call_dispatcher -> libvkback_unix.so)
    -> vkback + umem (Vulkan 1.3 + dma-buf zero-copy unified memory + dxil-probe SPIR-V)
    -> Linux RADV (direct, zero vkd3d-proton, zero winevulkan PE marshaling)
```

Wine + `ntsync` stays in place for the Windows PE loader, `gs:` TEB/PEB, SEH/VEH unwinding, and pass-through Win32 DLLs. Only the graphics middleman (`vkd3d-proton` + `winevulkan` PE marshaling) is bypassed.

---

## 2. Grafted Upstream Foundation + Boxon Optimizations

This architecture grafts the Linux-native Vulkan renderer (`greenfield/vkback`), dma-buf zero-copy unified memory (`greenfield/umem`), and Wine unixlib dispatch (`greenfield/wine/vkback-unix`) from upstream `GPL-3.0-or-later` direct-Vulkan / `umem` work onto **Boxon** (derived from the upstream `GPL-3.0-or-later` D3D12.X runtime):

1. **Dual-backend switch (`BOXON_BACKEND=d3d12|vulkan`):**
   - `d3d12` preserves Boxon's full `host.rs` + `thin.rs` + `shadow.rs` + `descriptor/host.rs` D3D12 pipeline with zero behavior change.
   - `vulkan` activates `umem` (in `boxon-hle`) and `vklive`/`record` (in `boxon-gpu`), routing title memory and GPU commands straight to `libvkback_unix.so`.
2. **Boxon optimizations layered onto `vkback` + `umem`:**
   - **Negative/non-view descriptor slot caching (`greenfield/vkback/src/live/slots.rs`):** Caches both valid resolved descriptors and non-view slots by slot write generation instead of re-decoding ~11.5k non-view slots every frame.
   - **Sparse bind coalescing (`greenfield/umem/src/binds.rs`):** Merges contiguous VA + BO-offset sparse memory mappings into coalesced `VkSparseMemoryBind` ranges and batched `vkQueueBindSparse` flushes.
   - **Deterministic replay & UAV buffer capture (`boxon-hle/src/modules/gameinput.rs`, `boxon-gpu/src/capture.rs`):** Frame-paced replay clock (`BOXON_INPUT_FRAME_PACED`), in-engine auto-gate (`BOXON_INPUT_AUTO_GATE_DRAWS`), and `wantall` buffer capture (`BOXON_CAPTURE_BUFFERS`).

---

## 3. Code & Artifact Layout

- All build artifacts live outside `~/Documents/` (e.g., `~/.cache/cargo-target/boxon-vulkan` and `~/.cache/boxon-vulkan/bin/`).
- Helper build scripts:
  - `tools/build-dxil-probe.sh` — compiles `dxil-spirv` + `dxil-probe` into `~/.cache/boxon-vulkan/bin/dxil-probe`.
  - `tools/build-boxon-vulkan.sh` — builds `boxon.exe` (diag & release), `libvkback_unix.so`, `vk-store`, `translate-dir`, and `rect-gs` into `~/.cache/boxon-vulkan/bin/`.

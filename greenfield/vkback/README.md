# vkback: Direct Vulkan 1.3 Backend & Frame Replayer

`vkback` is Boxon's direct Vulkan 1.3 backend targeting RADV (`VK_EXT_descriptor_buffer`, `VK_EXT_robustness2`, `VK_EXT_mesh_shader`). It runs in two modes:

- **Live Direct Vulkan mode (`BOXON_BACKEND=vulkan`):** Invoked across the Wine unixlib boundary (`greenfield/wine/vkback-unix` -> `libvkback_unix.so`) from `crates/boxon-gpu-vk`, driving live `D3D12.X` workloads without `vkd3d-proton`.
- **Offline capture replay (`vk-replay`):** Implements `frame::backend::Backend` for deterministic frame replay and debugging:

```text
vk-replay <capture> --containers DIR --present N [--lists 0xLIST[,..]] [--reference 0xRES] [--dump 0|0xRES,..] [--out DIR]
```

`--containers DIR` points to a readable directory containing `<stage>-<hash>.bin` shader containers (`tools/build-dxil-probe.sh` builds the supporting `dxil-probe` tool).

## Architecture

- **Shaders & PSO cache (`vkshader` + `dxil-probe`):** Console shader containers translate through `vkshader` -> DXIL -> `dxil-probe` -> SPIR-V, backed by a `2 GiB`-capped `VkPipelineCache` (`<0.5 s` warm load, `0.0 s` warm shader stalls). `dxil-probe` emits `SPV_KHR_compute_shader_derivatives` (mesh shaders' quad operations) only where the GPU offers it; the device enables the extension from the same query (`umem::derivatives`), and the answer is part of the translation cache key.
- **Parallel list recording (`execpar` + `tape`):** Multi-threaded `D3D12.X` command-list translation (`execpar`) and parallel Vulkan command-buffer emission (`tape`) off the renderer thread, paired with narrowed `SyncScopes` barriers and triple-buffered present rings.
- **Buffer robustness (`dev/robust.rs`, #263):** the device runs `robustBufferAccess2`; `VKB_BUFFER_ROBUSTNESS=1` (A/B, off by default) lowers the title pipelines' uniform and storage buffers to `robustBufferAccess` through `VK_EXT_pipeline_robustness` so RADV may merge adjacent loads.
- **Bindless descriptors (`SlotPrepPool` + `descjob`):** Persistent update-after-bind descriptor sets across `>1M` bindless slots prepared by a 12-thread pool with 4-way sharded writes, key-only diffing, negative/non-view slot caching (`live/slots.rs`), and `VK_EXT_robustness2` null descriptors for unwritten slots.
- **Memory & textures (`umem`):** Title memory uses zero-copy `dma-buf` sparse bindings at fixed title virtual addresses, lifetime-split VRAM arena pools with hysteresis, and batched GPU detile passes for dirty texture refills.
- **ExecuteIndirect:** Argument buffers are clamped on GPU (`shaders/clamp.comp`) into scratch slots before issuing indirect draws, dispatches, and `DrawMeshTasksIndirectEXT` calls.

## Debug Knobs (env)

| Variable | Purpose |
| :--- | :--- |
| `VKB_ASYNC_QUEUES` | Offload eligible work to async compute/transfer queues |
| `VKB_TRACE` | Log submit order, indirect arguments, and clamped values |
| `VKB_STATS=1` | Collect per-draw pipeline statistics queries |
| `VKB_PEEK=0xADDR,..` | Inspect title memory words after each submit |
| `VKB_SKIP_FILE=file` | Skip pipeline IDs listed one per line |
| `VKB_DROP=texel,ubo,ssbo,simg,uimg` | Leave a descriptor class null for isolation |
| `VKB_FILL=0xRES=v` | Fill a target resource with constant value `v` |
| `VKB_DRY=1` | Run command preparation without submitting GPU work |
| `BOXON_HW_RT=1` | Opt in to hardware ray query / RTAS (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`). Default `0` (v0.9.0): the title's ray tracing stays on (`BOXON_RT`) and runs through software BVH traversal. `VKB_HW_RT` is an alias; `BOXON_HW_RT_LIFT=0` keeps RTAS builds but drops the lifted ray-query shaders. It keys the shader cache (`translate-dir` fingerprint), so `vk-store warm` / `bake-pipelines` must run with the same value as the game. |

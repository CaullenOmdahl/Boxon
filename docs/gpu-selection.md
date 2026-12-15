# GPU selection for the direct Vulkan engine

> **Scope:** `BOXON_BACKEND=vulkan` (umem's device and the vkback renderer on it, plus vkback's own
> device in the replay tools). The D3D12 path still takes DXGI's high-performance adapter and does
> not read this setting.
> **Code:** `greenfield/umem/src/gpusel.rs` (selection, report), `umem::Memory::new`,
> `vkback::dev::Dev::new`, `greenfield/wine/*-unix` (`OP_INIT`, `OP_GPU_REPORT`),
> `crates/boxon-hle/src/modules/vk_hle/umem.rs` (passes the setting), `boxon config`.

## Setting

| Where | Key |
|---|---|
| Environment (wins) | `BOXON_GPU=<selector>` |
| `boxon.toml` | `[gpu]` `device = '<selector>'` |

A selector names one device the way `boxon config` lists it:

| Form | Example | Matches |
|---|---|---|
| PCI address | `pci:0000:03:00.0`, `03:00.0`, `pci-0000_03_00_0` (DRI_PRIME's form) | VK_EXT_pci_bus_info, exactly |
| Device UUID | `uuid:00000000-0300-0000-0000-000000000000` (32 hex digits; dashes optional) | `deviceUUID`, exactly |
| Name | `name:780M`, or any other text | a case-insensitive piece of the device name |
| Default | unset, blank or `auto` | the rule below |

A bare number (`0`, `1`) is refused: a position in Vulkan's device list changes with drivers,
layers and hot-plugged GPUs. Use `name:1` to match a name that is a number.

Prefer the PCI address. On RADV the UUID is built from the PCI address, so the two are equal; on
NVIDIA the UUID belongs to the card and survives moving it to another slot. A name that matches
several devices (two identical cards) takes the first one able to run the engine, and the log names
the selectors of the others. Two Vulkan drivers for one card (RADV and AMDVLK both installed) list
it twice with the same PCI address; the selector takes the first able one, so pick the driver with
the loader's own settings (`VK_DRIVER_FILES`) if it matters.

## Rule

1. A selector that matches a device able to run the engine: that device.
2. A selector that matches only devices that cannot run it: **error**, naming each one and what it
   lacks. The engine does not switch to another GPU behind the user's back.
3. A selector that matches nothing (an unplugged eGPU, a card moved to another slot): the default
   rule, with a warning in the log and in `boxon config`.
4. Default: the first **discrete** GPU able to run the engine, else the first **integrated** one
   (APU laptops, desktops without a card, a discrete GPU that lacks a requirement). CPU and virtual
   devices are never taken unless a selector names them.
5. Nothing able: **error** listing every device and what it lacks.

"Able to run the engine" is a fixed list of hard requirements (`gpusel::Caps::missing`):

- always: Vulkan 1.3, a graphics+compute queue family;
- umem (title memory): on Unix, `VK_KHR_external_memory_fd`, `VK_EXT_external_memory_dma_buf`,
  and `bufferDeviceAddressCaptureReplay` (pinned high-canonical `BIAS_REQUEST` sparse windows); on
  Windows, `VK_EXT_external_memory_host` (matching `umem::os_win`; sparse windows use driver-assigned
  VAs because WDDM rejects unreserved high-canonical `opaqueCaptureAddress`, `#490`). Both platforms
  require `sparseBinding` + `sparseResidencyBuffer` and a non-graphics queue family with sparse
  binding;
- on Unix, umem also needs a **CPU `mmap` of an exported dma-buf**: while it lists the devices, umem makes a
  64 KiB exportable buffer on each non-software device that offers both export extensions, exports
  its dma-buf, maps it `PROT_READ | PROT_WRITE`, `MAP_SHARED`, and frees everything (a temporary
  device; `gpusel::probe_dmabuf_mmap`). A driver whose exports the kernel will not map (every title
  chunk is mapped) lacks "CPU mmap of exported Vulkan dma-buf" and is refused here, instead of failing
  when the first chunk is made. A probe that could not run (no exportable buffer, out of memory) is
  inconclusive and not held against the device;
- the renderer (vkback): `VK_EXT_descriptor_buffer`, `VK_EXT_robustness2`, `VK_EXT_mesh_shader`, and
  **32- or 64-lane required subgroups** on the compute, task and mesh stages (`#497`): the device's
  `VkPhysicalDeviceSubgroupSizeControlProperties` must allow `64` (preferred: AMD RDNA2+ keeps native
  Wave64 untouched) or `32` (32-lane NVIDIA and Intel GPUs; full Wave32 MS/PS/VS shader lowering is
  tracked in Phase 2 of `#497`) across COMPUTE, TASK and MESH in `requiredSubgroupSizeStages`
  (`gpusel::SubgroupLimits::engine_wave_size`). Devices with `maxSubgroupSize < 32`, `minSubgroupSize > 64`,
  or missing `requiredSubgroupSizeStages` are rejected. vkback parameterizes its requested subgroup
  sizes on the active device's `SubgroupLimits` (`pipejob::stage_size_for`, `console_size_for`,
  `subgroup_size_for`) and validates every required size it chains (`pipejob::validate_size`: clamped
  into the device's range, none where the stage cannot require one; counted in the `vk.log` pipeline
  line). Shader translation (`translate-dir`, `dxil-probe`, `vk-store`, `vkback-bridge`) keys caches
  on the host `HostShaderProfile` (`derivatives`, `subgroup`, `is_rdna`) so Wave32 and Wave64 caches
  never collide while AMD RDNA2+ Wave64 cache keys stay unchanged.

**Warnings** (never a requirement): `GpuInfo::warnings`. A discrete GPU whose largest
`DEVICE_LOCAL | HOST_VISIBLE` heap is 256 MiB or less has no resizable BAR (`Caps::rebar`,
`gpusel::rebar_enabled`): the report line, the JSON and the launcher's graphics check say so, and
title memory falls back to slower PCIe-visible memory. Integrated and software devices share system
memory and never warn.

Which devices meet them is whatever the driver reports, not a table kept here: `boxon config` shows
it per device ("can run the engine", or what it lacks).

## Log

umem logs every device once when it starts (`umem: gpu: ...` on the unix side's stderr, in the
Proton log), then the choice and why:

```text
umem: gpu: AMD Radeon RX 6800 (RADV NAVI21) | discrete | 1002:73bf | radv | 0000:0b:00.0 | uuid 00000000-0b00-0000-0000-000000000000 | 16.0 GiB local | can run the engine
umem: gpu: using AMD Radeon RX 6800 (RADV NAVI21) (discrete, 0000:0b:00.0): the first discrete GPU able to run the engine
```

Columns: name, type, vendor:device id, driver, PCI address, UUID, largest device-local heap, and
either "can run the engine" or what it lacks. vkback's replay tools print the same lines
(`vkback: gpu: ...`). When umem cannot start, the PE side's `umem: init failed` warning carries the
reason, and umem's log has the full text (`umem: gpu: ERROR ...`).

## `boxon config`

Run under Wine/Proton, `boxon config` asks the engine's unix library (`libvkback_unix.so`,
`OP_GPU_REPORT`) for the same list and rule a run uses, without creating a device:

```text
gpu.device  : 0b:00.0  (from BOXON_GPU)
gpu         : AMD Radeon RX 6800 (RADV NAVI21) | discrete | ... | can run the engine
gpu chosen  : AMD Radeon RX 6800 (RADV NAVI21) (discrete, 0000:0b:00.0): named by GPU selector pci:0000:0b:00.0
```

`boxon config --gpu-json` prints only that report as one JSON object, for a front end:

```json
{"selector": "0b:00.0", "selector_parsed": "pci:0000:0b:00.0", "selector_unmatched": false,
 "devices": [{"name": "...", "type": "discrete", "vendor_id": "1002", "device_id": "73bf",
              "driver": "radv", "pci": "0000:0b:00.0", "uuid": "...", "local_heap_bytes": 17163091968,
              "effective_budget_bytes": 17163091968, "select_with": "pci:0000:0b:00.0", "able": true,
              "missing": [], "rebar": true, "warnings": [], "vrs": true}],
 "chosen": 0, "reason": "...", "error": null, "notes": []}
```

`able` is true when `missing` is empty (the launcher's "usable"; `missing` holds the reasons, shown in
the setup check); `warnings` are non-fatal (`rebar` false: resizable BAR is off). `select_with` is the selector to store for that device; `chosen` is a position in this report's
`devices` only (never store it); `error` is set, and `chosen` null, when no device would be used.

Only the Windows build can print it (the report goes through `libvkback_unix.so`), so on Linux run it under the runner
(`proton runinprefix boxon-release.exe config --gpu-json`); the launcher does exactly that for its graphics check and
VRAM-based auto-tune (`runner::query_gpu_report`), and treats a kernel-only (sysfs) adapter as unverified until it answers.

For the list, the report removes `DRI_PRIME` and `MESA_VK_DEVICE_SELECT*` from its own process
environment, so Mesa's device-select layer neither hides nor reorders devices, and adds a `notes`
entry for each one that was set (a run with them set may see fewer devices).
`MESA_VK_DEVICE_SELECT=list` is the exception: Wine's own startup enumerates Vulkan devices before
boxon runs, and the layer prints the list and exits there.

Enumerating Vulkan devices opens every GPU's render node, which wakes a runtime-suspended discrete
GPU for a few seconds. Under Wine that already happens when the prefix starts (the `=list` case
above shows Wine's processes enumerating), so the report adds little; still, a front end should not
run it in a loop, and should not start Wine just to show the list when the user is not choosing.

Off Wine, or with a unix library built before this change, `boxon config` says the list is
unavailable and why (`OP_HELLO` reports the size of the library's call table, so an older library
is detected instead of called out of bounds).

# Architecture

```
 user's files (outside repo)             Boxon
 ───────────────────────────             ─────────────────────────────────────────
 target assets ────────────────────────► boxon-pipeline + boxon-game
                                         (boxon-formats, boxon-shader)
                                                    │
                                                    ▼
                                         cache_dir: converted data
                                                    │
 apps/boxon-gui ──► apps/boxon ──► boxon-loader ──► target code (native x86-64)
                    (CLI runner)    prepare, bind       │ imports
                                                        ▼
                                                     boxon-hle ──── host Windows / Wine
                                                        │ D3D12.X + XMem*
                        ┌───────────────────────────────┴───────────────────────────────┐
                        ▼ Direct Vulkan (default)                                       ▼ D3D12 Oracle
        boxon-gpu-vk + umem (sparse dma-buf)                                    boxon-gpu + boxon-shader
                        │ Wine unixlib (libvkback_unix.so)                              │ Host D3D12 / SM 6.6
                        ▼                                                               ▼
        vkback + vkshader (SPIR-V) ──► Linux RADV                               vkd3d-proton ──► Linux RADV
```

Shaders are translated when the title creates a pipeline, from the bytes it
passes, wherever it loaded them from (executable, archive, memory).
Converting them ahead of time from files is only a warm-up.

## Crates

| Crate | Role |
|-------|------|
| `boxon-core` | config, asset-policy guard, logging |
| `boxon-pe` | read-only PE32+ and import-library analysis |
| `boxon-loader` | prepare, map, bind and start the title image |
| `boxon-hle` | console API implementations, host pass-through policy |
| `boxon-gpu` | D3D12.X objects, command lists and GPU memory → host D3D12 (reference oracle) |
| `boxon-gpu-vk` | D3D12.X → Direct Vulkan bridge and live command stream integration |
| `boxon-shader` | Xbox shader containers → host DXIL |
| `boxon-formats` | GPU texture layouts (sizes, tiling, detiling), audio codecs, and BCPack decoding |
| `boxon-pipeline` | converter trait, content-addressed cache |
| `boxon-game` | optional external runtime configuration & fail-open profile hooks keyed by `(title_id, pe_blake3)` |
| `greenfield/umem` | sparse `dma-buf` zero-copy unified memory manager |
| `greenfield/vkback` | Direct Vulkan 1.3 renderer, parallel list/descriptor execution, and capture replay |
| `greenfield/vkshader` | RDNA2 ISA & Xbox DXIL → SPIR-V compiler |
| `greenfield/frame`, `boxrec` | frame capture/analysis and deterministic replay tooling |
| `greenfield/wine/vkback-unix` | Wine unixlib transport (`libvkback_unix.so`) |
| `apps/boxon` | command-line front end |
| `apps/boxon-gui` | multi-title Tauri 2 desktop launcher GUI |
| `apps/boxon-bench`, `boxon-save-tool` | benchmark sweep runner and `XGameSave` utility |
| `xtask` | asset-policy check, git hooks |
| `tests/fixtures/hle-probe` | a stand-in "title" (our own code) for loader tests |

Everything except `boxon-game` is platform-level and can be tested with
any custom software, D3D12.X target binary, or homebrew test workload.

## Import resolution

For every `dll!function` the title imports, in order:

1. our implementation in `boxon-hle::modules` (always wins);
2. the host's own function, if `HostPolicy` allows that DLL;
3. an export of a DLL the title ships beside its executable, mapped like
   the executable (only DLLs neither of the above serves);
4. a generated stub that names the import when called (`--unimplemented
   trap` breaks into the debugger and aborts; `zero` logs once and returns 0).

`LoadLibrary*` of a console-only DLL we implement (e.g. `xgameruntime.dll`)
returns a pseudo handle; `GetProcAddress` on it finds our functions.
`LoadLibrary*` of a title DLL returns its mapped image, mapping it first if
nothing imports it. By name, as by import, a title gets only host DLLs
`HostPolicy` passes through, and `GetProcAddress` on one returns our
override where import binding would.
`QueryApiImpl` hands out our runtime objects by provider and interface id
(`boxon-hle::modules::xgameruntime` lists the areas); online areas answer
as an offline runtime. Persistent saves are files under `BOXON_DATA_DIR`.

Title storage is a drive on the console, and titles build paths on that.
`boxon-hle::modules::files` binds every path-taking title import
(kernel32 and the C/C++ runtime) and rewrites paths on a virtual drive to
the host folder behind it; persistent local storage is one such drive over
a folder under `BOXON_DATA_DIR`. Other paths reach the host unchanged.

An exe's code reaches its static TLS as slot 0; mapped as a DLL it gets
another slot, so the loader redirects those loads (`boxon-loader::tls`).
`boxon run --execute` installs a crash reporter that names faults as
`module+rva` and unwinds the faulting thread's stack
(`boxon-loader::crash`).

`boxon census` shows this classification without running anything (it
does not map title DLLs; `boxon run` without `--execute` does).

## Shaders

`boxon_shader::ir::build` turns a native program into SSA, one
instruction per machine instruction. `boxon_shader::structure` then
removes EXEC: lane masks become per-lane booleans, wave-wide mask tests
become per-lane branches, and vector instructions keep a guard only where
a lane can reach them with its EXEC bit clear. `boxon_shader::resource`
traces each descriptor and scalar memory address to the root parameter it
comes from (table, heap, root descriptor or constant). A descriptor a
waterfall loop reads from the first lane (`v_readfirstlane_b32`) is traced
to the per-lane load or choice that gives each lane its own (a
`v_cndmask_b32`, or VGPR phis: per path into their block, a loop's back
edge included), and accessed with a non-uniform heap index in one pass. `boxon translate`
runs every shader it finds (containers, SGD5 files) through these and
lists what they cannot handle yet.

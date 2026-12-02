# ExecuteIndirect on Vulkan: analysis and spec

Data: rec5-v2, present 3 (`frame-indirect <capture> --present 3`, output kept
by the analysis run; code in `src/indirect.rs`, `src/bin/frame-indirect.rs`).
Existing translation read: `crates/boxon-gpu/src/{signature.rs, list.rs,
draw.rs, indirect.rs, indirect/batch.rs}`.
Machine: RX 9070 XT, RADV (Mesa 26.3.1), Vulkan 1.4.363.

## 1. What the title does (facts)

- **Five command signatures, each with exactly one argument and no root
  signature** (`root = 0`, node mask 0). Argument description = 16 bytes
  `[type, f1, f2, f3]`; the fields are unused (garbage in the capture):

  | signature | stride | type | meaning | Vulkan record (same bytes) |
  |---|---|---|---|---|
  | `0x22ae760` | 16 | 0 | Draw: vertices, instances, start_vertex, start_instance | `VkDrawIndirectCommand` |
  | `0x22ae7a0` | 20 | 1 | DrawIndexed: indices, instances, start_index, base_vertex (i32), start_instance | `VkDrawIndexedIndirectCommand` |
  | `0x22ae820` | 12 | 2 | Dispatch x,y,z | `VkDispatchIndirectCommand` |
  | `0x22ae7e0` | 12 | 105 | console "DispatchSingle": same 12-byte x,y,z (`boxon-gpu` maps 105 to 2) | `VkDispatchIndirectCommand` |
  | `0x22ae860` | 12 | 10 | DispatchMesh x,y,z (groups, 1-D in practice) | `VkDrawMeshTasksIndirectCommandEXT` |

  So **no argument carries root constants, root views, vertex or index
  buffers.** Per-draw state is ordinary state calls between the
  ExecuteIndirect calls.
- **Present 3: 957 ExecuteIndirect calls** (432 with graphics/mesh pipelines:
  261 Draw, 33 DrawIndexed, 138 DispatchMesh; 525 compute: 291 Dispatch, 234
  DispatchSingle). **Every call has `max_count = 1` and no count buffer.**
  The title walks an argument buffer one record per call: 43 distinct
  argument buffers, offsets mostly growing by 16/32/64/96/128 bytes (steps
  of one record or several; 321 jumps back or to other buffers).
- State changed since the previous indirect call, raster (n=432): pipeline
  65%, root constants 77% (0.8 calls per indirect call), descriptor tables 97%
  (2.0 calls), root views 32%, vertex/index buffers 3%, targets 3%. Compute
  (n=525): pipeline 55%, constants 55%, tables 100%, no root views. 467
  distinct pipelines. That is the "per-draw constants": normal
  `SetGraphicsRoot*`/`SetComputeRoot*` calls, already decoded by `frame` as
  `set_root_constants/table/view`. Nothing needs expanding.
- Argument contents at call time (title memory = `memory.bin` + MEMORY/SAME
  events up to the call; `memrestore::restore_probes`): all 957 argument
  addresses fall in recorded memory, but only **350 of 957 first records are
  non-empty**, of which 259 look plausible and **91 are garbage** (counts of
  2^23+ vertices, all-ones groups: slots the title has not filled). The rest
  are zero. Most arguments are GPU-written earlier in the frame by compute
  culling, which a CPU-only replay cannot see, so recorded contents are
  mostly stale. Plausible values: Draw 720 vertices (30 calls), DrawIndexed
  11,187 indices (2), DispatchSingle median 1 group (max 7), Dispatch median 1
  (max 38,268), DispatchMesh median 2 (max 181).
- One more oddity: topology 17 (console rect list) with Draw records of 3
  vertices is the title's "indirect rectangles"; `boxon-gpu` completes them
  with a geometry stage (needs an equivalent in Vulkan: expand to two
  triangles in a vertex shader variant / `VK_EXT_primitive_...` is not
  available; see 4.5).

## 2. How Boxon's D3D12 path translates it (D3D12 host)

- `list.rs execute_indirect`: accepts only one-argument signatures of types
  0/1/2/10/105; anything else (constant/view arguments) is dropped with a
  one-time log ("signatures that change root arguments are dropped"). The
  title never uses those, so nothing is lost.
- `draw.rs State::execute_indirect` finds the argument buffer's host copy
  (`shadow`), checks that the current pipeline's kind matches the record kind
  (draw/indexed need a non-compute, non-mesh pipeline; mesh needs a mesh
  pipeline; dispatch a compute one), then **never lets the GPU read the
  title's records directly**: a compute pre-pass (`indirect.rs`, HLSL
  `Record`/`main`, 64 threads) copies the **active** record(s) into a
  device-local scratch buffer and **clamps** them (vertices < 2^23, instances
  so that vertices*instances <= 2^26, dispatch groups: x up to 1 << 20
  (the title needs 67,440 in x), y,z 65,535, mesh groups < 65,536, plus a
  per-list work budget of 2^27 vertex instances / threads) so that garbage in
  slots the title did not fill cannot run for seconds and reset the display
  driver ("run 93": records of all ones emptied a list's budget). The real
  `ExecuteIndirect` then reads the scratch copy with a host command signature
  (`host_signature(kind, stride)`).
- Optimisations on top: **batches** (`indirect/batch.rs`, `BOXON_INDIRECT_BATCH`):
  for `max == 1` without a count, the clamps of all executions between two
  points where arguments may change run in one pass, driven by a jobs table the
  CPU keeps filling (256 jobs, 32-byte slots, up to 4 source buffers);
  **windows** (`draw.rs windows()`): when a draw asks for the record a short
  step after the previous one the clamp takes 16, then 2x, up to 64 records
  ahead (garbage tail records are left empty and charge nothing).
- A count buffer (never used by the title) bounds records inside the clamp
  (`min(max, count)`).
- **No CPU readback in the production path** (the `CopyBufferRegion` into
  readback buffers at `indirect.rs:2206+` are inside `#[cfg(test)]`). Per-draw
  root constants are not handled at all because there are none in the
  signatures; the title's `SetGraphicsRoot32BitConstants` calls go through the
  normal state setters.

## 3. Vulkan on this machine

`vulkaninfo` (RADV GFX1201): `VK_EXT_device_generated_commands` rev 1
(`deviceGeneratedCommands`, `dynamicGeneratedPipelineLayout`,
`deviceGeneratedCommandsMultiDrawIndirectCount`), `VK_EXT_mesh_shader`,
`VK_KHR/AMD_draw_indirect_count`, `VK_EXT_multi_draw`; `multiDrawIndirect` and
`drawIndirectFirstInstance` true; `maxDrawIndirectCount` 4,294,967,295;
`maxComputeWorkGroupCount` = (4,294,967,295, 65,535, 65,535) (enough for the
title's 67,440 groups in x, no split needed); mesh/task group count limit
65,535 per dimension, 4,194,304 total (`maxMeshWorkGroupTotalCount`).

## 4. Decision

**Plain indirect commands. No device-generated commands, no per-draw
expansion pass, no gl_DrawID trick.** Reasons: every record is one plain
draw/dispatch (no per-draw state tokens), every call has `max = 1` and no
count, the per-draw state (pipeline, tables, constants, views) is set by
ordinary calls the backend already replays in order, and the record layouts
are byte-identical to Vulkan's. DGC would only matter if per-draw constants
came from the argument buffer; they do not. (If a later title/capture does
use `CONSTANT`/`VERTEX_BUFFER_VIEW` arguments, `VK_EXT_device_generated_commands`
with `dynamicGeneratedPipelineLayout` is available and covers per-sequence
push constants, vertex/index buffers and draw/dispatch/mesh-task tokens; that
is the fallback, not needed now.)

### 4.1 Mapping (backend `execute_indirect(sig, max, args, args_offset, count, count_offset)`)

Resolve `sig` through `frame::indirect::signatures(scan)` /
`Kind::Signature { stride, args: [type] }`; `IndirectKind::from_type`. Then,
with `A` = the VkBuffer over title memory containing
`args_address = resource address + args_offset` (the memory layer's dma-buf BO;
create it with `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | STORAGE_BUFFER_BIT |
TRANSFER_*`; offset must be a multiple of 4: all seen offsets are multiples
of 16):

| kind | max/count | Vulkan |
|---|---|---|
| Draw | `max = 1`, no count | `vkCmdDrawIndirect(A, off, 1, stride)` (or the clamped scratch copy, 4.2) |
| DrawIndexed | same | `vkCmdDrawIndexedIndirect(A, off, 1, stride)` |
| Dispatch, DispatchSingle (105) | same | `vkCmdDispatchIndirect(A, off)` |
| DispatchMesh | same | `vkCmdDrawMeshTasksIndirectEXT(A, off, 1, stride)` |
| any, `max > 1` or `count != 0` (never in rec5-v2) | count buffer C at `count_address` | `vkCmd*IndirectCount(A, off, C, coff, max, stride)`; without count: `drawCount = max` |

Enable `drawIndirectFirstInstance` (records carry non-zero `start_instance`)
and `multiDrawIndirect`. Semantics notes for the shader side (dxil-spirv):
D3D12 `SV_InstanceID`/`SV_VertexID` exclude the start offsets, as Vulkan
`gl_InstanceIndex` includes them (`gl_InstanceIndex - gl_BaseInstance`).
Pipeline kind must match the record kind: assert `raster` for 0/1/10,
`compute` for 2/105 (`IndirectCall.raster` from `IndirectLog`).

Synchronisation: the arguments are usually written by compute in the same
frame: `srcStage COMPUTE | TRANSFER, srcAccess SHADER_WRITE | TRANSFER_WRITE ->
dstStage DRAW_INDIRECT, dstAccess INDIRECT_COMMAND_READ` before the first
execution after a writer. The title already issues barriers
(`barrier_groups`); map the global/buffer barriers (sync/access masks are in
`GroupBarrier`) and add INDIRECT_COMMAND_READ whenever the destination access
includes the D3D12 "indirect argument" bit.

### 4.2 Safety: keep the clamp (this is the one real piece of work)

Do not let the GPU consume title argument memory raw: 91 of the 350 non-empty
first records in present 3 are garbage, and live the title relies on the
clamp (`indirect.rs` doc). Implement a compute clamp like `boxon-gpu`'s, in
Vulkan:
- Scratch buffer `S` (device-local, `INDIRECT_BUFFER | STORAGE_BUFFER`), 32-byte
  slots (`batch::SLOT`).
- Clamp shader (port `indirect/batch.rs` SOURCE; GLSL/Slang or hand-written
  SPIR-V): per job: source buffer, kind, record offset, destination slot;
  draw: `vertices >= 1<<23 -> 0`, `instances = min(instances, (1<<26) /
  max(vertices,1))`; indexed likewise on indices; dispatch: x <= 1<<20,
  y,z <= 65,535, x*y*z within 2^20 groups ... (keep their constants: on RADV
  x up to 2^32 is legal, the title needs 67,440); mesh: groups <= 65,535
  (Vulkan mesh limit) and x*y*z <= 4,194,304; per-list work budget 2^27
  (saturating) so thousands of garbage records cannot run for seconds.
- Placement: one batched clamp pass per "argument epoch": from the first
  ExecuteIndirect after any barrier/dispatch that may write arguments until
  the next such write; jobs are appended while recording (table in a
  host-visible buffer, count in the first dword) and the pass is recorded
  before the first execution that uses it (exactly `boxon-gpu`'s scheme; windows
  of 16..64 records ahead are an optimisation, skip at first).
- Barriers: `COMPUTE shader write -> DRAW_INDIRECT read` after the clamp;
  the scratch stays readable until the next clamp into it.
- First version without the clamp: acceptable only for replays of present 3
  passes whose records were checked plausible with `frame-indirect` (all
  non-empty records of Draw/DrawIndexed/Dispatch/DispatchSingle/Mesh listed
  above are small); then add the clamp before running anything with a live GPU
  write path.

### 4.3 Per-draw state: nothing special

The backend already receives `set_pipeline`, `set_root_constants`,
`set_root_table`, `set_root_view` between ExecuteIndirect calls. Each
ExecuteIndirect is one draw: bind pipeline (cache by `PipelineId`), push the
root constants as the translated shader's user-data block (`b0`/push
constants), bind descriptors, then the indirect draw. 0.8 constant updates, 2
table updates and 0.65 pipeline changes per call (raster means) is the load:
use dynamic state for viewport/scissor/stencil ref/blend constants/depth
bounds and a pipeline cache keyed by (pipeline object, target formats,
topology); do not rebuild per call.

### 4.4 Counts (present 3), for sizing

957 indirect calls, 432 raster / 525 compute; 43 argument buffers; 467
distinct pipelines; 138 mesh dispatches (needs `VK_EXT_mesh_shader`, present
on RADV; DXIL mesh shaders through dxil-spirv). Biggest raster passes (from
`frame-passes`): #264 (131 indirect draws, 3 colour targets + depth), #363 (64,
depth only), #499 (180, HDR colour + uint target + depth).

### 4.5 Open items

- **Rect lists:** topology 17 draws (3 vertices per rectangle) rely on a
  geometry stage on D3D12 (`p.rects`). Vulkan has no rect-list primitive; the
  translator must expand to a triangle strip (4 vertices) or emulate in the
  vertex shader (`gl_VertexIndex` -> corner), and then the indirect record's
  `vertices = 3` must become 4 (per record, so it needs the clamp pass to
  rewrite it: add a `kind` flag to the job table).
- Argument buffers written by the title's compute passes: the replay must run
  those passes first (they are earlier passes in the pass graph: see
  `frame-passes`) for the records to exist; recorded memory alone is stale.
- Draw ID: not needed (no per-draw expansion). If a later capture uses
  signatures with `CONSTANT` arguments, use DGC (see 4).

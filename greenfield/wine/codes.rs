// Shared by umem-unix and umem-pe (include!): call codes and the argument block.
// Every unix call takes a pointer to one `Call`: six inputs, six outputs, a return value
// (0 = ok, 1 = "nothing to do" where noted, negative = error; see OP_LAST_ERROR).

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Call {
    pub a: [u64; 6],
    pub o: [u64; 6],
    pub ret: i64,
}

/// o0 = Linux pid, o1 = tid, o2 = entries in this library's call table. Wine does not bounds-check
/// a call code, so check o2 before a call the library may predate (0: older than `OP_GPU_REPORT`).
pub const OP_HELLO: u32 = 0;
/// a0 = domain (2 GTT, 4 VRAM), a1 = size; ret = dma-buf fd (raw amdgpu, no umem involved).
pub const OP_CREATE_BO: u32 = 1;
/// a0 = fd, a1 = offset, a2 = len, a3 = at; ret = address.
pub const OP_MAP_FD: u32 = 2;
/// a0 = fd.
pub const OP_CLOSE_FD: u32 = 3;
/// a1 = vram_limit (0 = none), a2 = chunk_size (0 = default), a4 = pointer to the GPU selector (UTF-8,
/// umem `Config::gpu`: boxon.toml `[gpu] device` or `BOXON_GPU`, resolved by the PE side), a5 = its length
/// (a4 = 0: none given; the unix side reads `BOXON_GPU` itself). o0 = device bias (0 until the first window
/// is made), o1 = 1 if capture/replay. (a0 bit 0 and a3 chose the sparse mode and its bias until flatimpl.)
pub const OP_INIT: u32 = 4;
/// a0 = kind (0 Vram, 1 GttCached, 2 GttWriteCombined), a1 = addr, a2 = len, a3 = prot (0 none, 1 r, 2 rw).
/// o0 = block id, o1 = kind placed, o2 = device address, o3 = VkBuffer, o4 = VkDeviceMemory, o5 = buffer offset.
pub const OP_COMMIT: u32 = 5;
/// Same, but a0 = Xbox attributes; ret 1 = CPU-only attributes (nothing allocated).
pub const OP_COMMIT_ATTR: u32 = 6;
/// a0 = block, a1 = offset, a2 = len, a3 = at.
pub const OP_VIEW: u32 = 7;
/// a0 = at, a1 = len. a2 bit 0: unview nothing, only tell umem's timeline (`UMEM_TIMELINE`) that a
/// remap of the PE side failed and left `[at, at + len)` unmapped (xmem.rs, memtimeline).
pub const OP_UNVIEW: u32 = 8;
/// a0 = block.
pub const OP_DECOMMIT: u32 = 9;
/// a0 = addr, a1 = len, a2 = prot.
pub const OP_PROTECT: u32 = 10;
/// a0 = kind, a1 = size, a2 = chunk size. o0 = pool.
pub const OP_POOL_CREATE: u32 = 11;
/// a0 = pool, a1 = offset, a2 = len, a3 = at, a4 = kind for the chunks this view backs (0: the pool's, else kind + 1).
/// a5 [`POOL_VIEW_HOST_RANGE`]: `at` is the caller's own window over the pool, never a title address (umem `host_range`);
/// a5 [`POOL_VIEW_GPU_ONLY`]: bound for the GPU only, nothing mapped for the CPU (umem `pool_view_gpu_only`).
/// a5 [`POOL_VIEW_GPU_ONLY_BATCH`]: batched GPU-only pool ops (`a1 = *const GpuPoolOp`, `a2 = count`).
/// a5 [`POOL_VIEW_CPU_BATCH`]: batched CPU-mapped pool ops (`a1 = *const GpuPoolOp`, `a2 = count`, optional `POOL_VIEW_HOST_RANGE`).
/// a5 [`POOL_VIEW_CPU_ONLY`]: with a single view or a `POOL_VIEW_CPU_BATCH`: not bound in the title window (umem `pool_view_cpu_only`).
pub const OP_POOL_VIEW: u32 = 12;
/// `OP_POOL_VIEW` a5 bit: `at` is the caller's own window over the pool, never a title address (umem `host_range`).
pub const POOL_VIEW_HOST_RANGE: u64 = 1 << 0;
/// `OP_POOL_VIEW` a5 bit: a view in one of the title's GPU-only view spaces (console protection 0x800).
pub const POOL_VIEW_GPU_ONLY: u64 = 2;
/// `OP_POOL_VIEW` a5 bit: batched GPU-only pool ops (`a1 = *const GpuPoolOp`, `a2 = count`).
pub const POOL_VIEW_GPU_ONLY_BATCH: u64 = 4;
/// `OP_POOL_VIEW` a5 bit: batched CPU-mapped pool ops (`a1 = *const GpuPoolOp`, `a2 = count`).
pub const POOL_VIEW_CPU_BATCH: u64 = 1 << 3;
/// `OP_POOL_VIEW` a5 bit (#236): the view (or every op of a `POOL_VIEW_CPU_BATCH`) is in one of the title's CPU-only
/// view spaces (console protection without a GPU bit): mapped for the CPU, not bound in the title window
/// (umem `pool_view_cpu_only`). Not with `POOL_VIEW_GPU_ONLY` / `POOL_VIEW_GPU_ONLY_BATCH`.
pub const POOL_VIEW_CPU_ONLY: u64 = 1 << 4;

/// One pool op in a `POOL_VIEW_GPU_ONLY_BATCH` or `POOL_VIEW_CPU_BATCH` call (`offset == u64::MAX`: unview `[at, at + len)`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GpuPoolOp {
    pub offset: u64,
    pub len: u64,
    pub at: u64,
    pub want: u64,
}
/// a0 = pool, a1 = offset, a2 = len.
pub const OP_POOL_RELEASE: u32 = 13;
/// a0 = pool.
pub const OP_POOL_DESTROY: u32 = 14;
/// a0 = pool, a1 = offset; ret = kind of the backing chunk, or -1 (not backed yet).
pub const OP_POOL_KIND: u32 = 15;
/// a0 = cpu address; ret 1 = not mapped. o0 = VkBuffer, o1 = offset, o2 = device address, o3 = bytes remaining.
pub const OP_LOCATE: u32 = 16;
/// o0 = spills, o1 = chunks created, o2 = chunks freed, o3 = device bias (known after the first commit).
pub const OP_STATS: u32 = 17;
/// a0 = kind. o0 = heap budget, o1 = heap usage, o2 = held, o3 = used.
pub const OP_BUDGET: u32 = 18;
/// GPU copy (vkCmdCopyBuffer) between two CPU addresses: a0 = src, a1 = dst, a2 = len.
pub const OP_GPU_COPY: u32 = 19;
/// GPU fill: a0 = dst cpu address, a1 = len, a2 = value.
pub const OP_GPU_FILL: u32 = 20;
/// a0 = pointer to a buffer, a1 = capacity; ret = bytes written (the last error text of this process).
pub const OP_LAST_ERROR: u32 = 21;
/// vkback live (vkback-unix only): a0 = pointer to a batch of events (events.bin layout without the
/// magic), a1 = bytes. Copied and queued for the renderer thread. o0 = bytes queued after it.
pub const OP_LIVE_EVENTS: u32 = 22;
/// o0 = bytes queued, o1 = batches handled, o2 = 1 if the renderer stopped (panic).
pub const OP_LIVE_STATS: u32 = 23;
/// vkback live standalone (`BOXON_VKBACK=2`, vkback-unix only): a0 = pointer to u64[2 * a1]
/// (fence, value) pairs the GPU has reached; waits up to a2 ms for one. ret = pairs written. A pair
/// whose first word is one of the `DONE_*` tags is no fence: work the PE side does at that point,
/// in order, before the fences after it. (The `DONE_LAND` tag, readbacks landed by the CPU
/// into memory umem did not back, is gone with that path: memtimeline 2026-11-29.)
pub const OP_LIVE_DONE: u32 = 24;
/// `OP_LIVE_DONE` tag: write the GPU clock (the D3D12 path's) at the address in the second word.
pub const DONE_STAMP_GPU: u64 = u64::MAX;
/// `OP_LIVE_DONE` tag: write the system clock at the address in the second word.
pub const DONE_STAMP_SYSTEM: u64 = u64::MAX - 1;
/// vkback live (vkback-unix only): a0 = pointer to u64[2 * a1] (title address, length) ranges the
/// PE side is to guard for texture writes (length bit 63: stop guarding); ret = pairs written.
pub const OP_LIVE_GUARDS: u32 = 25;
/// a0 = address, a1 = length: ret = 1 if part of it is VRAM or write-combined GTT (a CPU read
/// there runs at 0.02-0.16 GB/s), 0 otherwise. The PE side's checked entry point for its reads.
pub const OP_CPU_READ_SLOW: u32 = 26;
/// vkback live standalone (vkback-unix only): the title's window. a0 = its X window (winex11's
/// `__wine_x11_whole_window` property), a1 = the HWND, a2/a3 = client width/height (for the log).
pub const OP_LIVE_WINDOW: u32 = 27;
/// vkback live (vkback-unix only), page mappings in queue order (vkback maporder.rs): a0 = the
/// `CopyPageMappingsBatchX` call's event sequence number, a1 = pointer to u64[2 * a2] destination
/// (address, length) ranges, a3 = what: `REMAP_DEFERRED` (registered; mapped once released, ret 1 =
/// refused, map now), `REMAP_APPLYING` (it is about to be mapped; a1/a2 unused).
pub const OP_LIVE_REMAP: u32 = 28;
pub const REMAP_DEFERRED: u64 = 0;
pub const REMAP_APPLYING: u64 = 2;
/// The PE remapper's wait (vkback maporder.rs `take_released`): a3 = every number up to it is mapped
/// (0: none yet); a0 = pointer to `u64[a1]` for released numbers, waits up to a2 ms for one. ret = numbers
/// written.
pub const OP_LIVE_REMAPS: u32 = 29;
/// vkback live (vkback-unix only): a hotkey went down. a0 = its Windows virtual-key code (the PE
/// side's input poll thread sends F1-F12 only); vkback hotkey.rs maps keys to actions. ret 0.
pub const OP_LIVE_HOTKEY: u32 = 30;
/// vkback live (vkback-unix only): the PE side's note of one title present for the frame flight
/// recorder (vkback frec.rs). a0 = present number (counted as the renderer counts them). a1..a5 each pack
/// two counters (frame_note.rs `note_pack`: low 32 bits, high 32 bits): a1 = us since the title's previous
/// Present | the title's mapping calls' us (`mapus`), a2 = heap-sync us (all threads) | the title's wait
/// for the mapping lock, us (`maplockus`), a3 = DirectStorage requests | the title's wait for the change
/// of mapping, us (`mapwrus`), a4 = DirectStorage KiB | us the page-mapping copies held the mapping lock
/// (`remapus`), a5 = shader translations that missed the PE cache | us in the title's DirectStorage entry
/// points (`dsus`). ret 0; never waits.
pub const OP_LIVE_FRAME: u32 = 31;
/// vkback live (vkback-unix only): in-game quality overlay input & live config sync.
/// a0 = command (0 = sync, 1 = nav action in a1, 2 = storage path ptr in a1 / len in a2).
/// o0 = 1 if overlay open, o1 = live render scale f32 bits (0 = default), o2 = live fps limit (u32::MAX = default), o3 = upscaler kind (0 = default).
pub const OP_LIVE_OVERLAY: u32 = 32;
/// The GPU list and the device the engine would choose (umem gpusel `report`), for `boxon config`
/// (vkback-unix only; check `OP_HELLO` o2 first). a0 = pointer to a buffer, a1 = its capacity, a2 = pointer
/// to the GPU selector (UTF-8; 0 = none given, read `BOXON_GPU`), a3 = its length, a4 = 1 for JSON, else
/// text. ret = the report's length in bytes (written only when it fits: call again with a bigger buffer),
/// negative = error (OP_LAST_ERROR). Removes `DRI_PRIME` and `MESA_VK_DEVICE_SELECT*` from the process
/// environment first so the list is complete: call it only in a process that runs no title.
pub const OP_GPU_REPORT: u32 = 33;
/// vkback live (vkback-unix only, #194): a0 = pointer to `u64[2 * a1]` `(start, len)` clean-texture
/// VRAM demotion requests queued by `vkback::demote::plan_vram_demotion`; ret = pairs written.
pub const OP_LIVE_DEMOTE_TAKE: u32 = 34;
/// vkback live (vkback-unix only, #194, batched #235), by `a2`: `2` / `3` begin / end a renderer pause
/// (`ret = 1`: held), `4` submits one migration batch (`a0` = pointer to `u64[2 * a1]` `(start, len)`
/// pairs, `a3` = class: `0` demote to `Kind::GttWriteCombined`, `1` compact into denser VRAM chunks;
/// one DMA command buffer, no wait; `ret` = bytes it copies), `5` completes the class's batch (`a3`):
/// waits its one fence, rebinds and retires per range; `ret` = bytes moved. Negative on error. The
/// caller holds the pause across `4` and runs `4` then `5` inside an active
/// `title_memory_remapping()` / `migrate_freeze` fence.
pub const OP_UMEM_MIGRATE: u32 = 35;
/// vkback live (vkback-unix only, #217): the title's `XDisplayTryEnableHdrMode` (vkback `hdr::title_query`;
/// the first answer is latched, the first call may take a display probe of a few ms). No inputs.
/// o0 = `XDisplayHdrModeResult` (1 enabled, 2 disabled), o1 / o2 / o3 = f32 bits of
/// `minToneMapLuminance` / `maxToneMapLuminance` / `maxFullFrameToneMapLuminance` (nits; 0 when
/// disabled). ret 0. Check `OP_HELLO` o2 first.
pub const OP_LIVE_HDR: u32 = 36;
/// Entries of vkback-unix's call table (every call above).
pub const LIVE_OP_COUNT: usize = OP_LIVE_HDR as usize + 1;
/// Entries of umem-unix's call table: OP_HELLO..=OP_LAST_ERROR; the OP_LIVE_* calls are vkback-unix's
/// only. Both counts derive from the last call of their table, and each table's array type
/// (`[Entry; N]`) makes a missing or extra entry a build error. (OP_COUNT 27 was hand-kept,
/// counted the first two live calls, and broke umem-unix's build.)
pub const UMEM_OP_COUNT: usize = OP_LAST_ERROR as usize + 1;
const _: () = assert!(OP_LIVE_EVENTS as usize == UMEM_OP_COUNT && UMEM_OP_COUNT < LIVE_OP_COUNT, "the live calls follow umem's");

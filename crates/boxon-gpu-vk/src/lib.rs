//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

// Without `vklive` (no consumer builds that: boxon-hle and the app enable it) the vkback-live subsystem
// (heap sync, port descriptors, write watch live notes, view-table bookkeeping, spread/cores) is built but
// nothing drives it, so its items are unused there. They are not gated item by item: that would split
// every shared struct and static along the same cfg. In the `vklive` build dead code is still denied.
#![cfg_attr(not(feature = "vklive"), allow(dead_code))]

pub mod bvh_hook;
#[cfg(feature = "diagnostics")]
pub(crate) mod census;
pub mod console;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
pub mod fence;
pub mod frame;
#[cfg(windows)]
mod sections;
#[cfg(windows)]
pub mod port_descriptors;
pub mod list;
pub mod unixgate;
pub mod object;
pub mod pipeline;
#[cfg(all(windows, feature = "vklive"))]
pub mod record;
#[cfg(all(windows, feature = "vklive"))]
pub(crate) mod vklive;
/// DirectStorage requests and bytes since the last title present (boxon-hle dstorage
/// `enqueue_request`), for the frame flight recorder (vklive.rs `frame_note`, vkback frec.rs).
pub static FRAME_IO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// What the title's mapping calls cost since the last title present, microseconds, for the frame flight
/// recorder (boxon-hle `vk_hle/physlock.rs`; swapped by vklive.rs `frame_note`, `frec` `mapus`, `maplockus`,
/// `mapwrus`, `remapus`): `[0]` the title's `XMemMapPhysicalPages` / `...Scatter` calls from entry to return,
/// `[1]` the title's waits for the mapping lock (`PHYSICAL`, any holder), `[2]` the title's waits for the change
/// of mapping (`title_memory_remapping`), `[3]` the time the GPU's page-mapping copies (the PE remapper) held
/// `PHYSICAL`. Always on (relaxed atomic adds on the mapping paths).
pub static FRAME_MAP: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Microseconds in the title's DirectStorage entry points (`submit`, `enqueue_request`, `enqueue_status`,
/// `is_complete`) since the last title present, the same (`frec` `dsus`).
pub static FRAME_DS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pool pages one group of the page-mapping copies and scatter maps may hold the title's mapping lock for
/// (`BOXON_MAP_POOL_GROUP`; default `0` = uncapped per U22, positive cap e.g. `512` opts in). Read once.
///
/// // INVARIANT (#231): when `BOXON_MAP_POOL_GROUP` is positive, a group is bounded in pool pages as well as
/// in non-pool pages (`GROUP`, 64), and between groups the lock is dropped and a waiter let in
/// (xmem.rs `map_aliases`, `scatter`).
pub fn map_pool_group() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let n = boxon_core::env::var("BOXON_MAP_POOL_GROUP").and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        tracing::info!(pool_group = n, "title mapping: pool pages per group under the mapping lock (BOXON_MAP_POOL_GROUP; 0 = uncapped)");
        n
    })
}
/// Heap-sync microseconds since the last title present (`descriptor::sync_heaps`, all threads), the same.
#[cfg(windows)]
pub(crate) static FRAME_SYNC_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(windows, feature = "vklive"))]
mod maporder;

/// boxon-hle (its input poll thread): hotkey `vk` (a Windows virtual-key code, F1-F12) went down; vkback
/// maps it to an action (greenfield/vkback hotkey.rs). Nothing without vkback live.
pub fn hotkey(vk: u8) {
    #[cfg(all(windows, feature = "vklive"))]
    vklive::hotkey(vk);
    #[cfg(not(all(windows, feature = "vklive")))]
    let _ = vk;
}

/// boxon-hle: send an overlay navigation/toggle action (`OP_LIVE_OVERLAY`), returning whether the overlay is open.
pub fn overlay_nav(action: u64) -> bool {
    #[cfg(all(windows, feature = "vklive"))]
    return vklive::overlay_nav(action);
    #[cfg(not(all(windows, feature = "vklive")))]
    {
        let _ = action;
        false
    }
}

/// boxon-hle: pass the title's storage directory path to `vkback` for external overlay configuration.
pub fn overlay_storage(path: &str) -> bool {
    #[cfg(all(windows, feature = "vklive"))]
    return vklive::overlay_storage(path);
    #[cfg(not(all(windows, feature = "vklive")))]
    {
        let _ = path;
        false
    }
}

/// boxon-hle: sync overlay state and Tier 2 live config from `vkback`.
pub fn overlay_sync() {
    #[cfg(all(windows, feature = "vklive"))]
    vklive::overlay_sync();
}

/// boxon-hle (#217): the title's `XDisplayTryEnableHdrMode` as vkback decides it (`vkback::hdr`, through
/// `OP_LIVE_HDR`): `(XDisplayHdrModeResult, [min, max, max full-frame tone-map luminance in nits])`.
/// `None` without vkback live (nothing could present HDR10 then).
pub fn hdr_mode() -> Option<(u32, [f32; 3])> {
    #[cfg(all(windows, feature = "vklive"))]
    return vklive::hdr_mode();
    #[cfg(not(all(windows, feature = "vklive")))]
    None
}

/// boxon-hle: the title made its top-level window `hwnd`; vkback presents into it.
pub fn title_window_made(hwnd: usize) {
    #[cfg(all(windows, feature = "vklive"))]
    vklive::title_window_made(hwnd);
    #[cfg(not(all(windows, feature = "vklive")))]
    let _ = hwnd;
}
#[cfg(any(test, all(windows, feature = "vklive")))]
mod present_planes;
pub mod query;
pub mod queue;
pub mod resource;
pub mod root;
mod root_blob;
#[cfg(windows)]
mod safecopy;

/// Reads title memory at `src` into `dst` without faulting; false if a page of it cannot be read
/// (never mapped, or unmapped or freed meanwhile by the title). For readers of title memory that
/// run off the title's threads and outlive the call that named it: the audio DSP's impulse
/// response preparation (`boxon-hle` `dsp::prep`, #219).
#[cfg(windows)]
pub fn read_title_memory(src: *const u8, dst: &mut [u8]) -> bool {
    safecopy::read_into(src, dst)
}
pub mod sampler_feedback;
#[cfg(windows)]
mod spread;
#[cfg(windows)]
mod cores;
pub mod shader_cache;
pub mod signature;
mod switch;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(any(windows, test))]
mod upload_wait;
#[cfg(windows)]
mod watch;

#[cfg(windows)]
pub use upload::gpu_memory_by as upload_gpu_memory_by;

/// Title addresses the GPU reaches lie below `1 << TITLE_ADDRESS_BITS`.
pub const TITLE_ADDRESS_BITS: u32 = boxon_vkshader::emit::TITLE_ADDRESS_BITS;

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// What a caught panic carried, as text (for the log of a helper thread
/// that catches one).
#[cfg(windows)]
pub(crate) fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "(no message)".to_owned()
    }
}


/// boxon-hle (xmem's page remaps): `n` more of counter `which` on the vkback stats line
/// (0 page ops asked, 1 of them the page already there and skipped, 2 CopyPageMappings calls,
/// 3 their pages, 4 of those pages kind 1, one pool page shown at many addresses).
#[cfg(all(windows, feature = "vklive"))]
pub fn count_page_ops(which: usize, n: u64) {
    if let Some(c) = vklive::PAGE_OPS.get(which) {
        c.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(windows)]
pub use sections::{
    title_memory_section, title_memory_section_gone, title_memory_view, title_memory_views_batch,
};
#[cfg(windows)]
pub use watch::{
    kernel_writing, lock_waits, title_gpu_only_mapped, title_gpu_only_mapped_batch,
    title_memory_allocated, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapped_batch, title_memory_remapping, title_memory_splitting,
    title_memory_streamed, title_memory_streamed_batch, title_memory_unmapping,
    title_memory_unmapping_batch, title_memory_written,
    title_placeholder_reserved, title_umem_mapped, title_umem_mapped_batch,
    writing as kernel_will_write,
};

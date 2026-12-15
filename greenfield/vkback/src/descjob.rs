//! Descriptor bytes made aside: the port of boxon-gpu-vk's heap sync thread (descriptor/sync.rs
//! `begin_sync_heaps` / `SyncedHeaps`, `sync_aside`: the per-slot `HostHeap::make_at` work of a
//! submission on a thread of its own, beside the preparing, waited for before the lists go to the
//! queue).
//!
//! `write_view` is split in two. The state part (what the slot shows: `slot_set`, `show_image`,
//! twins, exact homes, the stride table's `buffer_slots` and `view_addr`, placed images made,
//! superseded or refused, `uncache`) stays on the renderer, in slot order. The bytes part becomes
//! a [`Job`]: a descriptor written as given, a slot nulled in every binding, or a buffer view to
//! locate in umem's lookup (`locate_span`, lock-free), cut (`view_range`) and make with
//! vkGetDescriptorEXT. While an Execute's index slots are written (`aside_begin` ..
//! `aside_hand_off`) the jobs are collected; the helper thread runs them while the renderer
//! records the Execute's lists. Every write the renderer makes after that (in-list slots,
//! supersedes, whatever comes between Executes) is collected behind them and goes to the helper
//! as the next batch with the next submission (`flush_held`, every submission goes through it),
//! so the descriptor buffer gets the writes in the renderer's order. The submission thread waits
//! for the helper's round before vkQueueSubmit (`Ticket`); the renderer waits (`aside_join`) only
//! without a submission thread, when the descriptor buffers change, and at teardown. A first try
//! that joined on the renderer at `flush_held` gained little: an Execute records ~0.6 ms after
//! its index slots, the helper took 2.3 ms (perf-8 n1: 9 ms a present waited).
//!
//! The order rule: from the first hand-off on, nothing is written straight into the mapped
//! buffers until a join (`Aside::collecting` goes off only in `aside_join`). The jobs hold bytes
//! made earlier (a snapshot), so a later write that ran ahead of the helper would be overwritten
//! by the batch's older bytes for the same slot. Until 2026-11-28 a submission turned collecting
//! off (`aside_send(false)`), and a setup flush in the middle of an Execute (the fill ring or the
//! setup job full while textures stream in) left the rest of that Execute's slot writes to
//! overtake the helper (audit A0: 619 jobs and 4,282 byte writes in 135 s). boxon-gpu-vk
//! needs no such rule: its sync thread and its recording threads each make a host slot from the
//! title's record as it is at that moment, under the slot's lock (`HostHeap::mirror`,
//! descriptor/host.rs:3131, `self.made.lock(index)` at 3170), so whoever writes last writes the
//! newest. vkback's jobs are not made from the record at run time, so the order is kept by one
//! stream instead; joining the helper before each direct write would keep it too, but puts the
//! helper's time back on the renderer in exactly the Executes that stream textures.
//!
//! Guards carried over from boxon-gpu-vk: the work is done before the submission that reads it
//! (`SyncedHeaps::drop` waits for the round); nothing of the recording reads the bytes (as there:
//! "nothing of the preparing looks at them"). Left out: boxon-gpu-vk's early rounds
//! (`BOXON_HEAP_SYNC_EARLY`): vkback gets the slots with the Execute, there is nothing to make
//! before it. Image descriptors are made on the renderer (the job holds their bytes): an image
//! view is destroyed by the renderer, a job holding only its handle could outlive it.
//!
//! Only with direct descriptors (`use_direct_descriptors`: the CPU writes the descriptor buffer in
//! place) and batched submission. `VKB_DESC_ASIDE=0`: every job runs at once on the renderer, as
//! before.
//!
//! `VKB_SRV_SHADOW` (#312, default-on, `0` disables): `Ctx::buf_view` may substitute a stable
//! ReBAR mirror for the device address of a read-only SRV storage/texel view
//! (`srvshadow::SrvShadowCache`). The job's bytes are made either on the helper thread or inline;
//! the cache refreshes its L2 exclusion bitsets and `ReadSnap` in `desc_ctx` and tracks bound
//! slots via lockless `slot_owner` + stack `MirrorLocal`. Only `buf_blob`'s address changes;
//! `VIEW_ADDRESSES` keeps the guest VA.

use crate::*;
use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Release}};
use std::sync::{Arc, Condvar, Mutex};

pub(crate) const JOB_BYTES_MAX: usize = 32;

/// The located part of a buffer view (`write_buffer` after its stride table, address-0 and
/// alignment checks).
#[derive(Clone, Copy)]
pub(crate) struct BufJob {
    pub index: u32,
    /// 0 SRV, 1 UAV (ignored for a CBV).
    pub kind: u8,
    pub cbv: bool,
    /// The raw twin (`write_twin`): buffer views, not CBVs.
    pub twin: bool,
    pub addr: u64,
    pub len: u64,
    /// The texel form (`write_texel`): SRV or UAV, DXGI format.
    pub texel: Option<(bool, u32)>,
    /// The slot's t255 stride entry, written with its view address (`addr`, 0 for a CBV) into
    /// the stride table (`write_buffer`): one job, not two byte jobs beside this one.
    pub entry: Option<u32>,
    /// True when overwriting an image slot so bindings `0..=1` are nulled in the same shard job.
    pub clear_img: bool,
}

#[derive(Clone, Copy)]
pub(crate) enum Job {
    /// Bytes at an offset of buffer `sel` (0 resources, 1 samplers, 2 stride table).
    Bytes { sel: u8, len: u8, off: u64, data: [u8; JOB_BYTES_MAX] },
    /// Null descriptors in every binding of the slot and its raw twin (`write_null_slot`),
    /// optionally zeroing its t255 stride and view-address entries and clearing image bindings
    /// `0..=1` (`clear_img`) in the same job.
    Null { index: u32, zero_stride: bool, clear_img: bool },
    /// Zeroes a slot's t255 stride and view-address entries in buffer `sel = 2` (Buf -> Tex transition).
    ZeroStride { index: u32 },
    Buf(BufJob),
}

// INVARIANT (#197): Keep `Job` at 48 bytes (down from 80B) so 6.5M jobs/60f copy 40% less memory.
const _: () = assert!(std::mem::size_of::<Job>() == 48);

impl Job {
    #[inline(always)]
    pub(crate) fn push_bytes(dst: &mut Vec<Job>, sel: u8, off: u64, bytes: &[u8]) {
        if bytes.len() <= JOB_BYTES_MAX {
            let mut data = [0u8; JOB_BYTES_MAX];
            data[..bytes.len()].copy_from_slice(bytes);
            dst.push(Job::Bytes { sel, len: bytes.len() as u8, off, data });
        } else {
            for (i, chunk) in bytes.chunks(JOB_BYTES_MAX).enumerate() {
                let mut data = [0u8; JOB_BYTES_MAX];
                data[..chunk.len()].copy_from_slice(chunk);
                dst.push(Job::Bytes { sel, len: chunk.len() as u8, off: off + (i * JOB_BYTES_MAX) as u64, data });
            }
        }
    }
}

/// What a buffer job found.
#[derive(PartialEq, Eq)]
pub(crate) enum Located {
    Yes,
    /// Over memory that is not committed: nulled.
    Uncommitted,
    /// Nothing left after the cut: nulled.
    Short,
}

/// The kind a buffer view over memory umem does not back is counted as (one place for the
/// renderer's `write_buffer` and the jobs made aside): readable memory (CPU-attribute allocations,
/// which would need boxon-gpu-vk's shadow copy) or no memory at all (stale words, unfilled
/// descriptors: boxon-gpu-vk `buffer_srv` finds no shadow and nulls them too; parity-4 7edb71ad).
pub(crate) fn uncommitted_kind(addr: u64) -> &'static str {
    if crate::live::peek_small(addr, &mut [0u8; 4]) {
        "buffer view over memory umem does not back (CPU memory, null)"
    } else {
        "buffer view over no memory (null)"
    }
}

/// A job that found its memory not committed (`Located::Uncommitted`): counted by kind, with the
/// view's address, length and slot (`where`: made aside, collected).
fn note_uncommitted(notes: &mut Notes, j: &Job, at: &str) {
    if let Job::Buf(b) = j {
        let what = if b.cbv { "CBV" } else if b.kind == 0 { "SRV" } else { "UAV" };
        let tl = umem::timeline::hole("buffer view over no title memory (made aside)", b.addr);
        notes.note(uncommitted_kind(b.addr), || format!("{what} {:#x} len {} slot {} ({at}) {tl}", b.addr, b.len, b.index));
    }
}

/// Issues found off the renderer, merged into `issues` later (`aside_begin`).
#[derive(Default)]
pub(crate) struct Notes(Vec<(&'static str, u64, String)>);

impl Notes {
    pub fn note(&mut self, cat: &'static str, ex: impl FnOnce() -> String) {
        match self.0.iter_mut().find(|e| std::ptr::eq(e.0, cat)) {
            Some(e) => e.1 += 1,
            None => self.0.push((cat, 1, ex())),
        }
    }

    fn add(&mut self, other: Notes) {
        for (k, c, d) in other.0 {
            match self.0.iter_mut().find(|e| std::ptr::eq(e.0, k)) {
                Some(e) => e.1 += c,
                None => self.0.push((k, c, d)),
            }
        }
    }
}

/// What the bytes part needs of the backend: fixed once descriptors are direct.
pub(crate) struct Ctx {
    /// Mapped pointers of the resource and sampler descriptor buffers and the stride table.
    ptr: [usize; 3],
    boff: [u64; 7],
    dsz: [u64; 7],
    /// Slots per binding (`desc_counts`).
    cnt: [u32; 7],
    null: [Blob; 7],
    dbx: ash::ext::descriptor_buffer::Device,
    /// maxStorageBufferRange, maxUniformBufferRange, maxTexelBufferElements.
    lim: [u64; 3],
    /// Sparse title-memory window `(buffer, base_device_address)` when active (`1 << 37` bytes,
    /// `residencyNonResidentStrict`), cached once in `desc_ctx` (#298).
    title_win: Option<(vk::Buffer, u64)>,
    /// Default-on stable-SRV ReBAR shadow cache (#312); `None` when `VKB_SRV_SHADOW=0`.
    srv: Option<std::sync::Arc<crate::srvshadow::SrvShadowCache>>,
    /// Immutable 64-shard snapshot paired with `srv` for lockless worker lookups (#312).
    srv_snap: Option<std::sync::Arc<crate::srvshadow::ReadSnap>>,
}

/// Size of `umem`'s contiguous sparse title-memory window (`128 GiB`).
const TITLE_WIN_SIZE: u64 = 1u64 << 37;

/// Resolves a buffer view's GPU location, falling back to `umem`'s contiguous sparse title window
/// (`win_da + addr`, `residencyNonResidentStrict`) when `locate_span` misses an in-window guest VA
/// (`[0x10000, TITLE_WIN_SIZE)`) or truncates `remaining` at an unmapped trailing page (#298).
// INVARIANT (#298): Never permanently null or truncate an in-window buffer descriptor slot during
// a streaming/remap race when the sparse title window is active; unbound sparse pages read 0 and
// drop writes fault-free until `vkQueueBindSparse` binds the page, after which the descriptor
// immediately sees live data with zero descriptor rewrite.
pub(crate) fn resolve_sparse_buf_loc(
    located: Option<umem::GpuLocation>,
    title_win: Option<(vk::Buffer, u64)>,
    addr: u64,
    len: u64,
) -> Option<umem::GpuLocation> {
    match located {
        Some(mut loc) => {
            if let Some((win_buf, _)) = title_win
                && loc.buffer == win_buf
                && addr < TITLE_WIN_SIZE
                && loc.remaining < len
            {
                loc.remaining = TITLE_WIN_SIZE - addr;
            }
            Some(loc)
        }
        None => {
            let (win_buf, win_da) = title_win?;
            if (0x10000..TITLE_WIN_SIZE).contains(&addr) {
                Some(umem::GpuLocation {
                    buffer: win_buf,
                    offset: addr,
                    device_address: win_da + addr,
                    remaining: TITLE_WIN_SIZE - addr,
                })
            } else {
                None
            }
        }
    }
}

/// `binding`: 2 UTB, 3 STB, 4/5 SSBO, 6 UBO. `addr` 0 gives the null descriptor.
pub(crate) fn buf_blob(dbx: &ash::ext::descriptor_buffer::Device, dsz: &[u64; 7], binding: u32, addr: u64, range: u64, format: vk::Format) -> Blob {
    let ai = vk::DescriptorAddressInfoEXT::default().address(addr).range(range).format(format);
    let (ty, data) = match binding {
        2 => (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, vk::DescriptorDataEXT { p_uniform_texel_buffer: &ai }),
        3 => (vk::DescriptorType::STORAGE_TEXEL_BUFFER, vk::DescriptorDataEXT { p_storage_texel_buffer: &ai }),
        4 | 5 => (vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorDataEXT { p_storage_buffer: &ai }),
        _ => (vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorDataEXT { p_uniform_buffer: &ai }),
    };
    let mut out = Blob::new(dsz[binding as usize]);
    let g = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
    unsafe { dbx.get_descriptor(&g, &mut out) };
    out
}

type Sink<'a> = dyn FnMut(u8, u64, &[u8]) + 'a;

fn write_desc(boff: &[u64; 7], dsz: &[u64; 7], cnt: &[u32; 7], out: &mut Sink, binding: u32, index: u32, blob: &[u8]) {
    // As `queue_desc`: not past the binding's slots (counted, desccheck.rs).
    if !crate::desccheck::check_slot(binding, index, cnt[binding as usize]) {
        return;
    }
    out(0, boff[binding as usize] + u64::from(index) * dsz[binding as usize], blob);
}

fn write_null_slot_desc(
    boff: &[u64; 7],
    dsz: &[u64; 7],
    cnt: &[u32; 7],
    null: &[Blob; 7],
    out: &mut Sink,
    index: u32,
    clear_img: bool,
) {
    // INVARIANT (#197): Callers may pass `clear_img = false` only when both `image_slots` and
    // `uav_image_slots` are clear for `index`, guaranteeing bindings `0..=1` are already null.
    let first = if clear_img { 0 } else { 2 };
    for b in first..7u32 {
        let blob = null[b as usize];
        write_desc(boff, dsz, cnt, out, b, index, &blob);
        if (2..=5).contains(&b) {
            write_desc(boff, dsz, cnt, out, b, index + RAW_TWIN, &blob);
        }
    }
}

impl Ctx {
    fn desc(&self, out: &mut Sink, binding: u32, index: u32, blob: &[u8]) {
        write_desc(&self.boff, &self.dsz, &self.cnt, out, binding, index, blob);
    }

    /// Into the mapped buffers (direct descriptors only).
    fn write(&self, sel: u8, off: u64, bytes: &[u8]) {
        let p = self.ptr[sel as usize];
        if p != 0 {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (p as *mut u8).add(off as usize), bytes.len()) };
        }
    }

    /// Runs `job`, its bytes going to `out`.
    pub(crate) fn run(&self, job: &Job, mem: Option<&umem::Memory>, out: &mut Sink, notes: &mut Notes) -> Located {
        let mut local = crate::srvshadow::MirrorLocal::default();
        let r = self.run_with_local(job, mem, out, notes, &mut local);
        if let Some(s) = &self.srv {
            s.finish_local(&mut local);
        }
        r
    }

    /// Runs `job` inside a caller batch carrying stack-allocated [`crate::srvshadow::MirrorLocal`].
    pub(crate) fn run_with_local(
        &self,
        job: &Job,
        mem: Option<&umem::Memory>,
        out: &mut Sink,
        notes: &mut Notes,
        local: &mut crate::srvshadow::MirrorLocal,
    ) -> Located {
        match job {
            Job::Bytes { sel, len, off, data } => out(*sel, *off, &data[..*len as usize]),
            &Job::Null { index, zero_stride, clear_img } => {
                if zero_stride {
                    out(2, u64::from(index) * 4, &0u32.to_le_bytes());
                    out(2, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
                }
                self.null_slot(out, index, clear_img);
            }
            &Job::ZeroStride { index } => {
                out(2, u64::from(index) * 4, &0u32.to_le_bytes());
                out(2, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
            }
            Job::Buf(b) => {
                if let Some(e) = b.entry {
                    let va = if b.cbv { 0 } else { b.addr };
                    out(2, u64::from(b.index) * 4, &e.to_le_bytes());
                    out(2, VIEW_ADDRESSES + u64::from(b.index) * 8, &va.to_le_bytes());
                }
                return self.buf_view(b, mem, out, notes, local);
            }
        }
        Located::Yes
    }

    /// `write_null_slot`'s bytes: null descriptors in bindings `first..7` (and companion twins on
    /// `2..=5`). When `clear_img == false`, image bindings `0..=1` are skipped cleanly.
    fn null_slot(&self, out: &mut Sink, index: u32, clear_img: bool) {
        write_null_slot_desc(&self.boff, &self.dsz, &self.cnt, &self.null, out, index, clear_img);
    }

    /// `write_buffer` from `locate_span` on, then `write_twin` and `write_texel` (moved here from
    /// bufview.rs unchanged but for the sink).
    fn buf_view(
        &self,
        j: &BufJob,
        mem: Option<&umem::Memory>,
        out: &mut Sink,
        notes: &mut Notes,
        local: &mut crate::srvshadow::MirrorLocal,
    ) -> Located {
        let (index, addr, len) = (j.index, j.addr, j.len);
        crate::maporder::check(addr, len);
        let Some(loc) = resolve_sparse_buf_loc(
            mem.and_then(|m| m.locate_span(addr as usize, len)),
            self.title_win,
            addr,
            len,
        ) else {
            // Null, not the slot's previous view.
            self.null_slot(out, index, true);
            return Located::Uncommitted;
        };
        // Cut at the run and the device's limit, counted (`view_range`); nothing left: null.
        let Some(store_range) = self.view_range(notes, index, addr, len, &loc, RangeKind::Storage) else {
            self.null_slot(out, index, true);
            return Located::Short;
        };
        if j.clear_img {
            self.desc(out, 0, index, &self.null[0]);
            self.desc(out, 1, index, &self.null[1]);
        }
        // The view's descriptors, each made once: an SRV is one storage-buffer descriptor (slot), a
        // UAV the same bytes in bindings 5 and 4 (and its raw twin's, `write_twin`), a CBV a
        // uniform-buffer descriptor plus the storage-buffer one of its raw twin. Bindings 4 and 5
        // are both STORAGE_BUFFER of one size (`dsz`), so their descriptors are the same bytes.
        // INVARIANT (#312): the stride table (`VIEW_ADDRESSES`) keeps the original guest VA; only
        // the device address handed to `buf_blob` becomes the ReBAR shadow slice. `loc` stays the
        // original location for views the shadow cannot cover (UAV/CBV, partial spans, excluded pages).
        let shadow_da = match (self.srv.as_deref(), mem) {
            (Some(s), Some(m)) if !j.cbv && j.kind == 0 => s.mirror_with_snap(self.srv_snap.as_deref(), m, addr, store_range, index, local),
            _ => None,
        };
        let view_da = shadow_da.unwrap_or(loc.device_address);
        let ssbo = buf_blob(&self.dbx, &self.dsz, 4, view_da, store_range, vk::Format::UNDEFINED);
        if j.cbv {
            // (maxUniformBufferRange may be below the storage limit: its own cut.)
            let urange = self.view_range(notes, index, addr, len, &loc, RangeKind::Uniform).unwrap_or(0);
            let ubo = if urange == 0 { self.null[6] } else { buf_blob(&self.dbx, &self.dsz, 6, loc.device_address, urange, vk::Format::UNDEFINED) };
            self.desc(out, 6, index, &ubo);
            self.desc(out, 4, index + RAW_TWIN, &ssbo);
        } else if j.kind == 0 {
            self.desc(out, 4, index, &ssbo);
        } else {
            self.desc(out, 5, index, &ssbo);
            self.desc(out, 4, index, &ssbo);
        }
        if j.twin {
            // `write_twin`: the twin views the same bytes.
            self.desc(out, 4, index + RAW_TWIN, &ssbo);
            let rw = if j.kind == 1 { ssbo } else { self.null[5] };
            self.desc(out, 5, index + RAW_TWIN, &rw);
        }
        if let Some((srv, format)) = j.texel {
            // `write_texel` (the view is on 4 bytes and committed).
            // INVARIANT (#143, #162): Always write the immutable R16*_UINT companion texel view at
            // `index + RAW_TWIN` whenever writing the primary texel descriptor so `half_views`
            // shaders stay 100% on the parallel fast path without draw-time `dbuf0` mutation.
            if let Some((vf, bytes)) = fmt::dxgi(format, false) {
                let b = if srv { 2 } else { 3 };
                let twin_vf = fmt::raw_u16_twin(format)
                    .and_then(|tf| fmt::dxgi(tf, false))
                    .map_or(vf, |(f, _)| f);
                let (blob, twin_blob) = match self.view_range(notes, index, loc.device_address, len, &loc, RangeKind::Texel(bytes)) {
                    Some(range) => {
                        // The mirror was sized for the storage range; a wider texel range stays on
                        // the original device address rather than reading past the slice.
                        let tda = if range <= store_range { view_da } else { loc.device_address };
                        let primary = buf_blob(&self.dbx, &self.dsz, b, tda, range, vf);
                        let twin = if twin_vf == vf {
                            primary
                        } else {
                            buf_blob(&self.dbx, &self.dsz, b, tda, range, twin_vf)
                        };
                        (primary, twin)
                    }
                    None => (self.null[b as usize], self.null[b as usize]),
                };
                self.desc(out, b, index, &blob);
                self.desc(out, b, index + RAW_TWIN, &twin_blob);
            }
        }
        Located::Yes
    }

    /// The range a buffer view of `len` bytes at `addr` (located at `loc`, `locate_span`) is bound with: cut at the end
    /// of its run, then at the device's limit for its descriptor kind (as vkd3d-proton's resource.c:8401 and 6353).
    /// Every cut is counted (rule 5): past the run the view reads 0 (robustness2), the console's view would read the
    /// title's next bytes; past a device limit it cannot be expressed at all. `None` when nothing is left (a view
    /// shorter than one element): the caller writes a null descriptor, since a range of 0 or one widened to 4 bytes
    /// would read the next object's bytes (spans review #1, #3). The raw twin shares the view's storage descriptor.
    fn view_range(&self, notes: &mut Notes, index: u32, addr: u64, len: u64, loc: &umem::GpuLocation, kind: RangeKind) -> Option<u64> {
        let mut range = len.min(loc.remaining);
        if len > loc.remaining && !matches!(kind, RangeKind::Uniform) {
            let what = match (kind, len > 4 << 20) {
                (RangeKind::Texel(_), _) => "buffer view cut at the end of its buffer object (texel view)",
                (_, true) => "buffer view cut at the end of its buffer object (view over 4 MiB)",
                _ => "buffer view cut at the end of its buffer object",
            };
            notes.note(what, || format!("slot {index} {addr:#x}+{len:#x} kept {:#x}", loc.remaining));
        }
        let (limit, unit) = match kind {
            RangeKind::Storage => (self.lim[0], 4),
            RangeKind::Uniform => (self.lim[1], 4),
            RangeKind::Texel(b) => (self.lim[2] * u64::from(b), u64::from(b)),
        };
        if range > limit {
            notes.note("buffer view clamped to the device's range limit", || format!("slot {index} {addr:#x}+{range:#x} {kind:?} limit {limit:#x}"));
            range = limit - limit % unit;
        }
        if range < unit {
            // INVARIANT (#203): Only log post-cut sub-element truncation when the pre-cut view had >= 1 element.
            if !matches!(kind, RangeKind::Uniform) && len >= unit {
                notes.note("buffer view shorter than one element after the cut (null)", || format!("slot {index} {addr:#x}+{len:#x} run {:#x} {kind:?}", loc.remaining));
            }
            return None;
        }
        Some(range)
    }
}

enum BatchJobs {
    Flat(Vec<Job>),
    Sharded([Vec<Job>; DESC_SHARDS]),
    Chunked(Vec<[Vec<Job>; DESC_SHARDS]>),
}

impl BatchJobs {
    fn len(&self) -> usize {
        match self {
            BatchJobs::Flat(v) => v.len(),
            BatchJobs::Sharded(s) => s.iter().map(Vec::len).sum(),
            BatchJobs::Chunked(chunks) => chunks.iter().flat_map(|s| s.iter()).map(Vec::len).sum(),
        }
    }
}

/// One Execute's jobs for the helper.
struct Batch {
    ctx: Arc<Ctx>,
    mem: Option<Arc<umem::Memory>>,
    jobs: BatchJobs,
}

#[derive(Default)]
struct Shared {
    queue: std::collections::VecDeque<Batch>,
    sent: u64,
    done: u64,
    notes: Notes,
    /// The helper's time on jobs (ns) and the jobs, since the last `aside_begin`.
    busy: (u64, u64),
    /// Emptied job vectors, for the next batch.
    spare: Vec<Vec<Job>>,
    /// Emptied pre-sharded job vector arrays, for the next sharded batch.
    spare_sharded: Vec<[Vec<Job>; DESC_SHARDS]>,
    /// Microseconds submissions waited for the helper (`Ticket::wait`).
    waited: u64,
}

type Helper = Arc<(Mutex<Shared>, Condvar)>;

/// A round of the helper a submission waits for (boxon-gpu-vk `SyncedHeaps`).
pub(crate) struct Ticket(Helper, u64);

impl Ticket {
    /// Waits until the helper has run the round; the microseconds waited.
    pub(crate) fn wait(&self) -> u64 {
        let t0 = std::time::Instant::now();
        let mut s = lock(&self.0);
        while s.done < self.1 {
            s = self.0.1.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        let us = t0.elapsed().as_micros() as u64;
        s.waited += us;
        us
    }
}

/// The renderer's side (`VulkanBackend::aside`).
#[derive(Default)]
pub(crate) struct Aside {
    /// Jobs go to `jobs` instead of being run: from `aside_begin` to the join, across every
    /// batch sent in between (the order rule in the module's text).
    collecting: bool,
    /// A batch is with the helper.
    sent: bool,
    jobs: Vec<Job>,
    /// Pre-sharded queues populated directly during batched slot preparation.
    sharded: [Vec<Job>; DESC_SHARDS],
    /// Completed pre-sharded chunks transferred zero-copy from parallel slot prep workers.
    sharded_chunks: Vec<[Vec<Job>; DESC_SHARDS]>,
    /// Route incoming collected jobs directly into `sharded`.
    sharding: bool,
    /// Active caller-local batch nesting depth (`begin_aside_batch` / `flush_aside_batch`).
    batch_depth: u32,
    /// Caller-local buffer used when `begin_aside_batch` runs with `!collecting`.
    batch_local: Vec<Job>,
    ctx: Option<Arc<Ctx>>,
    helper: Option<Helper>,
    /// The helper could not be started: everything runs on the renderer.
    failed: bool,
    /// Issues of the jobs run at the join, merged at the next `aside_begin`.
    notes: Notes,
}

impl Aside {
    #[inline(always)]
    pub(crate) fn is_collecting(&self) -> bool {
        self.collecting
    }

    #[inline(always)]
    pub(crate) fn push_buf(&mut self, b: BufJob) {
        if self.sharding {
            self.sharded[(b.index as usize) & (DESC_SHARDS - 1)].push(Job::Buf(b));
        } else {
            self.jobs.push(Job::Buf(b));
        }
    }

    #[inline(always)]
    pub(crate) fn push_null_sharded(&mut self, index: u32, zero_stride: bool, clear_img: bool) {
        let j = Job::Null { index, zero_stride, clear_img };
        if self.sharding {
            self.sharded[(index as usize) & (DESC_SHARDS - 1)].push(j);
        } else {
            self.jobs.push(j);
        }
    }

    /// Transfers a pre-sharded chunk from `SlotPrepPool` into `sharded_chunks` without copying
    /// `Job` elements, flushing any prior `self.sharded` jobs ahead of it to preserve FIFO order.
    #[inline]
    pub(crate) fn take_sharded_chunk(
        &mut self,
        src: &mut [Vec<Job>; DESC_SHARDS],
        spare: Option<[Vec<Job>; DESC_SHARDS]>,
    ) {
        if src.iter().all(Vec::is_empty) {
            return;
        }
        if self.sharding {
            if self.sharded.iter().any(|v| !v.is_empty()) {
                let prior = std::mem::take(&mut self.sharded);
                self.sharded_chunks.push(prior);
            }
            let mut empty = spare.unwrap_or_default();
            std::mem::swap(src, &mut empty);
            self.sharded_chunks.push(empty);
        } else {
            self.extend_sharded_reuse(src);
        }
    }

    /// Appends pre-sharded jobs produced by parallel slot preparation workers in bulk,
    /// clearing `src` in place so its chunk buffers keep their allocated capacity across calls.
    #[inline]
    pub(crate) fn extend_sharded_reuse(&mut self, src: &mut [Vec<Job>; DESC_SHARDS]) {
        if self.sharding {
            for (dst, s) in self.sharded.iter_mut().zip(src.iter_mut()) {
                if s.is_empty() {
                    continue;
                }
                dst.extend_from_slice(s);
                s.clear();
            }
        } else {
            for s in src.iter_mut() {
                if !s.is_empty() {
                    self.jobs.extend_from_slice(s);
                    s.clear();
                }
            }
        }
    }

    /// Appends pre-sharded jobs produced by parallel slot preparation workers in bulk.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn extend_sharded(&mut self, mut src: [Vec<Job>; DESC_SHARDS]) {
        if self.sharding {
            for (dst, s) in self.sharded.iter_mut().zip(src.iter_mut()) {
                if s.is_empty() {
                    continue;
                }
                if dst.is_empty() {
                    std::mem::swap(dst, s);
                } else {
                    dst.append(s);
                }
            }
        } else {
            for s in &mut src {
                self.jobs.append(s);
            }
        }
    }

    fn enable_sharding(&mut self, boff: &[u64; 7], dsz: &[u64; 7]) {
        self.sharding = true;
        if !self.jobs.is_empty() {
            for j in self.jobs.drain(..) {
                let s = (slot_key(boff, dsz, &j) as usize) & (DESC_SHARDS - 1);
                self.sharded[s].push(j);
            }
        }
    }

    fn begin_batch(&mut self) {
        self.batch_depth += 1;
        if self.collecting
            && let Some(ctx) = self.ctx.clone() {
                self.enable_sharding(&ctx.boff, &ctx.dsz);
            }
    }

    fn has_pending(&self) -> bool {
        !self.jobs.is_empty()
            || (self.sharding && (!self.sharded_chunks.is_empty() || self.sharded.iter().any(|v| !v.is_empty())))
    }

    /// `job` is collected (true) or the caller runs it now.
    fn collect(&mut self, job: Job) -> bool {
        if self.collecting {
            if self.sharding {
                if let Some(ctx) = &self.ctx {
                    let s = (slot_key(&ctx.boff, &ctx.dsz, &job) as usize) & (DESC_SHARDS - 1);
                    self.sharded[s].push(job);
                    return true;
                }
                if let Job::Null { index, .. } | Job::ZeroStride { index } | Job::Buf(BufJob { index, .. }) = &job {
                    self.sharded[(*index as usize) & (DESC_SHARDS - 1)].push(job);
                    return true;
                }
            }
            self.jobs.push(job);
        }
        self.collecting
    }

    /// The collected jobs as the next batch for the helper (`into`: an emptied vector to collect
    /// into from here on), None when there is nothing to send. Collecting stays as it is: what
    /// is written while the helper has this batch must come after it.
    fn take_batch(&mut self, into: impl FnOnce() -> Vec<Job>) -> Option<Vec<Job>> {
        if !self.collecting || self.jobs.is_empty() {
            return None;
        }
        self.sent = true;
        Some(std::mem::replace(&mut self.jobs, into()))
    }

    fn take_batch_jobs(
        &mut self,
        into_flat: impl FnOnce() -> Vec<Job>,
        into_sharded: impl FnOnce() -> [Vec<Job>; DESC_SHARDS],
    ) -> Option<BatchJobs> {
        if !self.collecting {
            return None;
        }
        if self.sharding {
            if !self.sharded_chunks.is_empty() {
                if self.sharded.iter().any(|v| !v.is_empty()) {
                    let tail = std::mem::replace(&mut self.sharded, into_sharded());
                    self.sharded_chunks.push(tail);
                }
                self.sent = true;
                return Some(BatchJobs::Chunked(std::mem::take(&mut self.sharded_chunks)));
            }
            if self.sharded.iter().all(Vec::is_empty) {
                return None;
            }
            self.sent = true;
            return Some(BatchJobs::Sharded(std::mem::replace(&mut self.sharded, into_sharded())));
        }
        self.take_batch(into_flat).map(BatchJobs::Flat)
    }
}


fn lock(h: &Helper) -> std::sync::MutexGuard<'_, Shared> {
    umem::lockwait::lock(&h.0).unwrap_or_else(|e| e.into_inner())
}

pub(crate) const DESC_SHARDS: usize = 4;
const PARALLEL_MIN: usize = 256;

/// Maps any descriptor job to the logical resource slot index it affects so jobs targeting the
/// same slot (primary binding, raw twin, stride entry, view address, or null) always stay on one
/// shard in FIFO order while distinct slots run in parallel with disjoint byte writes.
fn slot_key(boff: &[u64; 7], dsz: &[u64; 7], job: &Job) -> u32 {
    match job {
        Job::Null { index, .. } | Job::ZeroStride { index } => *index,
        Job::Buf(b) => b.index,
        Job::Bytes { sel, off, .. } => match sel {
            0 => {
                for b in (0..7).rev() {
                    if dsz[b] > 0 && *off >= boff[b] {
                        let idx = ((*off - boff[b]) / dsz[b]) as u32;
                        if (2..=5).contains(&b) && idx >= RAW_TWIN {
                            return idx - RAW_TWIN;
                        }
                        return idx;
                    }
                }
                0
            }
            2 => {
                if *off >= VIEW_ADDRESSES {
                    ((*off - VIEW_ADDRESSES) / 8) as u32
                } else {
                    (*off / 4) as u32
                }
            }
            _ => 0,
        },
    }
}

#[derive(Default)]
struct ShardPool {
    epoch: u64,
    ctx: Option<Arc<Ctx>>,
    mem: Option<Arc<umem::Memory>>,
    shards: [Vec<Job>; DESC_SHARDS - 1],
    chunk_shards: [Vec<Vec<Job>>; DESC_SHARDS - 1],
    notes: [Notes; DESC_SHARDS - 1],
    panicked: [bool; DESC_SHARDS - 1],
    done: usize,
}

#[derive(Default)]
struct ShardPoolHub {
    mu: Mutex<ShardPool>,
    cv: Condvar,
    done_atomic: AtomicUsize,
}

fn wait_shard_pool<'a>(hub: &'a ShardPoolHub) -> std::sync::MutexGuard<'a, ShardPool> {
    for _ in 0..256 {
        if hub.done_atomic.load(Acquire) >= DESC_SHARDS - 1 {
            break;
        }
        std::hint::spin_loop();
    }
    let mut p = umem::lockwait::lock(&hub.mu).unwrap_or_else(|e| e.into_inner());
    while p.done < DESC_SHARDS - 1 {
        p = hub.cv.wait(p).unwrap_or_else(|e| e.into_inner());
    }
    p
}

fn run_jobs_slice(jobs: &[Job], ctx: &Ctx, mem: Option<&umem::Memory>, notes: &mut Notes) -> bool {
    let mut local = crate::srvshadow::MirrorLocal::default();
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for j in jobs {
            if ctx.run_with_local(j, mem, &mut |s, o, b| ctx.write(s, o, b), notes, &mut local) == Located::Uncommitted {
                note_uncommitted(notes, j, "made aside");
            }
        }
    }))
    .is_err();
    if let Some(s) = &ctx.srv {
        s.finish_local(&mut local);
    }
    err
}

fn start_helper() -> Option<Helper> {
    let h: Helper = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
    let h2 = h.clone();
    std::thread::Builder::new()
        .name("vkback-desc".into())
        .spawn(move || {
            ccd::pin(ccd::Group::Renderer);
            let pool: Arc<ShardPoolHub> = Arc::new(ShardPoolHub::default());
            for worker in 0..(DESC_SHARDS - 1) {
                let pool_w = pool.clone();
                let _ = std::thread::Builder::new()
                    .name(format!("vkback-desc{}", worker + 1))
                    .spawn(move || {
                        ccd::pin(ccd::Group::Renderer);
                        let mut seen = 0u64;
                        loop {
                            let (ctx, mem, mut jobs, mut chunk_jobs) = {
                                let mut p = umem::lockwait::lock(&pool_w.mu).unwrap_or_else(|e| e.into_inner());
                                while p.epoch == seen {
                                    p = pool_w.cv.wait(p).unwrap_or_else(|e| e.into_inner());
                                }
                                seen = p.epoch;
                                (
                                    p.ctx.clone().expect("shard ctx"),
                                    p.mem.clone(),
                                    std::mem::take(&mut p.shards[worker]),
                                    std::mem::take(&mut p.chunk_shards[worker]),
                                )
                            };
                            let mut notes = Notes::default();
                            let mut panicked = false;
                            if !jobs.is_empty() {
                                panicked |= run_jobs_slice(&jobs, &ctx, mem.as_deref(), &mut notes);
                                jobs.clear();
                            }
                            for cj in &mut chunk_jobs {
                                if !cj.is_empty() {
                                    panicked |= run_jobs_slice(cj, &ctx, mem.as_deref(), &mut notes);
                                    cj.clear();
                                }
                            }
                            {
                                let mut p = umem::lockwait::lock(&pool_w.mu).unwrap_or_else(|e| e.into_inner());
                                p.shards[worker] = jobs;
                                p.chunk_shards[worker] = chunk_jobs;
                                p.notes[worker] = notes;
                                p.panicked[worker] = panicked;
                                p.done += 1;
                                if p.done == DESC_SHARDS - 1 {
                                    pool_w.cv.notify_all();
                                }
                            }
                            pool_w.done_atomic.fetch_add(1, Release);
                        }
                    });
            }
            let mut shard0: Vec<Job> = Vec::new();
            let mut local_shards: [Vec<Job>; DESC_SHARDS - 1] = Default::default();
            loop {
                let batch = {
                    let mut s = lock(&h2);
                    loop {
                        if let Some(b) = s.queue.pop_front() {
                            break b;
                        }
                        s = h2.1.wait(s).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let t0 = std::time::Instant::now();
                let mut notes = Notes::default();
                let ctx = &batch.ctx;
                let mem = batch.mem.as_deref();
                let n = batch.jobs.len() as u64;
                let mut panicked = false;
                let mut spare_flat: Option<Vec<Job>> = None;
                let mut spare_sharded: Option<[Vec<Job>; DESC_SHARDS]> = None;
                let mut spare_chunks: Vec<[Vec<Job>; DESC_SHARDS]> = Vec::new();

                let run_sharded = |local: &mut [Vec<Job>; DESC_SHARDS - 1], shard0: &[Job], notes: &mut Notes| -> bool {
                    let mut pan = false;
                    {
                        let mut p = umem::lockwait::lock(&pool.mu).unwrap_or_else(|e| e.into_inner());
                        p.ctx = Some(ctx.clone());
                        p.mem = batch.mem.clone();
                        for (dst, src) in p.shards.iter_mut().zip(local.iter_mut()) {
                            std::mem::swap(dst, src);
                        }
                        p.panicked = [false; DESC_SHARDS - 1];
                        p.done = 0;
                        pool.done_atomic.store(0, Release);
                        p.epoch += 1;
                        pool.cv.notify_all();
                    }
                    pan |= run_jobs_slice(shard0, ctx, mem, notes);
                    let mut p = wait_shard_pool(&pool);
                    for w in 0..(DESC_SHARDS - 1) {
                        pan |= p.panicked[w];
                        notes.add(std::mem::take(&mut p.notes[w]));
                    }
                    p.ctx = None;
                    p.mem = None;
                    pan
                };

                match batch.jobs {
                    BatchJobs::Flat(mut jobs) => {
                        if jobs.len() < PARALLEL_MIN {
                            panicked = run_jobs_slice(&jobs, ctx, mem, &mut notes);
                        } else {
                            shard0.clear();
                            for v in &mut local_shards {
                                v.clear();
                            }
                            for j in &jobs {
                                let s = (slot_key(&ctx.boff, &ctx.dsz, j) as usize) & (DESC_SHARDS - 1);
                                if s == 0 {
                                    shard0.push(*j);
                                } else {
                                    local_shards[s - 1].push(*j);
                                }
                            }
                            panicked |= run_sharded(&mut local_shards, &shard0, &mut notes);
                        }
                        jobs.clear();
                        spare_flat = Some(jobs);
                    }
                    BatchJobs::Sharded(mut shards) => {
                        if (n as usize) < PARALLEL_MIN {
                            for s in &shards {
                                if !s.is_empty() {
                                    panicked |= run_jobs_slice(s, ctx, mem, &mut notes);
                                }
                            }
                        } else {
                            let (s0, rest) = shards.split_first_mut().unwrap();
                            let rest_arr: &mut [Vec<Job>; DESC_SHARDS - 1] = rest.try_into().unwrap();
                            panicked |= run_sharded(rest_arr, s0, &mut notes);
                        }
                        for v in &mut shards {
                            v.clear();
                        }
                        spare_sharded = Some(shards);
                    }
                    BatchJobs::Chunked(mut chunks) => {
                        if (n as usize) < PARALLEL_MIN {
                            for c in &mut chunks {
                                for s in c.iter_mut() {
                                    if !s.is_empty() {
                                        panicked |= run_jobs_slice(s, ctx, mem, &mut notes);
                                        s.clear();
                                    }
                                }
                            }
                        } else {
                            {
                                let mut p = umem::lockwait::lock(&pool.mu).unwrap_or_else(|e| e.into_inner());
                                p.ctx = Some(ctx.clone());
                                p.mem = batch.mem.clone();
                                for w in 0..(DESC_SHARDS - 1) {
                                    p.chunk_shards[w].clear();
                                    p.chunk_shards[w].reserve(chunks.len());
                                    for c in &mut chunks {
                                        p.chunk_shards[w].push(std::mem::take(&mut c[w + 1]));
                                    }
                                }
                                p.panicked = [false; DESC_SHARDS - 1];
                                p.done = 0;
                                pool.done_atomic.store(0, Release);
                                p.epoch += 1;
                                pool.cv.notify_all();
                            }
                            for c in &mut chunks {
                                if !c[0].is_empty() {
                                    panicked |= run_jobs_slice(&c[0], ctx, mem, &mut notes);
                                    c[0].clear();
                                }
                            }
                            let mut p = wait_shard_pool(&pool);
                            for w in 0..(DESC_SHARDS - 1) {
                                panicked |= p.panicked[w];
                                notes.add(std::mem::take(&mut p.notes[w]));
                                for (c, back) in chunks.iter_mut().zip(p.chunk_shards[w].drain(..)) {
                                    c[w + 1] = back;
                                }
                            }
                            p.ctx = None;
                            p.mem = None;
                        }
                        spare_chunks = chunks;
                    }
                }
                if panicked {
                    notes.note("descriptor bytes aside: the helper panicked (batch cut short)", String::new);
                }
                let mut s = lock(&h2);
                s.notes.add(notes);
                s.busy.0 += t0.elapsed().as_nanos() as u64;
                s.busy.1 += n;
                if let Some(jobs) = spare_flat {
                    s.spare.push(jobs);
                }
                if let Some(shards) = spare_sharded {
                    s.spare_sharded.push(shards);
                }
                let room = 64usize.saturating_sub(s.spare_sharded.len());
                if room > 0 && !spare_chunks.is_empty() {
                    let take = spare_chunks.len().min(room);
                    s.spare_sharded.extend(spare_chunks.drain(..take));
                }
                s.done += 1;
                h2.1.notify_all();
            }
        })
        .ok()?;
    Some(h)
}

impl VulkanBackend {
    fn desc_ctx(&mut self) -> Arc<Ctx> {
        let mut need_snap = false;
        // #312: refresh the exclusions the helper thread's mirroring consults only when counts
        // or the first view heap base change, and publish any pending ReadSnap updates. Off: one Option check.
        if let Some(sh) = &self.srvshadow {
            let stamp = (
                self.desc.heaps.len(),
                self.desc.unmapped_view_heaps.len(),
                self.res.pins.hard_page_count(),
                self.res.targets_at.len(),
                self.desc.view_heaps.first().map_or(0, |h| h.0),
            );
            sh.sync_exclusions_if_changed(stamp, || {
                let mut heaps: Vec<(u64, u64)> = self
                    .desc
                    .heaps
                    .values()
                    .map(|h| (h.start, h.start.saturating_add(u64::from(h.count) * 32)))
                    .collect();
                // Released heaps stay unmapped for a while: never mirror their stale bytes either.
                heaps.extend(self.desc.unmapped_view_heaps.iter().copied());
                heaps.sort_unstable();
                heaps.dedup();
                let pins = self.res.pins.page_snapshot();
                let mut targets: Vec<u64> =
                    self.res.targets_at.keys().map(|&a| srvshadow::SrvShadowCache::page_of(a)).collect();
                targets.sort_unstable();
                targets.dedup();
                (heaps, pins, targets)
            });
            need_snap = sh.has_pending_snap();
        }
        let need_win = self.tm.is_some();
        if !need_snap
            && let Some(c) = &self.desc.aside.borrow().ctx
            && (!need_win || c.title_win.is_some())
            && (self.srvshadow.is_none() || c.srv_snap.is_some())
        {
            return c.clone();
        }
        let l = &self.d.limits;
        let title_win = self.tm.as_ref().and_then(|t| t.m.title_window());
        let srv_snap = self.srvshadow.as_ref().map(|sh| {
            if need_snap { sh.flush_snapshot() } else { sh.current_snapshot() }
        });
        let ctx = Arc::new(Ctx {
            ptr: [self.desc.dbuf0.ptr as usize, self.desc.dbuf1.ptr as usize, self.desc.strides.as_ref().map_or(0, |b| b.ptr as usize)],
            boff: std::array::from_fn(|i| self.desc.boff.get(i).copied().unwrap_or(0)),
            dsz: self.desc.dsz,
            cnt: crate::desc_counts(self.cfg.heap_slots),
            null: self.desc.null_blobs,
            dbx: self.desc.dbx.clone(),
            lim: [u64::from(l.max_storage_buffer_range), u64::from(l.max_uniform_buffer_range), u64::from(l.max_texel_buffer_elements)],
            title_win,
            srv: self.srvshadow.clone(),
            srv_snap,
        });
        self.desc.aside.borrow_mut().ctx = Some(ctx.clone());
        ctx
    }

    /// The descriptor buffers or null blobs changed: the next `desc_ctx` is made anew.
    pub(crate) fn desc_ctx_reset(&mut self) {
        self.aside_join();
        self.desc.aside.borrow_mut().ctx = None;
    }

    /// Whether a write goes to the jobs (collected, run aside or at the join).
    #[inline]
    pub(crate) fn collecting(&self) -> bool {
        self.desc.aside.borrow().collecting
    }

    /// Buffer `buf`'s place in `Ctx::ptr` (direct descriptors).
    pub(crate) fn sel_of(&self, buf: vk::Buffer) -> Option<u8> {
        if buf == self.desc.dbuf0.buf {
            Some(0)
        } else if buf == self.desc.dbuf1.buf {
            Some(1)
        } else {
            self.desc.strides.as_ref().filter(|b| b.buf == buf).map(|_| 2)
        }
    }

    /// Whether the helper still has a batch to run (one sent, not done): a write made straight
    /// into the mapped buffers now could be overwritten by that batch's older bytes.
    pub(crate) fn aside_in_flight(&self) -> bool {
        let a = self.desc.aside.borrow();
        if !a.sent {
            return false;
        }
        let Some(h) = &a.helper else { return false };
        let s = lock(h);
        s.done < s.sent
    }

    /// Runs `job` now, or collects it while an Execute's slots are made aside.
    pub(crate) fn desc_job(&mut self, job: Job) -> Located {
        self.run_job(job, false)
    }

    /// `desc_job`; `now`: run here even while collecting (its bytes are still collected, in order).
    pub(crate) fn run_job(&mut self, job: Job, now: bool) -> Located {
        if !now && self.desc.aside.get_mut().collect(job) {
            return Located::Yes;
        }
        // The order rule's check (audit A0): a job run here while the helper still has a batch can
        // be overwritten by that batch's older bytes for the same slot. (A `now` job while
        // collecting: its bytes are collected by `queue_write`.) 0 since collecting stays on
        // across batches.
        if !self.collecting() && self.aside_in_flight() {
            let (index_slots, in_list) = (self.desc.index_slots, self.sync.cb.is_some());
            self.note("descriptor job run on the renderer while a helper batch is in flight (order lost)", || {
                let what = match &job {
                    Job::Bytes { sel, off, .. } => format!("bytes buffer {sel} +{off:#x}"),
                    Job::Null { index, .. } => format!("null slot {index}"),
                    Job::ZeroStride { index } => format!("zero stride slot {index}"),
                    Job::Buf(b) => format!("buffer view slot {}", b.index),
                };
                format!("{what}; index slots {index_slots}, in a list {in_list}")
            });
        }
        // Without cloning the context's and umem's `Arc`s per job: a locked increment right after
        // descriptor bytes went into the BAR mapping waits for those write-combined stores to
        // drain (perf-9 f2, VKB_DESC_ASIDE=0: 28 ms a present in `lock inc/dec` here; the index
        // slots took 48 ms, twice the code before the helper).
        if self.desc.aside.borrow().ctx.is_none() {
            self.desc_ctx();
        }
        let ctx = self.desc.aside.borrow_mut().ctx.take().expect("made just above");
        // SAFETY: `queue_write` (the sink) neither replaces nor drops `self.tm`: the Memory
        // outlives the call.
        let mem: Option<&umem::Memory> = self.tm.as_ref().map(|t| unsafe { &*Arc::as_ptr(&t.m) });
        let mut notes = Notes::default();
        let bufs = [self.desc.dbuf0.buf, self.desc.dbuf1.buf, self.desc.strides.as_ref().map_or(vk::Buffer::null(), |b| b.buf)];
        let r = ctx.run(&job, mem, &mut |s, o, b| self.queue_write(bufs[s as usize], o, b), &mut notes);
        let mut a = self.desc.aside.borrow_mut();
        if a.ctx.is_none() {
            a.ctx = Some(ctx);
        }
        drop(a);
        if !notes.0.is_empty() {
            self.merge_notes(notes);
        }
        r
    }

    fn merge_notes(&mut self, notes: Notes) {
        for (k, c, d) in notes.0 {
            match self.issues.get_mut(k) {
                Some(e) => e.add(c, d),
                None => self.issues.entry(k.to_owned()).or_default().add(c, d),
            }
        }
    }

    /// Live: an Execute's index slots begin (`index_slots`); their bytes are made aside.
    pub fn index_slots_begin(&mut self) {
        self.desc.index_slots = true;
        // INVARIANT (#233): clear per-Execute placed pacing dedup map at window start.
        self.desc.paced_placed.clear();
        self.aside_begin();
    }

    /// Live: the Execute's index slots are written; their bytes go to the helper.
    pub fn index_slots_end(&mut self) {
        self.desc.index_slots = false;
        // INVARIANT (#233): clear per-Execute placed pacing dedup map at window end so answers
        // never outlive one Execute or cross a present budget rollover.
        self.desc.paced_placed.clear();
        if self.desc.paced_placed.capacity() > 4096 {
            self.desc.paced_placed.shrink_to(1024);
        }
        self.aside_hand_off();
    }

    /// Before an Execute's index slots: their jobs are collected from here on.
    fn aside_begin(&mut self) {
        let (mine, theirs) = {
            let mut a = self.desc.aside.borrow_mut();
            let theirs = a.helper.as_ref().map(|h| {
                let mut s = lock(h);
                let busy = (std::mem::take(&mut s.busy), std::mem::take(&mut s.waited));
                (std::mem::take(&mut s.notes), busy)
            });
            (std::mem::take(&mut a.notes), theirs)
        };
        self.merge_notes(mine);
        if let Some((n, busy)) = theirs {
            self.merge_notes(n);
            if busy.0.1 > 0 {
                self.pf_add("aside: descriptor bytes on the helper thread (not the renderer's time)", std::time::Duration::from_nanos(busy.0.0));
                self.pf_add("aside: the submission thread's wait for them (not the renderer's time)", std::time::Duration::from_micros(busy.1));
            }
        }
        if !(self.sync.direct && self.sync.batch) || self.desc.aside.borrow().failed {
            return;
        }
        // (Made now: the join runs collected jobs with it.)
        self.desc_ctx();
        self.desc.aside.borrow_mut().collecting = true;
    }

    /// Begins a caller-local batched descriptor-job pass (`flush_aside_batch` ends it).
    /// When collecting aside, routes jobs straight into pre-sharded per-worker queues.
    pub(crate) fn begin_aside_batch(&mut self) {
        let need_ctx = {
            let a = self.desc.aside.borrow();
            a.collecting && a.ctx.is_none()
        };
        if need_ctx {
            self.desc_ctx();
        }
        self.desc.aside.get_mut().begin_batch();
    }

    /// Ends a batched descriptor-job pass and flushes any locally buffered jobs when not aside.
    pub(crate) fn flush_aside_batch(&mut self) {
        let local = {
            let a = self.desc.aside.get_mut();
            a.batch_depth = a.batch_depth.saturating_sub(1);
            if a.batch_depth > 0 || a.batch_local.is_empty() {
                return;
            }
            std::mem::take(&mut a.batch_local)
        };
        if self.desc.aside.borrow().ctx.is_none() {
            self.desc_ctx();
        }
        let ctx = self.desc.aside.borrow_mut().ctx.take().expect("made just above");
        let mem: Option<&umem::Memory> = self.tm.as_ref().map(|t| unsafe { &*Arc::as_ptr(&t.m) });
        let mut notes = Notes::default();
        let bufs = [self.desc.dbuf0.buf, self.desc.dbuf1.buf, self.desc.strides.as_ref().map_or(vk::Buffer::null(), |b| b.buf)];
        let mut mirror_local = crate::srvshadow::MirrorLocal::default();
        for job in &local {
            let _ = ctx.run_with_local(job, mem, &mut |s, o, b| self.queue_write(bufs[s as usize], o, b), &mut notes, &mut mirror_local);
        }
        if let Some(s) = &ctx.srv {
            s.finish_local(&mut mirror_local);
        }
        let mut local = local;
        local.clear();
        let mut a = self.desc.aside.borrow_mut();
        if a.ctx.is_none() {
            a.ctx = Some(ctx);
        }
        if a.batch_local.capacity() == 0 {
            a.batch_local = local;
        }
        drop(a);
        if !notes.0.is_empty() {
            self.merge_notes(notes);
        }
    }

    /// Live, after an Execute's index slots: their jobs go to the helper; later writes are
    /// collected behind them and follow with the next submission (`aside_send`).
    fn aside_hand_off(&mut self) {
        {
            let mut a = self.desc.aside.borrow_mut();
            if !a.collecting || !a.has_pending() || a.helper.is_some() {
                drop(a);
                self.aside_send();
                return;
            }
            a.helper = start_helper();
            if a.helper.is_some() {
                drop(a);
                self.aside_send();
                return;
            }
            a.failed = true;
        }
        self.note("descriptor bytes aside: no helper thread (made on the renderer)", String::new);
        self.aside_join();
    }

    /// Pops up to `max` recycled sharded job buffers from the async helper for zero-copy chunks.
    pub(crate) fn take_aside_spares(&self, max: usize) -> Vec<[Vec<Job>; DESC_SHARDS]> {
        let Some(h) = self.desc.aside.borrow().helper.clone() else {
            return Vec::new();
        };
        let mut s = lock(&h);
        let n = s.spare_sharded.len().min(max);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(sp) = s.spare_sharded.pop() {
                out.push(sp);
            }
        }
        out
    }

    /// What is collected goes to the helper as a batch; later writes are collected behind it
    /// (the order rule). The ticket: the submission that reads them waits for it (`flush_held`,
    /// on the submission thread).
    pub(crate) fn aside_send(&self) -> Option<Ticket> {
        let mut a = self.desc.aside.borrow_mut();
        let Some(h) = a.helper.clone() else {
            // No helper yet (no Execute brought index slots so far): what was collected runs now.
            drop(a);
            self.aside_join();
            return None;
        };
        let mut s = lock(&h);
        let jobs = if !a.has_pending() {
            None
        } else if a.sharding {
            let spare = s.spare_sharded.pop();
            a.take_batch_jobs(Vec::new, || spare.unwrap_or_default())
        } else {
            let spare = s.spare.pop();
            a.take_batch_jobs(|| spare.unwrap_or_default(), Default::default)
        };
        if let Some(jobs) = jobs {
            let ctx = a.ctx.clone().expect("jobs are collected after desc_ctx");
            let mem = self.tm.as_ref().map(|t| t.m.clone());
            s.queue.push_back(Batch { ctx, mem, jobs });
            s.sent += 1;
            h.1.notify_all();
        }
        let round = a.sent.then_some(s.sent);
        drop(s);
        round.map(|r| Ticket(h, r))
    }

    /// Waits for the helper and runs what was collected behind its batch on the renderer:
    /// without a submission thread, when the descriptor buffers change, at teardown.
    pub(crate) fn aside_join(&self) {
        let mut a = self.desc.aside.borrow_mut();
        if !a.collecting && !a.sent {
            return;
        }
        if a.sent {
            let t0 = crate::tick::Tick::now();
            let h = a.helper.clone().unwrap();
            let mut s = lock(&h);
            while s.done < s.sent {
                s = h.1.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            drop(s);
            a.sent = false;
            self.pf("aside: wait for the descriptor bytes (join)", t0);
        }
        a.collecting = false;
        a.sharding = false;
        a.batch_depth = 0;
        let has_sharded = !a.sharded_chunks.is_empty() || a.sharded.iter().any(|v| !v.is_empty());
        if a.jobs.is_empty() && !has_sharded {
            return;
        }
        let jobs = std::mem::take(&mut a.jobs);
        let chunks = std::mem::take(&mut a.sharded_chunks);
        let sharded = std::mem::take(&mut a.sharded);
        let ctx = a.ctx.clone();
        drop(a);
        // Collected only with direct descriptors: into the mapped buffers, as the helper does.
        let ctx = ctx.expect("jobs are collected after desc_ctx");
        let mem = self.tm.as_ref().map(|t| t.m.clone());
        let mut notes = Notes::default();
        let mut local = crate::srvshadow::MirrorLocal::default();
        for j in &jobs {
            if ctx.run_with_local(j, mem.as_deref(), &mut |s, o, b| ctx.write(s, o, b), &mut notes, &mut local) == Located::Uncommitted {
                note_uncommitted(&mut notes, j, "collected");
            }
        }
        for chunk in &chunks {
            for shard in chunk {
                for j in shard {
                    if ctx.run_with_local(j, mem.as_deref(), &mut |s, o, b| ctx.write(s, o, b), &mut notes, &mut local) == Located::Uncommitted {
                        note_uncommitted(&mut notes, j, "collected");
                    }
                }
            }
        }
        for shard in &sharded {
            for j in shard {
                if ctx.run_with_local(j, mem.as_deref(), &mut |s, o, b| ctx.write(s, o, b), &mut notes, &mut local) == Located::Uncommitted {
                    note_uncommitted(&mut notes, j, "collected");
                }
            }
        }
        if let Some(s) = &ctx.srv {
            s.finish_local(&mut local);
        }
        let mut jobs = jobs;
        jobs.clear();
        let mut sharded = sharded;
        for v in &mut sharded {
            v.clear();
        }
        let mut a = self.desc.aside.borrow_mut();
        if a.jobs.capacity() == 0 {
            a.jobs = jobs;
        }
        for (dst, src) in a.sharded.iter_mut().zip(sharded) {
            if dst.capacity() == 0 {
                *dst = src;
            }
        }
        a.notes.add(notes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(off: u64) -> Job {
        Job::Bytes { sel: 0, len: 1, off, data: [0; JOB_BYTES_MAX] }
    }

    /// Audit A0: a batch sent in the middle of an Execute (a setup flush) must not send the
    /// writes after it straight to the mapped buffers, ahead of the helper.
    #[test]
    fn writes_after_a_batch_is_sent_are_collected_behind_it() {
        let mut a = Aside { collecting: true, ..Default::default() };
        assert!(a.collect(bytes(0)));
        let first = a.take_batch(Vec::new).expect("the index slots' batch");
        assert_eq!(first.len(), 1);
        assert!(a.sent);
        // The flush inside the Execute: nothing new to send, and collecting stays on.
        assert!(a.take_batch(Vec::new).is_none());
        assert!(a.collect(bytes(32)), "a write after the flush overtakes the helper's batch");
        assert!(a.collect(bytes(64)));
        let second = a.take_batch(Vec::new).expect("the next submission's batch");
        assert!(matches!(second[..], [Job::Bytes { off: 32, .. }, Job::Bytes { off: 64, .. }]));
        assert!(a.collecting);
    }

    #[test]
    fn nothing_is_collected_before_an_execute_brought_index_slots() {
        let mut a = Aside::default();
        assert!(!a.collect(bytes(0)));
        assert!(a.take_batch(Vec::new).is_none());
        assert!(!a.sent && a.jobs.is_empty());
    }

    #[test]
    fn slot_key_keeps_all_writes_for_a_slot_together() {
        let boff = [0, 0x800_0000, 0x1000_0000, 0x1800_0000, 0x2000_0000, 0x2800_0000, 0x3000_0000];
        let dsz = [32; 7];
        let slot = 42u32;
        let buf = Job::Buf(BufJob { index: slot, kind: 0, cbv: false, twin: true, addr: 0x1000, len: 64, texel: None, entry: Some(1), clear_img: false });
        assert_eq!(slot_key(&boff, &dsz, &buf), slot);
        assert_eq!(slot_key(&boff, &dsz, &Job::Null { index: slot, zero_stride: false, clear_img: true }), slot);
        // Primary resource bindings and RAW_TWIN offsets on bindings 2..=5 map to the same slot.
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[0] + u64::from(slot) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[2] + u64::from(slot + RAW_TWIN) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[3] + u64::from(slot + RAW_TWIN) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[4] + u64::from(slot) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[4] + u64::from(slot + RAW_TWIN) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[5] + u64::from(slot + RAW_TWIN) * 32)), slot);
        // Stride-table entry, ZeroStride, and view address all map to `slot`.
        assert_eq!(slot_key(&boff, &dsz, &Job::ZeroStride { index: slot }), slot);
        assert_eq!(slot_key(&boff, &dsz, &Job::Bytes { sel: 2, len: 4, off: u64::from(slot) * 4, data: [0; JOB_BYTES_MAX] }), slot);
        assert_eq!(slot_key(&boff, &dsz, &Job::Bytes { sel: 2, len: 8, off: VIEW_ADDRESSES + u64::from(slot) * 8, data: [0; JOB_BYTES_MAX] }), slot);
        // Sampler buffer writes always pin to shard 0.
        assert_eq!(slot_key(&boff, &dsz, &Job::Bytes { sel: 1, len: 32, off: u64::from(slot) * 32, data: [0; JOB_BYTES_MAX] }), 0);

        let mut split = Vec::new();
        let src: [u8; 64] = std::array::from_fn(|i| i as u8);
        Job::push_bytes(&mut split, 0, 1024, &src);
        assert_eq!(split.len(), 2);
        assert!(matches!(split[0], Job::Bytes { sel: 0, len: 32, off: 1024, data } if data == src[..32]));
        assert!(matches!(split[1], Job::Bytes { sel: 0, len: 32, off: 1056, data } if data == src[32..]));
    }

    #[test]
    fn slot_key_maps_both_halves_of_64b_rdna2_descriptor_to_same_slot() {
        let boff = [0, 0x800_0000, 0x1000_0000, 0x1800_0000, 0x2000_0000, 0x2800_0000, 0x3000_0000];
        let mut dsz = [32; 7];
        dsz[0] = 64;
        let slot = 42u32;
        let off = boff[0] + u64::from(slot) * 64;
        let src: [u8; 64] = std::array::from_fn(|i| i as u8);
        let mut jobs = Vec::new();
        Job::push_bytes(&mut jobs, 0, off, &src);
        assert_eq!(jobs.len(), 2);
        assert!(matches!(jobs[0], Job::Bytes { sel: 0, len: 32, off: o, .. } if o == off));
        assert!(matches!(jobs[1], Job::Bytes { sel: 0, len: 32, off: o, .. } if o == off + 32));
        assert_eq!(slot_key(&boff, &dsz, &jobs[0]), slot);
        assert_eq!(slot_key(&boff, &dsz, &jobs[1]), slot);
    }

    #[test]
    fn batched_sharded_flushing_preserves_per_slot_fifo_order() {
        let boff = [0, 0x800_0000, 0x1000_0000, 0x1800_0000, 0x2000_0000, 0x2800_0000, 0x3000_0000];
        let dsz = [32; 7];
        let mut a = Aside { collecting: true, ..Default::default() };
        // Pre-existing flat jobs before batching starts.
        assert!(a.collect(Job::Null { index: 5, zero_stride: true, clear_img: false }));
        assert!(a.collect(Job::Null { index: 6, zero_stride: false, clear_img: true }));
        a.enable_sharding(&boff, &dsz);
        assert!(a.jobs.is_empty());
        // Batched sharded pushes land behind earlier flat writes for the same slot.
        a.push_buf(BufJob { index: 5, kind: 0, cbv: true, twin: false, addr: 0x1000, len: 64, texel: None, entry: None, clear_img: false });
        a.push_buf(BufJob { index: 7, kind: 0, cbv: false, twin: true, addr: 0x2000, len: 128, texel: None, entry: Some(1), clear_img: false });
        assert!(a.has_pending());
        let batch = a.take_batch_jobs(Vec::new, Default::default).expect("sharded batch");
        assert!(a.sent);
        assert!(!a.has_pending());
        let BatchJobs::Sharded(shards) = batch else { panic!("expected sharded batch") };
        // Slot 5 -> shard 1 (Null then Buf in FIFO order), slot 6 -> shard 2, slot 7 -> shard 3.
        assert!(matches!(shards[5 & 3][..], [Job::Null { index: 5, .. }, Job::Buf(BufJob { index: 5, addr: 0x1000, .. })]));
        assert!(matches!(shards[6 & 3][..], [Job::Null { index: 6, .. }]));
        assert!(matches!(shards[7 & 3][..], [Job::Buf(BufJob { index: 7, addr: 0x2000, .. })]));
        assert!(shards[0].is_empty());
        assert!(a.take_batch_jobs(Vec::new, Default::default).is_none());
    }

    #[test]
    fn chunked_sharded_handoff_preserves_per_slot_fifo_order() {
        let mut a = Aside { collecting: true, sharding: true, ..Default::default() };
        assert!(a.collect(Job::Null { index: 5, zero_stride: true, clear_img: true }));
        let mut chunk1: [Vec<Job>; DESC_SHARDS] = Default::default();
        chunk1[5 & 3].push(Job::Buf(BufJob { index: 5, kind: 0, cbv: true, twin: false, addr: 0x1000, len: 64, texel: None, entry: None, clear_img: false }));
        a.take_sharded_chunk(&mut chunk1, None);
        // Interleaved direct push after chunk 1 stays behind chunk 1 and before chunk 2.
        a.push_null_sharded(5, false, false);
        let mut chunk2: [Vec<Job>; DESC_SHARDS] = Default::default();
        chunk2[5 & 3].push(Job::Buf(BufJob { index: 5, kind: 0, cbv: false, twin: true, addr: 0x2000, len: 128, texel: None, entry: Some(1), clear_img: false }));
        a.take_sharded_chunk(&mut chunk2, None);
        // Trailing direct push stays after chunk 2.
        a.push_null_sharded(7, true, true);
        let batch = a.take_batch_jobs(Vec::new, Default::default).expect("chunked batch");
        assert_eq!(batch.len(), 5);
        let BatchJobs::Chunked(chunks) = batch else { panic!("expected chunked batch") };
        assert_eq!(chunks.len(), 5);
        assert!(matches!(chunks[0][5 & 3][..], [Job::Null { index: 5, zero_stride: true, clear_img: true }]));
        assert!(matches!(chunks[1][5 & 3][..], [Job::Buf(BufJob { index: 5, addr: 0x1000, .. })]));
        assert!(matches!(chunks[2][5 & 3][..], [Job::Null { index: 5, zero_stride: false, clear_img: false }]));
        assert!(matches!(chunks[3][5 & 3][..], [Job::Buf(BufJob { index: 5, addr: 0x2000, .. })]));
        assert!(matches!(chunks[4][7 & 3][..], [Job::Null { index: 7, zero_stride: true, clear_img: true }]));
        assert!(a.take_batch_jobs(Vec::new, Default::default).is_none());
    }

    #[test]
    fn null_slot_clear_img_false_skips_image_bindings_and_true_clears_all() {
        const EMPTY_BLOB: Blob = Blob { data: [0; DESC_MAX], len: 0 };
        let mut null = [EMPTY_BLOB; 7];
        for (b, slot) in null.iter_mut().enumerate() {
            *slot = Blob { data: [b as u8; DESC_MAX], len: 32 };
        }
        let boff = [0, 0x10_0000, 0x20_0000, 0x30_0000, 0x40_0000, 0x50_0000, 0x60_0000];
        let dsz = [32; 7];
        let cnt = crate::desc_counts(100);
        let mut writes = Vec::new();
        write_null_slot_desc(&boff, &dsz, &cnt, &null, &mut |sel, off, _| writes.push((sel, off / 0x10_0000)), 5, false);
        assert_eq!(writes.iter().filter(|&&(sel, _)| sel == 0).count(), 9);
        assert!(!writes.iter().any(|&(_, b)| b == 0 || b == 1));

        writes.clear();
        write_null_slot_desc(&boff, &dsz, &cnt, &null, &mut |sel, off, _| writes.push((sel, off / 0x10_0000)), 5, true);
        assert_eq!(writes.iter().filter(|&&(sel, _)| sel == 0).count(), 11);
        assert!(writes.iter().any(|&(_, b)| b == 0));
        assert!(writes.iter().any(|&(_, b)| b == 1));
    }

    #[test]
    fn sparse_window_buf_loc_preserves_unmapped_and_partial_in_window_views_298() {
        use ash::vk::Handle as _;
        let win_buf = vk::Buffer::from_raw(0x1234);
        let win_da = 0x1_0000_0000_0000u64;
        let win = Some((win_buf, win_da));
        // Unmapped in-window VA resolves to win_da + addr instead of permanently nulling the slot.
        let loc = resolve_sparse_buf_loc(None, win, 0x9_0000_0008, 4096).expect("in-window fallback");
        assert_eq!(loc.buffer, win_buf);
        assert_eq!(loc.device_address, win_da + 0x9_0000_0008);
        assert_eq!(loc.remaining, TITLE_WIN_SIZE - 0x9_0000_0008);
        // Partial span in the sparse window expands remaining across trailing unmapped pages.
        let partial = umem::GpuLocation {
            buffer: win_buf,
            offset: 0x5_0000_0000,
            device_address: win_da + 0x5_0000_0000,
            remaining: 64 << 10,
        };
        let full = resolve_sparse_buf_loc(Some(partial), win, 0x5_0000_0000, 256 << 10).expect("expanded");
        assert_eq!(full.remaining, TITLE_WIN_SIZE - 0x5_0000_0000);
        // Null page (< 0x10000), above-window (>= 1 << 37), and non-sparse mode stay None.
        assert!(resolve_sparse_buf_loc(None, win, 0x100, 64).is_none());
        assert!(resolve_sparse_buf_loc(None, win, TITLE_WIN_SIZE, 64).is_none());
        assert!(resolve_sparse_buf_loc(None, None, 0x9_0000_0008, 64).is_none());
    }
}

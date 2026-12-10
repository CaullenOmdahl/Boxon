//! Live Phase 3 host Vulkan BLAS/TLAS construction driven by the `XboxBvhBuilder.dll`
//! passthrough stream (`Call::RtasBuild` and `Call::RtasCopy`).

use super::live_util::{
    bump_ring_offset, coalesce_prop_write_runs, compute_blas_geom_sig, compute_blas_topo_sig,
    dxgi_index_type, dxgi_vertex_format, inst_ring_alloc_cap, is_dynamic_as_flags,
    take_ready_ring_buf, wants_allow_update,
};
use crate::rtas::{RtasPool, blas_triangle_geometry_raw, tlas_instance_geometry};
use crate::{VulkanBackend, dev::Buf};
use ash::vk;
use std::collections::VecDeque;

const SLAB_BYTES: u64 = 64 << 20;
const SOFT_SLABS: usize = 10;
const MAX_SLABS: usize = 32;
const AS_ALIGN: u64 = 256;
const DEFAULT_SCRATCH_BYTES: u64 = 64 << 20;
const INST_RING_POOL_CAP: usize = 3;
const TLAS_RING_SLOTS: usize = 4;
const MAX_TLAS_INSTANCES: usize = 65_536;
const GEOM_STRIDE: usize = 56;
const RETIRE_SERIAL_MARGIN: u64 = 64;
const COMPACT_QUERY_CAP: u32 = 4096;
const COMPACT_DRAIN_BUDGET: usize = 256;

#[derive(Clone, Copy, Debug)]
struct LiveAsHandle {
    accel: vk::AccelerationStructureKHR,
    device_address: u64,
    slab_buf: vk::Buffer,
    offset: u64,
    capacity: u64,
    last_used_frame: u64,
    geom_sig: (u64, u64),
    topo_sig: (u64, u64),
    last_setup_epoch: u64,
    is_static: bool,
    allow_update: bool,
}

struct TlasSlot {
    buf: Buf,
    accel: vk::AccelerationStructureKHR,
    device_address: u64,
    capacity: u64,
    busy_serial: u64,
    used_blas: crate::fx::HashSet<u64>,
}

#[derive(Default)]
struct TlasRing {
    slots: Vec<TlasSlot>,
    cursor: usize,
    active_idx: usize,
}

struct PendingCompact {
    dst_va: u64,
    orig_accel: vk::AccelerationStructureKHR,
    orig_da: u64,
    query_idx: u32,
    ready_serial: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LiveBuildStats {
    pub host_blas_built: u64,
    pub host_blas_reused: u64,
    pub host_blas_updated: u64,
    pub host_blas_skipped_fmt: u64,
    pub host_blas_skipped_unmapped: u64,
    pub host_blas_skipped_oom: u64,
    pub host_tlas_built: u64,
    pub host_tlas_skipped_unmapped: u64,
    pub tlas_inst_total: u64,
    pub tlas_inst_mapped: u64,
    pub tlas_inst_unmapped: u64,
    pub tlas_inst_zero: u64,
    pub tlas_slots_updated: u64,
}

pub(crate) struct LiveRtasState {
    slabs: Vec<Buf>,
    slab_cursor: u64,
    free_ranges: Vec<(u64, vk::Buffer, u64, u64)>,
    guest_blas: crate::fx::HashMap<u64, LiveAsHandle>,
    guest_blas_alias: crate::fx::HashMap<u64, (u64, u64)>,
    tlas_rings: crate::fx::HashMap<u64, TlasRing>,
    scratch: Option<Buf>,
    scratch_cursor: u64,
    setup_epoch: u64,
    blas_builds_pending_barrier: bool,
    blas_update_war_guarded: bool,
    inst_ring: Option<Buf>,
    inst_ring_cursor: u64,
    inst_ring_busy_serial: u64,
    inst_ring_pool: VecDeque<(u64, Buf)>,
    inst_scratch: Vec<u8>,
    used_blas_scratch: crate::fx::HashSet<u64>,
    compact_query_pool: vk::QueryPool,
    free_compact_queries: Vec<u32>,
    pending_prop_writes: Vec<(vk::AccelerationStructureKHR, u32)>,
    pending_compacts: Vec<PendingCompact>,
    pub(crate) stats: LiveBuildStats,
}

impl Default for LiveRtasState {
    fn default() -> Self {
        Self {
            slabs: Vec::new(),
            slab_cursor: 0,
            free_ranges: Vec::new(),
            guest_blas: crate::fx::HashMap::default(),
            guest_blas_alias: crate::fx::HashMap::default(),
            tlas_rings: crate::fx::HashMap::default(),
            scratch: None,
            scratch_cursor: 0,
            // Start at epoch 1 so `last_setup_epoch == 0` in tests/initial handles is never equal.
            setup_epoch: 1,
            blas_builds_pending_barrier: false,
            blas_update_war_guarded: false,
            inst_ring: None,
            inst_ring_cursor: 0,
            inst_ring_busy_serial: 0,
            inst_ring_pool: VecDeque::new(),
            inst_scratch: Vec::new(),
            used_blas_scratch: crate::fx::HashSet::default(),
            compact_query_pool: vk::QueryPool::null(),
            free_compact_queries: Vec::new(),
            pending_prop_writes: Vec::new(),
            pending_compacts: Vec::new(),
            stats: LiveBuildStats::default(),
        }
    }
}

impl std::fmt::Debug for LiveRtasState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveRtasState")
            .field("slabs", &self.slabs.len())
            .field("guest_blas", &self.guest_blas.len())
            .field("tlas_rings", &self.tlas_rings.len())
            .field("stats", &self.stats)
            .finish()
    }
}

impl LiveRtasState {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn blas_address_for(&self, guest_va: u64) -> Option<u64> {
        if guest_va == 0 {
            return None;
        }
        if let Some(h) = self.guest_blas.get(&guest_va) {
            return Some(h.device_address);
        }
        self.guest_blas_alias.get(&guest_va).map(|&(_, da)| da)
    }

    pub(crate) fn blas_address_for_mut(&mut self, guest_va: u64, frame: u64) -> Option<u64> {
        if guest_va == 0 {
            return None;
        }
        if let Some(h) = self.guest_blas.get_mut(&guest_va) {
            if h.last_used_frame != frame {
                h.last_used_frame = frame;
            }
            return Some(h.device_address);
        }
        let &(primary_va, da) = self.guest_blas_alias.get(&guest_va)?;
        if let Some(h) = self.guest_blas.get_mut(&primary_va) && h.last_used_frame != frame {
            h.last_used_frame = frame;
        }
        Some(da)
    }

    pub(crate) fn is_blas_pinned(&self, device_address: u64) -> bool {
        self.tlas_rings
            .values()
            .any(|r| r.slots.iter().any(|s| s.used_blas.contains(&device_address)))
    }

    /// Clears `used_blas` sets on retired non-active `TlasSlot` ring entries (`idx != active_idx`
    /// and `busy_serial <= completed_serial`) so older ring slots do not indefinitely pin BLASes (#194).
    pub(crate) fn release_completed_tlas_pins(&mut self, completed_serial: u64) {
        for ring in self.tlas_rings.values_mut() {
            for (idx, slot) in ring.slots.iter_mut().enumerate() {
                if idx != ring.active_idx && slot.busy_serial <= completed_serial && !slot.used_blas.is_empty() {
                    slot.used_blas.clear();
                }
            }
        }
    }

    pub(crate) fn evict_stale_blas(
        &mut self,
        current_frame: u64,
        min_age: u64,
        retire_serial: u64,
        retired_accels: &mut Vec<vk::AccelerationStructureKHR>,
    ) -> usize {
        let stale: Vec<u64> = self
            .guest_blas
            .iter()
            .filter(|(_, h)| {
                current_frame.saturating_sub(h.last_used_frame) >= min_age
                    && !self.is_blas_pinned(h.device_address)
            })
            .map(|(&va, _)| va)
            .collect();
        let mut evicted_das = Vec::with_capacity(stale.len());
        for va in &stale {
            if let Some(h) = self.guest_blas.remove(va) {
                retired_accels.push(h.accel);
                evicted_das.push(h.device_address);
                self.free_ranges.push((retire_serial, h.slab_buf, h.offset, h.capacity));
            }
        }
        if !evicted_das.is_empty() {
            self.guest_blas_alias.retain(|_, (_, da)| !evicted_das.contains(da));
        }
        stale.len()
    }

    /// Reclaims stale BLAS entries using progressive LRU age floors (`60 -> 15 -> 4` frames).
    pub(crate) fn evict_tiered_blas(
        &mut self,
        current_frame: u64,
        retire_serial: u64,
        retired_accels: &mut Vec<vk::AccelerationStructureKHR>,
    ) -> usize {
        for min_age in [60u64, 15, 4] {
            let n = self.evict_stale_blas(current_frame, min_age, retire_serial, retired_accels);
            if n > 0 {
                return n;
            }
        }
        0
    }

    pub(crate) fn record_alias(&mut self, dst_va: u64, src_va: u64) {
        if dst_va == 0 || src_va == 0 {
            return;
        }
        if let Some(h) = self.guest_blas.get(&src_va) {
            self.guest_blas_alias.insert(dst_va, (src_va, h.device_address));
        } else if let Some(&(primary_va, da)) = self.guest_blas_alias.get(&src_va) {
            self.guest_blas_alias.insert(dst_va, (primary_va, da));
        }
    }

    /// Sorts and merges contiguous completed free slab intervals on the same `slab_buf`.
    fn coalesce_free_ranges(&mut self, completed_serial: u64) {
        use vk::Handle;
        if self.free_ranges.len() <= 1 {
            return;
        }
        let mut ready = Vec::with_capacity(self.free_ranges.len());
        let mut pending = Vec::new();
        for item in self.free_ranges.drain(..) {
            if item.0 <= completed_serial {
                ready.push(item);
            } else {
                pending.push(item);
            }
        }
        ready.sort_unstable_by_key(|&(serial, buf, off, _)| (buf.as_raw(), off, serial));
        let mut merged: Vec<(u64, vk::Buffer, u64, u64)> = Vec::with_capacity(ready.len());
        for (serial, buf, off, cap) in ready {
            if let Some(last) = merged.last_mut()
                && last.1 == buf
                && last.2.saturating_add(last.3) == off
            {
                last.0 = last.0.max(serial);
                last.3 = last.3.saturating_add(cap);
            } else {
                merged.push((serial, buf, off, cap));
            }
        }
        merged.extend(pending);
        self.free_ranges = merged;
    }

    fn ready_free_bytes(&self, completed_serial: u64) -> u64 {
        self.free_ranges
            .iter()
            .filter(|&&(ready, _, _, _)| ready <= completed_serial)
            .map(|&(_, _, _, cap)| cap)
            .sum()
    }

    /// Reclaims non-tail `SLAB_BYTES` slabs whose entire capacity is free and past `completed_serial`
    /// back to Vulkan so peak RTAS bursts do not permanently strand 64 MiB slabs in VRAM (#194).
    pub(crate) fn reclaim_empty_slabs(&mut self, completed_serial: u64) -> Vec<Buf> {
        if self.slabs.is_empty() {
            return Vec::new();
        }
        self.coalesce_free_ranges(completed_serial);
        let mut reclaimed = Vec::new();
        let mut i = 0;
        // Preserve `self.slabs.last()` as the active tail bump slab (never `swap_remove` the tail into index `i`).
        while i + 1 < self.slabs.len() {
            let slab_buf = self.slabs[i].buf;
            let slab_size = self.slabs[i].size;
            let full_pos = self.free_ranges.iter().position(|&(ready, buf, off, cap)| {
                ready <= completed_serial && buf == slab_buf && off == 0 && cap >= slab_size
            });
            if let Some(pos) = full_pos
                && !self.guest_blas.values().any(|h| h.slab_buf == slab_buf)
            {
                self.free_ranges.swap_remove(pos);
                reclaimed.push(self.slabs.remove(i));
            } else {
                i += 1;
            }
        }
        if let Some(tail) = self.slabs.last()
            && self.slab_cursor > 0
            && !self.guest_blas.values().any(|h| h.slab_buf == tail.buf)
            && let Some(pos) = self.free_ranges.iter().position(|&(ready, buf, off, cap)| {
                ready <= completed_serial && buf == tail.buf && off == 0 && cap >= self.slab_cursor
            })
        {
            self.free_ranges.swap_remove(pos);
            self.slab_cursor = 0;
        }
        reclaimed
    }

    fn take_free_range(&mut self, size: u64, completed_serial: u64) -> Option<(vk::Buffer, u64, u64)> {
        let pick_best = |ranges: &[(u64, vk::Buffer, u64, u64)]| {
            ranges
                .iter()
                .enumerate()
                .filter(|&(_, &(ready, _, _, cap))| ready <= completed_serial && cap >= size)
                .min_by_key(|&(_, &(_, _, _, cap))| cap)
                .map(|(i, _)| i)
        };
        let idx = match pick_best(&self.free_ranges) {
            Some(i) => i,
            None => {
                if self.free_ranges.len() <= 1 {
                    return None;
                }
                self.coalesce_free_ranges(completed_serial);
                pick_best(&self.free_ranges)?
            }
        };
        let (ready, buf, off, cap) = self.free_ranges.swap_remove(idx);
        if cap >= size + AS_ALIGN {
            self.free_ranges.push((ready, buf, off + size, cap - size));
            Some((buf, off, size))
        } else {
            Some((buf, off, cap))
        }
    }

    fn alloc_slab_range(
        &mut self,
        d: &crate::dev::Dev,
        need: u64,
        completed_serial: u64,
    ) -> Option<(vk::Buffer, u64, u64, bool)> {
        let size = RtasPool::align_scratch(need.max(AS_ALIGN), AS_ALIGN);
        if size > SLAB_BYTES {
            return None;
        }
        if let Some((buf, off, cap)) = self.take_free_range(size, completed_serial) {
            return Some((buf, off, cap, true));
        }
        if let Some(slab) = self.slabs.last() {
            let off = RtasPool::align_scratch(self.slab_cursor, AS_ALIGN);
            if off + size <= slab.size {
                self.slab_cursor = off + size;
                return Some((slab.buf, off, size, false));
            }
        }
        if self.slabs.len() >= MAX_SLABS {
            return None;
        }
        let prev_tail = self.slabs.last().and_then(|s| {
            let off = RtasPool::align_scratch(self.slab_cursor, AS_ALIGN);
            (off < s.size).then_some((s.buf, off, s.size - off))
        });
        let slab = d
            .buffer(
                SLAB_BYTES,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
                false,
            )
            .ok()?;
        // INVARIANT (#194): Record the unused `[off, slab.size)` tail of the rotated slab into
        // `free_ranges` so `coalesce_free_ranges` + `reclaim_empty_slabs` can merge the entire
        // 64 MiB capacity and free emptied slabs back to Vulkan.
        if let Some((pbuf, poff, pcap)) = prev_tail {
            self.free_ranges.push((0, pbuf, poff, pcap));
        }
        let buf = slab.buf;
        self.slabs.push(slab);
        self.slab_cursor = size;
        Some((buf, 0, size, false))
    }

    fn alloc_scratch_slice(&mut self, d: &crate::dev::Dev, align: u64, need: u64, retired_temps: &mut Vec<Buf>) -> Result<(u64, bool), String> {
        let need = need.max(256);
        if let Some(b) = &self.scratch
            && let Some((addr, _, wrapped)) = bump_ring_offset(&mut self.scratch_cursor, b.addr, b.size, align, need)
        {
            return Ok((addr, wrapped));
        }
        let aligned_need = RtasPool::align_scratch(need, align) + align;
        let cap = aligned_need.max(DEFAULT_SCRATCH_BYTES).next_power_of_two();
        let buf = d.buffer(cap, vk::BufferUsageFlags::STORAGE_BUFFER, false)?;
        if let Some(old) = self.scratch.replace(buf) {
            retired_temps.push(old);
        }
        self.scratch_cursor = 0;
        let b = self.scratch.as_ref().expect("scratch set above");
        let (addr, _, _) = bump_ring_offset(&mut self.scratch_cursor, b.addr, b.size, align, need)
            .ok_or_else(|| "scratch allocation exceeded buffer size".to_string())?;
        Ok((addr, false))
    }

    // INVARIANT (#131): Never wrap `inst_ring` over uncompleted GPU reads; rotate to a pooled
    // completed buffer (`busy_serial <= completed_serial`) or allocate a fresh buffer instead.
    fn alloc_inst_slice(
        &mut self,
        d: &crate::dev::Dev,
        need_bytes: u64,
        submit_serial: u64,
        completed_serial: u64,
        retired_temps: &mut Vec<Buf>,
    ) -> Result<(*mut u8, u64), String> {
        let need = need_bytes.max(64);
        if let Some(b) = &self.inst_ring {
            let mut probe = self.inst_ring_cursor;
            if let Some((addr, off, wrapped)) = bump_ring_offset(&mut probe, b.addr, b.size, 16, need)
                && (!wrapped || self.inst_ring_busy_serial <= completed_serial)
            {
                self.inst_ring_cursor = probe;
                self.inst_ring_busy_serial = if wrapped { submit_serial } else { self.inst_ring_busy_serial.max(submit_serial) };
                return Ok((unsafe { b.ptr.add(off as usize) }, addr));
            }
        }
        let aligned_need = need + 16;
        let buf = if let Some(reused) = take_ready_ring_buf(
            &mut self.inst_ring_pool,
            completed_serial,
            aligned_need,
            retired_temps,
            |b| b.size,
        ) {
            reused
        } else {
            let cap = inst_ring_alloc_cap(aligned_need);
            d.buffer(cap, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, true)?
        };
        if let Some(old) = self.inst_ring.replace(buf) {
            self.inst_ring_pool.push_back((self.inst_ring_busy_serial, old));
            if self.inst_ring_pool.len() > INST_RING_POOL_CAP
                && let Some((_, evicted)) = self.inst_ring_pool.pop_front()
            {
                retired_temps.push(evicted);
            }
        }
        self.inst_ring_cursor = 0;
        let b = self.inst_ring.as_ref().expect("inst_ring set above");
        let (addr, off, _) = bump_ring_offset(&mut self.inst_ring_cursor, b.addr, b.size, 16, need)
            .ok_or_else(|| "instance ring allocation exceeded buffer size".to_string())?;
        self.inst_ring_busy_serial = submit_serial;
        Ok((unsafe { b.ptr.add(off as usize) }, addr))
    }

    fn ensure_compact_query_pool(&mut self, d: &crate::dev::Dev) -> Option<(vk::QueryPool, u32)> {
        if self.compact_query_pool == vk::QueryPool::null() {
            let ci = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
                .query_count(COMPACT_QUERY_CAP);
            let pool = unsafe { d.dev.create_query_pool(&ci, None) }.ok()?;
            self.compact_query_pool = pool;
            self.free_compact_queries = (0..COMPACT_QUERY_CAP).rev().collect();
        }
        let q_idx = self.free_compact_queries.pop()?;
        Some((self.compact_query_pool, q_idx))
    }

    pub(crate) unsafe fn destroy_all(
        &mut self,
        dev: &ash::Device,
        accel_fn: &ash::khr::acceleration_structure::Device,
    ) {
        for (_, h) in self.guest_blas.drain() {
            if h.accel != vk::AccelerationStructureKHR::null() {
                unsafe { accel_fn.destroy_acceleration_structure(h.accel, None) };
            }
        }
        for (_, mut ring) in self.tlas_rings.drain() {
            for slot in ring.slots.drain(..) {
                unsafe {
                    if slot.accel != vk::AccelerationStructureKHR::null() {
                        accel_fn.destroy_acceleration_structure(slot.accel, None);
                    }
                    dev.destroy_buffer(slot.buf.buf, None);
                    dev.free_memory(slot.buf.mem, None);
                }
            }
        }
        for slab in self.slabs.drain(..) {
            unsafe {
                dev.destroy_buffer(slab.buf, None);
                dev.free_memory(slab.mem, None);
            }
        }
        if let Some(scratch) = self.scratch.take() {
            unsafe {
                dev.destroy_buffer(scratch.buf, None);
                dev.free_memory(scratch.mem, None);
            }
        }
        if let Some(inst_ring) = self.inst_ring.take() {
            unsafe {
                dev.destroy_buffer(inst_ring.buf, None);
                dev.free_memory(inst_ring.mem, None);
            }
        }
        for (_, b) in self.inst_ring_pool.drain(..) {
            unsafe {
                dev.destroy_buffer(b.buf, None);
                dev.free_memory(b.mem, None);
            }
        }
        if self.compact_query_pool != vk::QueryPool::null() {
            unsafe { dev.destroy_query_pool(self.compact_query_pool, None) };
            self.compact_query_pool = vk::QueryPool::null();
        }
        self.free_compact_queries.clear();
        self.pending_prop_writes.clear();
        self.pending_compacts.clear();
        self.free_ranges.clear();
        self.guest_blas_alias.clear();
        self.slab_cursor = 0;
        self.scratch_cursor = 0;
        self.inst_ring_cursor = 0;
        self.inst_ring_busy_serial = 0;
        self.setup_epoch = self.setup_epoch.wrapping_add(1).max(1);
        self.blas_builds_pending_barrier = false;
        self.blas_update_war_guarded = false;
    }

    /// Resets per-`setup`-command-buffer barrier tracking after `take_setup()` emits `barrier_all`
    /// and closes `self.setup` (#196).
    #[inline]
    pub(crate) fn on_setup_flushed(&mut self) {
        self.setup_epoch = self.setup_epoch.wrapping_add(1).max(1);
        self.blas_builds_pending_barrier = false;
        self.blas_update_war_guarded = false;
    }
}

impl VulkanBackend {
    /// Telemetry + live Phase 3 Vulkan BLAS/TLAS build hook invoked from `live.rs` on `RtasBuild`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn handle_rtas_build(
        &mut self,
        kind: u8,
        dst_va: u64,
        src_va: u64,
        flags: u32,
        as_type: u32,
        num_descs: u32,
        instances_va: u64,
        geoms: &[u8],
    ) {
        self.rtas.note_build(kind, dst_va, as_type, num_descs, instances_va, geoms);
        if !crate::rtas::hw_rt_enabled() || self.accel_fn.is_none() || self.tm.is_none() || dst_va == 0 {
            return;
        }
        match as_type {
            1 => self.live_build_blas(dst_va, src_va, flags, geoms),
            0 => self.live_build_tlas(dst_va, flags, num_descs, instances_va),
            _ => {}
        }
    }

    /// Telemetry + alias tracking hook invoked from `live.rs` on `RtasCopy`.
    pub(crate) fn handle_rtas_copy(&mut self, dst_va: u64, src_va: u64, mode: u32) {
        self.rtas.note_copy(dst_va, src_va, mode);
        self.rtas.live.record_alias(dst_va, src_va);
        if let Some(tlas_da) = self.rtas.tlas_address_for(src_va) {
            let slots = self.rtas.register_guest_tlas(dst_va, tlas_da);
            self.write_as_slots(&slots, tlas_da);
            self.rtas.live.stats.tlas_slots_updated += slots.len() as u64;
        }
    }

    fn live_build_blas(&mut self, dst_va: u64, src_va: u64, guest_flags: u32, geoms: &[u8]) {
        if geoms.is_empty() {
            return;
        }
        let Some(tm) = self.tm.as_ref() else { return };
        let Some(accel_fn) = self.accel_fn.clone() else { return };

        let cap = geoms.len() / GEOM_STRIDE;
        let mut vk_geoms = Vec::with_capacity(cap);
        let mut vk_ranges = Vec::with_capacity(cap);
        let mut prim_counts = Vec::with_capacity(cap);
        let mut resolved_addrs = Vec::with_capacity(cap);
        let mut topo_words = Vec::with_capacity(cap);
        let mut blas_pins: Vec<(u64, u64)> = Vec::with_capacity(cap * 3);

        for chunk in geoms.chunks_exact(GEOM_STRIDE) {
            let geom_type = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let g_flags = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let index_fmt = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            let vertex_fmt = u32::from_le_bytes(chunk[12..16].try_into().unwrap());
            let index_count = u32::from_le_bytes(chunk[16..20].try_into().unwrap());
            let vertex_count = u32::from_le_bytes(chunk[20..24].try_into().unwrap());
            let index_va = u64::from_le_bytes(chunk[24..32].try_into().unwrap());
            let vertex_va = u64::from_le_bytes(chunk[32..40].try_into().unwrap());
            let vertex_stride = u64::from_le_bytes(chunk[40..48].try_into().unwrap());
            let transform_va = u64::from_le_bytes(chunk[48..56].try_into().unwrap());

            if geom_type != 0 || vertex_va == 0 || vertex_count == 0 {
                continue;
            }
            let Some((vfmt, min_vbytes)) = dxgi_vertex_format(vertex_fmt) else {
                self.rtas.live.stats.host_blas_skipped_fmt += 1;
                return;
            };
            let Some((itype, ibytes)) = dxgi_index_type(index_fmt) else {
                self.rtas.live.stats.host_blas_skipped_fmt += 1;
                return;
            };
            let stride = vertex_stride.max(min_vbytes);
            let Some(v_bytes) = u64::from(vertex_count).checked_mul(stride) else { return };
            let prim_count = if itype != vk::IndexType::NONE_KHR { index_count / 3 } else { vertex_count / 3 };
            if prim_count == 0 || v_bytes == 0 {
                continue;
            }
            let Some(v_loc) = tm.locate_span(vertex_va, v_bytes).filter(|l| l.remaining >= v_bytes) else {
                self.rtas.live.stats.host_blas_skipped_unmapped += 1;
                return;
            };
            blas_pins.push((vertex_va, v_bytes));
            use vk::Handle;
            let (i_da, i_buf, i_off) = if itype != vk::IndexType::NONE_KHR {
                let i_bytes = u64::from(index_count) * ibytes;
                if index_va == 0 || i_bytes == 0 {
                    return;
                }
                let Some(i_loc) = tm.locate_span(index_va, i_bytes).filter(|l| l.remaining >= i_bytes) else {
                    self.rtas.live.stats.host_blas_skipped_unmapped += 1;
                    return;
                };
                blas_pins.push((index_va, i_bytes));
                (i_loc.device_address, i_loc.buffer.as_raw(), i_loc.offset)
            } else {
                (0, 0, 0)
            };
            let (t_da, t_buf, t_off) = if transform_va != 0 {
                let Some(t_loc) = tm.locate_span(transform_va, 48).filter(|l| l.remaining >= 48) else {
                    self.rtas.live.stats.host_blas_skipped_unmapped += 1;
                    return;
                };
                blas_pins.push((transform_va, 48));
                (t_loc.device_address, t_loc.buffer.as_raw(), t_loc.offset)
            } else {
                (0, 0, 0)
            };
            let geom_flags = if g_flags & 1 != 0 { vk::GeometryFlagsKHR::OPAQUE } else { vk::GeometryFlagsKHR::empty() };
            let (g, r) = blas_triangle_geometry_raw(
                vfmt,
                v_loc.device_address,
                stride,
                vertex_count,
                itype,
                i_da,
                t_da,
                prim_count,
                geom_flags,
            );
            vk_geoms.push(g);
            vk_ranges.push(r);
            prim_counts.push(prim_count);
            resolved_addrs.push([v_loc.device_address, v_loc.buffer.as_raw(), v_loc.offset, i_da, i_buf, i_off, t_da, t_buf, t_off]);
            topo_words.push([
                u64::from(geom_flags.as_raw()),
                vfmt.as_raw() as u64,
                u64::from(vertex_count),
                itype.as_raw() as u64,
                u64::from(t_da != 0),
                u64::from(prim_count),
            ]);
        }

        if vk_geoms.is_empty() {
            return;
        }
        for (va, sz) in blas_pins {
            self.pins.pin_transient(va, sz);
        }
        let is_dynamic = is_dynamic_as_flags(guest_flags);
        let allow_update = is_dynamic && wants_allow_update(guest_flags);
        let geom_sig = compute_blas_geom_sig(guest_flags, geoms, &resolved_addrs);
        if !is_dynamic
            && let Some(existing) = self.rtas.live.guest_blas.get_mut(&dst_va)
            && existing.is_static
            && existing.geom_sig == geom_sig
        {
            existing.last_used_frame = self.present_no;
            self.rtas.live.stats.host_blas_reused += 1;
            return;
        }
        let build_flags = if is_dynamic {
            if allow_update {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
                    | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
            } else {
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
            }
        } else {
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION
        };
        let topo_sig = compute_blas_topo_sig(build_flags, &topo_words);
        let setup_epoch = self.rtas.live.setup_epoch;
        let align = self.rtas.scratch_min_alignment;

        // INVARIANT (#196): When the guest requests `PERFORM_UPDATE` (`guest_flags & 0x20 != 0`)
        // on a dynamic BLAS whose `topo_sig` matches an existing `ALLOW_UPDATE` handle (and which
        // has not already been mutated in the current `setup_epoch`), refit in-place via
        // `vk::BuildAccelerationStructureModeKHR::UPDATE` (`sizes.update_scratch_size`) behind a
        // single per-setup-CB WAR barrier against prior queue submissions' ray-query/TLAS reads,
        // avoiding 62/frame full BVH rebuilds and slab/handle churn.
        let src_lookup_va = if src_va != 0 { src_va } else { dst_va };
        let can_refit_existing = (guest_flags & 0x20 != 0)
            && allow_update
            && self.rtas.live.guest_blas.get(&src_lookup_va).is_some_and(|s| s.allow_update && s.topo_sig == topo_sig)
            && self.rtas.live.guest_blas.get(&dst_va).is_some_and(|d| {
                d.allow_update && d.topo_sig == topo_sig && d.last_setup_epoch != setup_epoch
            });
        if can_refit_existing {
            let src_accel = self.rtas.live.guest_blas[&src_lookup_va].accel;
            let dst_accel = self.rtas.live.guest_blas[&dst_va].accel;
            let mut update_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(build_flags)
                .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
                .src_acceleration_structure(src_accel)
                .dst_acceleration_structure(dst_accel)
                .geometries(&vk_geoms);
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe {
                accel_fn.get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &update_info,
                    &prim_counts,
                    &mut sizes,
                );
            }
            if let Ok((scratch_addr, scratch_wrapped)) =
                self.rtas.live.alloc_scratch_slice(&self.d, align, sizes.update_scratch_size, &mut self.setup_temps)
            {
                update_info = update_info.scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
                let need_war = !self.rtas.live.blas_update_war_guarded;
                if self.record_setup(|d, cb| unsafe {
                    if need_war || scratch_wrapped {
                        let mut barriers = Vec::with_capacity(2);
                        if need_war {
                            barriers.push(
                                vk::MemoryBarrier2::default()
                                    .src_stage_mask(
                                        vk::PipelineStageFlags2::COMPUTE_SHADER
                                            | vk::PipelineStageFlags2::FRAGMENT_SHADER
                                            | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                                    )
                                    .src_access_mask(
                                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                                            | vk::AccessFlags2::SHADER_READ,
                                    )
                                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                                    .dst_access_mask(
                                        vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                                    ),
                            );
                        }
                        if scratch_wrapped {
                            barriers.push(crate::rtas::scratch_uav_barrier());
                        }
                        d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&barriers));
                    }
                    accel_fn.cmd_build_acceleration_structures(cb, std::slice::from_ref(&update_info), &[&vk_ranges]);
                }).is_ok() {
                    self.rtas.live.blas_update_war_guarded = true;
                    self.rtas.live.blas_builds_pending_barrier = true;
                    if let Some(dst_h) = self.rtas.live.guest_blas.get_mut(&dst_va) {
                        dst_h.last_used_frame = self.present_no;
                        dst_h.geom_sig = geom_sig;
                        dst_h.last_setup_epoch = setup_epoch;
                    }
                    self.rtas.live.stats.host_blas_updated += 1;
                    return;
                }
            }
        }

        let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(build_flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&vk_geoms);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut sizes,
            );
        }
        let completed = self.completed_serial();
        if let Some(old) = self.rtas.live.guest_blas.remove(&dst_va) {
            let retire = self.serial + if self.rtas.live.is_blas_pinned(old.device_address) { RETIRE_SERIAL_MARGIN } else { 2 };
            self.rtas.queue_retire(retire, old.accel, vk::Buffer::null(), vk::DeviceMemory::null());
            self.rtas.live.free_ranges.push((retire, old.slab_buf, old.offset, old.capacity));
            self.rtas.live.guest_blas_alias.retain(|_, &mut (_, da)| da != old.device_address);
        }
        let alloc = match self.rtas.live.alloc_slab_range(&self.d, sizes.acceleration_structure_size, completed) {
            Some(found) => Some(found),
            None => {
                self.drain_blas_compactions_with(completed);
                self.rtas.live.coalesce_free_ranges(completed);
                if let Some(found) = self.rtas.live.alloc_slab_range(&self.d, sizes.acceleration_structure_size, completed) {
                    Some(found)
                } else {
                    let mut accels = Vec::new();
                    let retire = self.serial + 2;
                    let evicted = self.rtas.live.evict_tiered_blas(self.present_no, retire, &mut accels);
                    for a in accels {
                        self.rtas.queue_retire(retire, a, vk::Buffer::null(), vk::DeviceMemory::null());
                    }
                    self.rtas.live.coalesce_free_ranges(completed);
                    if evicted > 0 || !self.rtas.live.free_ranges.is_empty() {
                        self.rtas.live.alloc_slab_range(&self.d, sizes.acceleration_structure_size, completed)
                    } else {
                        None
                    }
                }
            }
        };
        let Some((slab_buf, offset, capacity, reused)) = alloc else {
            self.rtas.live.stats.host_blas_skipped_oom += 1;
            return;
        };
        let Ok((scratch_addr, scratch_wrapped)) = self.rtas.live.alloc_scratch_slice(&self.d, align, sizes.build_scratch_size, &mut self.setup_temps) else {
            self.rtas.live.stats.host_blas_skipped_oom += 1;
            return;
        };
        let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(slab_buf)
            .offset(offset)
            .size(sizes.acceleration_structure_size.max(AS_ALIGN))
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        let Ok(accel) = (unsafe { accel_fn.create_acceleration_structure(&as_ci, None) }) else {
            self.rtas.live.stats.host_blas_skipped_oom += 1;
            return;
        };
        let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(accel);
        let device_address = unsafe { accel_fn.get_acceleration_structure_device_address(&addr_info) };
        build_info = build_info
            .dst_acceleration_structure(accel)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });

        // INVARIANT (#196): Static BLAS builds use disjoint scratch slices and defer their
        // `cmd_write_acceleration_structures_properties` to `flush_blas_prop_writes()` (called
        // before TLAS build and in `take_setup()`) so all BLAS builds in a setup batch run in
        // parallel behind one shared `scratch_uav_barrier()`.
        let compact_query = if !is_dynamic {
            self.rtas.live.ensure_compact_query_pool(&self.d)
        } else {
            None
        };
        if self.record_setup(|d, cb| unsafe {
            if scratch_wrapped {
                let b = [crate::rtas::scratch_uav_barrier()];
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
            }
            accel_fn.cmd_build_acceleration_structures(cb, std::slice::from_ref(&build_info), &[&vk_ranges]);
        }).is_err() {
            if let Some((_, q_idx)) = compact_query {
                self.rtas.live.free_compact_queries.push(q_idx);
            }
            unsafe { accel_fn.destroy_acceleration_structure(accel, None) };
            return;
        }
        self.rtas.live.blas_builds_pending_barrier = true;
        if let Some((_, q_idx)) = compact_query {
            self.rtas.live.pending_prop_writes.push((accel, q_idx));
            self.rtas.live.pending_compacts.push(PendingCompact {
                dst_va,
                orig_accel: accel,
                orig_da: device_address,
                query_idx: q_idx,
                ready_serial: self.serial + 2,
            });
        }
        self.rtas.live.guest_blas.insert(dst_va, LiveAsHandle {
            accel,
            device_address,
            slab_buf,
            offset,
            capacity,
            last_used_frame: self.present_no,
            geom_sig,
            topo_sig,
            last_setup_epoch: setup_epoch,
            is_static: !is_dynamic,
            allow_update,
        });
        if reused {
            self.rtas.live.stats.host_blas_reused += 1;
        } else {
            self.rtas.live.stats.host_blas_built += 1;
        }
    }

    /// Flushes deferred static BLAS compaction-size property queries behind one shared
    /// `scratch_uav_barrier()` so queued BLAS builds execute in parallel rather than serially.
    pub(crate) fn flush_blas_prop_writes(&mut self) {
        if self.rtas.live.pending_prop_writes.is_empty() {
            return;
        }
        let writes = std::mem::take(&mut self.rtas.live.pending_prop_writes);
        let qpool = self.rtas.live.compact_query_pool;
        let Some(accel_fn) = self.accel_fn.clone() else {
            return;
        };
        if qpool == vk::QueryPool::null() {
            return;
        }
        let runs = coalesce_prop_write_runs(&writes);
        if self.record_setup(|d, cb| unsafe {
            let b = [crate::rtas::scratch_uav_barrier()];
            d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
            for (first_q, accels) in &runs {
                d.dev.cmd_reset_query_pool(cb, qpool, *first_q, accels.len() as u32);
                accel_fn.cmd_write_acceleration_structures_properties(
                    cb,
                    accels,
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    qpool,
                    *first_q,
                );
            }
        }).is_ok() {
            self.rtas.live.blas_builds_pending_barrier = false;
        }
    }

    fn drain_blas_compactions_with(&mut self, completed: u64) {
        if self.rtas.live.pending_compacts.is_empty()
            || self.rtas.live.compact_query_pool == vk::QueryPool::null()
            || !self.rtas.live.pending_compacts.iter().any(|p| p.ready_serial <= completed)
        {
            return;
        }
        let Some(accel_fn) = self.accel_fn.clone() else { return };
        let qpool = self.rtas.live.compact_query_pool;
        let pending = std::mem::take(&mut self.rtas.live.pending_compacts);
        let mut remaining = Vec::new();
        let mut drained = 0usize;
        let mut batch = Vec::new();

        for p in pending {
            if p.ready_serial > completed || drained >= COMPACT_DRAIN_BUDGET {
                remaining.push(p);
                continue;
            }
            let Some(old_cap) = self
                .rtas
                .live
                .guest_blas
                .get(&p.dst_va)
                .filter(|h| h.device_address == p.orig_da)
                .map(|h| h.capacity)
            else {
                self.rtas.live.free_compact_queries.push(p.query_idx);
                continue;
            };
            let mut sz = [0u64; 1];
            let res = unsafe {
                self.d.dev.get_query_pool_results(
                    qpool,
                    p.query_idx,
                    &mut sz,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            match res {
                Err(vk::Result::NOT_READY) => {
                    remaining.push(p);
                    continue;
                }
                Err(_) => {
                    self.rtas.live.free_compact_queries.push(p.query_idx);
                    continue;
                }
                Ok(()) => {
                    self.rtas.live.free_compact_queries.push(p.query_idx);
                }
            }
            drained += 1;
            let compacted = RtasPool::align_scratch(sz[0].max(AS_ALIGN), AS_ALIGN);
            if sz[0] == 0 || compacted + (old_cap / 8).max(AS_ALIGN) > old_cap {
                continue;
            }
            let Some((slab_buf, offset, capacity, _)) =
                self.rtas.live.alloc_slab_range(&self.d, compacted, completed)
            else {
                continue;
            };
            let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(slab_buf)
                .offset(offset)
                .size(compacted)
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
            let Ok(compact_accel) = (unsafe { accel_fn.create_acceleration_structure(&as_ci, None) }) else {
                self.rtas.live.free_ranges.push((completed, slab_buf, offset, capacity));
                continue;
            };
            let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(compact_accel);
            let compact_da = unsafe { accel_fn.get_acceleration_structure_device_address(&addr_info) };
            batch.push((p, compact_accel, compact_da, slab_buf, offset, capacity));
        }

        if !batch.is_empty() {
            let copy_ok = self.record_setup(|d, cb| unsafe {
                for &(ref p, compact_accel, ..) in &batch {
                    let copy_info = vk::CopyAccelerationStructureInfoKHR::default()
                        .src(p.orig_accel)
                        .dst(compact_accel)
                        .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
                    accel_fn.cmd_copy_acceleration_structure(cb, &copy_info);
                }
                let barrier = [crate::rtas::scratch_uav_barrier()];
                let dep = vk::DependencyInfo::default().memory_barriers(&barrier);
                d.dev.cmd_pipeline_barrier2(cb, &dep);
            });
            if copy_ok.is_err() {
                for (_, compact_accel, _, slab_buf, offset, capacity) in batch {
                    unsafe { accel_fn.destroy_acceleration_structure(compact_accel, None) };
                    self.rtas.live.free_ranges.push((completed, slab_buf, offset, capacity));
                }
            } else {
                for (p, compact_accel, compact_da, slab_buf, offset, capacity) in batch {
                    let Some(old) = self.rtas.live.guest_blas.get_mut(&p.dst_va) else {
                        unsafe { accel_fn.destroy_acceleration_structure(compact_accel, None) };
                        self.rtas.live.free_ranges.push((completed, slab_buf, offset, capacity));
                        continue;
                    };
                    let last_used_frame = old.last_used_frame;
                    let geom_sig = old.geom_sig;
                    let topo_sig = old.topo_sig;
                    let last_setup_epoch = old.last_setup_epoch;
                    let is_static = old.is_static;
                    let allow_update = old.allow_update;
                    let old_entry = std::mem::replace(
                        old,
                        LiveAsHandle {
                            accel: compact_accel,
                            device_address: compact_da,
                            slab_buf,
                            offset,
                            capacity,
                            last_used_frame,
                            geom_sig,
                            topo_sig,
                            last_setup_epoch,
                            is_static,
                            allow_update,
                        },
                    );
                    for (_, da) in self.rtas.live.guest_blas_alias.values_mut() {
                        if *da == p.orig_da {
                            *da = compact_da;
                        }
                    }
                    let retire = self.serial + if self.rtas.live.is_blas_pinned(p.orig_da) { RETIRE_SERIAL_MARGIN } else { 2 };
                    self.rtas.queue_retire(retire, old_entry.accel, vk::Buffer::null(), vk::DeviceMemory::null());
                    self.rtas.live.free_ranges.push((retire, old_entry.slab_buf, old_entry.offset, old_entry.capacity));
                }
            }
        }

        self.rtas.live.pending_compacts.extend(remaining);
    }

    fn live_build_tlas(&mut self, dst_va: u64, guest_flags: u32, num_descs: u32, instances_va: u64) {
        if !self.rtas.live.pending_compacts.is_empty() {
            let t_drain = crate::tick::Tick::now();
            let c = self.completed_serial();
            self.drain_blas_compactions_with(c);
            self.pf("rtas:  tlas drain_compacts", t_drain);
        }
        let count = (num_descs as usize).min(MAX_TLAS_INSTANCES);
        if count == 0 || instances_va == 0 {
            return;
        }
        let Some(tm) = self.tm.as_ref() else { return };
        let Some(accel_fn) = self.accel_fn.clone() else { return };

        let byte_len = count * 64;
        let mut raw = std::mem::take(&mut self.rtas.live.inst_scratch);
        raw.resize(byte_len, 0);
        let t_read = crate::tick::Tick::now();
        let read_res = tm.m.read_backing(instances_va as usize, &mut raw);
        self.pf("rtas:  tlas read_backing", t_read);
        if read_res.is_err() {
            self.rtas.live.inst_scratch = raw;
            self.rtas.live.stats.host_tlas_skipped_unmapped += 1;
            return;
        }
        self.pins.pin_transient(instances_va, byte_len as u64);

        let t_map = crate::tick::Tick::now();
        let (mut total, mut mapped, mut unmapped, mut zero) = (0u64, 0u64, 0u64, 0u64);
        let mut used_blas = std::mem::take(&mut self.rtas.live.used_blas_scratch);
        used_blas.clear();
        let frame_no = self.present_no;
        let (mut last_va, mut last_da, mut last_ins) = (0u64, 0u64, 0u64);
        for chunk in raw.chunks_exact_mut(64) {
            total += 1;
            let guest_blas_va = u64::from_le_bytes(chunk[56..64].try_into().unwrap());
            if guest_blas_va == 0 {
                zero += 1;
            } else if let Some(da) = if guest_blas_va == last_va {
                Some(last_da)
            } else {
                let found = self.rtas.live.blas_address_for_mut(guest_blas_va, frame_no);
                if let Some(d) = found {
                    last_va = guest_blas_va;
                    last_da = d;
                }
                found
            } {
                if da != last_ins {
                    used_blas.insert(da);
                    last_ins = da;
                }
                chunk[56..64].copy_from_slice(&da.to_le_bytes());
                mapped += 1;
            } else {
                chunk[56..64].copy_from_slice(&0u64.to_le_bytes());
                unmapped += 1;
            }
        }
        self.rtas.live.stats.tlas_inst_total += total;
        self.rtas.live.stats.tlas_inst_mapped += mapped;
        self.rtas.live.stats.tlas_inst_unmapped += unmapped;
        self.rtas.live.stats.tlas_inst_zero += zero;

        let build_serial = self.serial + 1;
        let mut completed = self.done_serial;
        let inst_needs_refresh = self
            .rtas
            .live
            .inst_ring
            .as_ref()
            .is_some_and(|b| self.rtas.live.inst_ring_cursor + (byte_len as u64).max(64) + 16 > b.size && self.rtas.live.inst_ring_busy_serial > completed);
        if inst_needs_refresh {
            completed = self.completed_serial();
        }
        let inst_alloc = self.rtas.live.alloc_inst_slice(&self.d, byte_len as u64, build_serial, completed, &mut self.setup_temps);
        let Ok((inst_ptr, ibuf_addr)) = inst_alloc else {
            self.rtas.live.used_blas_scratch = used_blas;
            self.rtas.live.inst_scratch = raw;
            self.pf("rtas:  tlas map+copy_insts", t_map);
            return;
        };
        unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), inst_ptr, byte_len) };
        self.rtas.live.inst_scratch = raw;
        self.pf("rtas:  tlas map+copy_insts", t_map);

        let t_rec = crate::tick::Tick::now();
        let (geom, range) = tlas_instance_geometry(ibuf_addr, count as u32);
        let geoms = [geom];
        let ranges = [range];
        let build_flags = if is_dynamic_as_flags(guest_flags) {
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
        } else {
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
        };
        let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(build_flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            accel_fn.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[count as u32],
                &mut sizes,
            );
        }
        let alloc_bytes = sizes.acceleration_structure_size.max(64 << 10).next_power_of_two();
        let align = self.rtas.scratch_min_alignment;
        let Ok((scratch_addr, scratch_wrapped)) = self.rtas.live.alloc_scratch_slice(&self.d, align, sizes.build_scratch_size, &mut self.setup_temps) else {
            self.rtas.live.used_blas_scratch = used_blas;
            self.pf("rtas:  tlas sizes+record", t_rec);
            return;
        };

        let retire_serial = self.serial + RETIRE_SERIAL_MARGIN;
        let mut retire_old: Option<TlasSlot> = None;
        let mut reused_tlas_slot = false;
        let (tlas_accel, tlas_da) = {
            let ring_full = self.rtas.live.tlas_rings.get(&dst_va).is_some_and(|r| r.slots.len() >= TLAS_RING_SLOTS);
            if ring_full && !self.rtas.live.tlas_rings[&dst_va].slots.iter().any(|s| s.busy_serial <= completed) {
                completed = self.completed_serial();
            }
            let ring = self.rtas.live.tlas_rings.entry(dst_va).or_default();
            let slot_idx = if ring.slots.len() < TLAS_RING_SLOTS {
                let Ok(buf) = self.d.buffer(alloc_bytes, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false) else {
                    self.rtas.live.used_blas_scratch = used_blas;
                    self.pf("rtas:  tlas sizes+record", t_rec);
                    return;
                };
                let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(buf.buf)
                    .size(alloc_bytes)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
                let Ok(accel) = (unsafe { accel_fn.create_acceleration_structure(&as_ci, None) }) else {
                    self.d.free_buf(buf);
                    self.rtas.live.used_blas_scratch = used_blas;
                    self.pf("rtas:  tlas sizes+record", t_rec);
                    return;
                };
                let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(accel);
                let device_address = unsafe { accel_fn.get_acceleration_structure_device_address(&addr_info) };
                ring.slots.push(TlasSlot {
                    buf,
                    accel,
                    device_address,
                    capacity: alloc_bytes,
                    busy_serial: build_serial,
                    used_blas: crate::fx::HashSet::default(),
                });
                ring.slots.len() - 1
            } else {
                // INVARIANT (#131): Never overwrite a TLAS slot still in use by an uncompleted submission.
                let free_idx = (0..ring.slots.len())
                    .map(|k| (ring.cursor + k) % ring.slots.len())
                    .find(|&i| ring.slots[i].busy_serial <= completed);
                let idx = free_idx.unwrap_or_else(|| ring.cursor % ring.slots.len());
                ring.cursor = (idx + 1) % ring.slots.len();
                let need_new = free_idx.is_none() || ring.slots[idx].capacity < sizes.acceleration_structure_size.max(256);
                if need_new {
                    let Ok(buf) = self.d.buffer(alloc_bytes, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false) else {
                        self.rtas.live.used_blas_scratch = used_blas;
                        self.pf("rtas:  tlas sizes+record", t_rec);
                        return;
                    };
                    let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
                        .buffer(buf.buf)
                        .size(alloc_bytes)
                        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
                    let Ok(accel) = (unsafe { accel_fn.create_acceleration_structure(&as_ci, None) }) else {
                        self.d.free_buf(buf);
                        self.rtas.live.used_blas_scratch = used_blas;
                        self.pf("rtas:  tlas sizes+record", t_rec);
                        return;
                    };
                    let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(accel);
                    let device_address = unsafe { accel_fn.get_acceleration_structure_device_address(&addr_info) };
                    retire_old = Some(std::mem::replace(
                        &mut ring.slots[idx],
                        TlasSlot {
                            buf,
                            accel,
                            device_address,
                            capacity: alloc_bytes,
                            busy_serial: build_serial,
                            used_blas: crate::fx::HashSet::default(),
                        },
                    ));
                } else {
                    reused_tlas_slot = true;
                }
                idx
            };
            ring.active_idx = slot_idx;
            ring.slots[slot_idx].busy_serial = build_serial;
            self.rtas.live.used_blas_scratch = std::mem::replace(&mut ring.slots[slot_idx].used_blas, used_blas);
            (ring.slots[slot_idx].accel, ring.slots[slot_idx].device_address)
        };
        let mut extra_slots = Vec::new();
        if let Some(old) = retire_old {
            extra_slots = self.rtas.replace_tlas_address(old.device_address, tlas_da);
            self.rtas.queue_retire(retire_serial, old.accel, old.buf.buf, old.buf.mem);
        }

        build_info = build_info
            .dst_acceleration_structure(tlas_accel)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });

        // INVARIANT (#196): Multiple distinct TLAS builds in the same `setup` CB write disjoint
        // `TlasSlot` buffers and disjoint scratch slices, and `take_setup()` closes `self.setup`
        // with `barrier_all(cb)` ahead of `ExecuteCommandLists`. Emit pre-build barriers only for
        // pending BLAS builds, scratch wraparound, or `TlasSlot` ring reuse so all 5 per-frame TLAS
        // builds run concurrently on the GPU rather than draining sequentially behind per-TLAS barriers,
        // and reset `blas_update_war_guarded` so any subsequent BLAS `UPDATE` in the same `setup` CB
        // orders after this TLAS build's `ACCELERATION_STRUCTURE_READ_KHR`.
        self.flush_blas_prop_writes();
        let blas_or_scratch_barrier = self.rtas.live.blas_builds_pending_barrier || scratch_wrapped;
        let need_pre_barrier = blas_or_scratch_barrier || reused_tlas_slot;
        if self.record_setup(|d, cb| unsafe {
            if need_pre_barrier {
                let mut barriers = Vec::with_capacity(2);
                if blas_or_scratch_barrier {
                    barriers.push(crate::rtas::scratch_uav_barrier());
                }
                if reused_tlas_slot {
                    barriers.push(
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ)
                            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR),
                    );
                }
                d.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&barriers));
            }
            accel_fn.cmd_build_acceleration_structures(cb, std::slice::from_ref(&build_info), &[&ranges]);
        }).is_err() {
            self.pf("rtas:  tlas sizes+record", t_rec);
            return;
        }
        self.rtas.live.blas_builds_pending_barrier = false;
        self.rtas.live.blas_update_war_guarded = false;
        self.pf("rtas:  tlas sizes+record", t_rec);

        let t_slots = crate::tick::Tick::now();
        self.rtas.live.stats.host_tlas_built += 1;
        if self.rtas.live.stats.host_tlas_built % 10 == 0 && self.rtas.live.slabs.len() >= MAX_SLABS.saturating_sub(2) {
            let mut accels = Vec::new();
            let evict_retire = self.serial + 2;
            self.rtas.live.evict_stale_blas(frame_no, 60, evict_retire, &mut accels);
            for a in accels {
                self.rtas.queue_retire(evict_retire, a, vk::Buffer::null(), vk::DeviceMemory::null());
            }
        }
        let mut slots = self.rtas.register_guest_tlas(dst_va, tlas_da);
        for s in extra_slots {
            if !slots.contains(&s) {
                slots.push(s);
            }
        }
        self.write_as_slots(&slots, tlas_da);
        self.rtas.live.stats.tlas_slots_updated += slots.len() as u64;
        self.pf("rtas:  tlas write_slots", t_slots);
    }

    /// Proactive per-present RTAS BLAS slab maintenance: drains completed compactions, coalesces
    /// completed free ranges, and evicts cold unpinned static BLAS entries before `MAX_SLABS` is
    /// reached so freed slab intervals retire across `completed_serial()` prior to BLAS OOM (#208).
    /// INVARIANT (#208, #131): Evicted ranges are retired at `self.serial + 2` only ahead of saturation;
    /// `alloc_slab_range` must still gate reuse on `ready <= completed_serial`.
    pub(crate) fn rtas_maintain_at_present(&mut self) {
        if self.rtas.live.slabs.is_empty() {
            return;
        }
        let completed = self.completed_serial();
        self.drain_blas_compactions_with(completed);
        self.rtas.live.release_completed_tlas_pins(completed);
        for buf in self.rtas.live.reclaim_empty_slabs(completed) {
            self.d.free_buf(buf);
        }
        let pressure = self.device_local_pressure();
        let soft = if pressure { 8 } else { SOFT_SLABS };
        if self.rtas.live.slabs.len() > soft
            || (self.rtas.live.slabs.len() == soft && self.rtas.live.ready_free_bytes(completed) < SLAB_BYTES)
        {
            let retire = self.serial + 2;
            let mut accels = Vec::new();
            let mut evicted = self.rtas.live.evict_stale_blas(self.present_no, if pressure { 45 } else { 90 }, retire, &mut accels);
            if evicted == 0 && self.rtas.live.slabs.len() >= (soft + 2) {
                evicted = self.rtas.live.evict_stale_blas(self.present_no, if pressure { 15 } else { 45 }, retire, &mut accels);
            }
            let _ = evicted;
            for a in accels {
                self.rtas.queue_retire(retire, a, vk::Buffer::null(), vk::DeviceMemory::null());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_dxgi_vertex_and_index_formats() {
        assert_eq!(dxgi_vertex_format(6), Some((vk::Format::R32G32B32_SFLOAT, 12)));
        assert_eq!(dxgi_vertex_format(16), Some((vk::Format::R32G32_SFLOAT, 8)));
        assert_eq!(dxgi_vertex_format(2), Some((vk::Format::R32G32B32A32_SFLOAT, 16)));
        assert_eq!(dxgi_vertex_format(10), Some((vk::Format::R16G16B16A16_SFLOAT, 8)));
        assert_eq!(dxgi_vertex_format(999), None);

        assert_eq!(dxgi_index_type(0), Some((vk::IndexType::NONE_KHR, 0)));
        assert_eq!(dxgi_index_type(53), Some((vk::IndexType::UINT16, 2)));
        assert_eq!(dxgi_index_type(57), Some((vk::IndexType::UINT16, 2)));
        assert_eq!(dxgi_index_type(42), Some((vk::IndexType::UINT32, 4)));
        assert_eq!(dxgi_index_type(99), None);
    }

    #[test]
    fn live_state_resolves_blas_alias() {
        let mut st = LiveRtasState::default();
        st.guest_blas.insert(0x8000_1000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xDEAD_BEEF_0000,
            slab_buf: vk::Buffer::null(),
            offset: 0,
            capacity: 256,
            last_used_frame: 10,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        assert_eq!(st.blas_address_for(0x8000_1000), Some(0xDEAD_BEEF_0000));
        st.record_alias(0x9000_2000, 0x8000_1000);
        assert_eq!(st.blas_address_for(0x9000_2000), Some(0xDEAD_BEEF_0000));
        assert_eq!(st.blas_address_for(0), None);
    }

    #[test]
    fn free_range_splits_remainder_when_oversized() {
        let mut st = LiveRtasState::default();
        st.free_ranges.push((10, vk::Buffer::null(), 1024, 1024));
        assert_eq!(st.take_free_range(512, 5), None);
        assert_eq!(st.take_free_range(512, 10), Some((vk::Buffer::null(), 1024, 512)));
        assert_eq!(st.free_ranges, vec![(10, vk::Buffer::null(), 1536, 512)]);
        assert_eq!(st.take_free_range(512, 10), Some((vk::Buffer::null(), 1536, 512)));
        assert!(st.free_ranges.is_empty());
    }

    #[test]
    fn evict_stale_blas_reclaims_ranges_and_drops_aliases() {
        let mut st = LiveRtasState::default();
        st.guest_blas.insert(0x1000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xA000,
            slab_buf: vk::Buffer::null(),
            offset: 0,
            capacity: 512,
            last_used_frame: 10,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        st.guest_blas.insert(0x2000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xB000,
            slab_buf: vk::Buffer::null(),
            offset: 512,
            capacity: 512,
            last_used_frame: 80,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        st.record_alias(0x1001, 0x1000);
        st.record_alias(0x2001, 0x2000);
        assert_eq!(st.blas_address_for_mut(0x2000, 95), Some(0xB000));

        let mut accels = Vec::new();
        let n = st.evict_stale_blas(100, 60, 42, &mut accels);
        assert_eq!(n, 1);
        assert_eq!(accels.len(), 1);
        assert_eq!(st.blas_address_for(0x1000), None);
        assert_eq!(st.blas_address_for(0x1001), None);
        assert_eq!(st.blas_address_for(0x2000), Some(0xB000));
        assert_eq!(st.blas_address_for(0x2001), Some(0xB000));
        assert_eq!(st.free_ranges, vec![(42, vk::Buffer::null(), 0, 512)]);
    }

    #[test]
    fn coalesce_merges_contiguous_ready_ranges_same_buffer_only() {
        use vk::Handle;
        let mut st = LiveRtasState::default();
        let b1 = vk::Buffer::from_raw(1);
        let b2 = vk::Buffer::from_raw(2);
        st.free_ranges = vec![
            (5, b1, 512, 256),
            (3, b1, 256, 256),
            (20, b1, 768, 256), // not ready at serial 10
            (4, b2, 256, 256),  // different buffer
        ];
        // Requesting 512 triggers coalescing of ready (256, 256) + (512, 256) on b1.
        assert_eq!(st.take_free_range(512, 10), Some((b1, 256, 512)));
        assert_eq!(st.free_ranges.len(), 2);
        assert!(st.free_ranges.contains(&(20, b1, 768, 256)));
        assert!(st.free_ranges.contains(&(4, b2, 256, 256)));
    }

    #[test]
    fn alias_hit_updates_primary_last_used_and_tiered_eviction_falls_through() {
        let mut st = LiveRtasState::default();
        st.guest_blas.insert(0x1000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xA000,
            slab_buf: vk::Buffer::null(),
            offset: 0,
            capacity: 256,
            last_used_frame: 10,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        st.guest_blas.insert(0x2000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xB000,
            slab_buf: vk::Buffer::null(),
            offset: 256,
            capacity: 256,
            last_used_frame: 85,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        st.record_alias(0x3000, 0x1000);
        // Chained alias hit bumps primary 0x1000 to frame 98 so age-60 and age-15 skip both? Wait: 0x2000 is age 15 at frame 100!
        assert_eq!(st.blas_address_for_mut(0x3000, 98), Some(0xA000));
        assert_eq!(st.guest_blas[&0x1000].last_used_frame, 98);

        let mut accels = Vec::new();
        assert_eq!(st.evict_tiered_blas(100, 50, &mut accels), 1);
        assert_eq!(st.blas_address_for(0x2000), None);
        assert_eq!(st.blas_address_for(0x1000), Some(0xA000));
        assert_eq!(st.blas_address_for(0x3000), Some(0xA000));
    }

    fn dummy_tlas_slot(used_blas: crate::fx::HashSet<u64>) -> TlasSlot {
        TlasSlot {
            buf: Buf {
                buf: vk::Buffer::null(),
                mem: vk::DeviceMemory::null(),
                ptr: std::ptr::null_mut(),
                size: 0,
                addr: 0,
            },
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0,
            capacity: 0,
            busy_serial: 0,
            used_blas,
        }
    }

    #[test]
    fn evict_stale_blas_skips_entries_pinned_by_active_tlas_ring() {
        let mut st = LiveRtasState::default();
        st.guest_blas.insert(0x1000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xA000,
            slab_buf: vk::Buffer::null(),
            offset: 0,
            capacity: 256,
            last_used_frame: 1,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        st.guest_blas.insert(0x2000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xB000,
            slab_buf: vk::Buffer::null(),
            offset: 256,
            capacity: 256,
            last_used_frame: 1,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        let mut pinned = crate::fx::HashSet::default();
        pinned.insert(0xA000);
        let mut ring = TlasRing::default();
        ring.slots.push(dummy_tlas_slot(pinned));
        ring.slots.push(dummy_tlas_slot(crate::fx::HashSet::default()));
        st.tlas_rings.insert(0xda10_0000, ring);

        let mut accels = Vec::new();
        assert_eq!(st.evict_tiered_blas(100, 50, &mut accels), 1);
        assert_eq!(st.blas_address_for(0x1000), Some(0xA000));
        assert_eq!(st.blas_address_for(0x2000), None);
    }

    #[test]
    fn reclaim_empty_slabs_frees_ready_non_tail_full_slab_only() {
        use vk::Handle;
        let mut st = LiveRtasState::default();
        let mk_slab = |raw: u64| Buf {
            buf: vk::Buffer::from_raw(raw),
            mem: vk::DeviceMemory::null(),
            ptr: std::ptr::null_mut(),
            size: SLAB_BYTES,
            addr: raw * 0x1000_0000,
        };
        let b1 = vk::Buffer::from_raw(10);
        let b2 = vk::Buffer::from_raw(20);
        let b3 = vk::Buffer::from_raw(30);
        st.slabs.push(mk_slab(10));
        st.slabs.push(mk_slab(20));
        st.slabs.push(mk_slab(30)); // tail slab: never freed while active
        st.free_ranges = vec![
            (5, b1, 0, SLAB_BYTES),  // ready & completely empty
            (50, b2, 0, SLAB_BYTES), // not ready at completed == 10
            (5, b3, 0, SLAB_BYTES),  // tail slab
        ];
        let reclaimed = st.reclaim_empty_slabs(10);
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].buf, b1);
        assert_eq!(st.slabs.len(), 2);
        assert_eq!(st.free_ranges.len(), 2);
    }

    #[test]
    fn removing_primary_blas_prunes_stale_aliases_by_device_address() {
        let mut st = LiveRtasState::default();
        st.guest_blas.insert(0x1000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xA000,
            slab_buf: vk::Buffer::null(),
            offset: 0,
            capacity: 256,
            last_used_frame: 10,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: false,
            allow_update: false,
        });
        st.record_alias(0x3000, 0x1000);
        assert_eq!(st.blas_address_for(0x3000), Some(0xA000));

        let old = st.guest_blas.remove(&0x1000).unwrap();
        st.guest_blas_alias.retain(|_, &mut (_, da)| da != old.device_address);
        assert_eq!(st.blas_address_for(0x3000), None);
    }

    #[test]
    fn blas_geom_sig_tracks_flags_bytes_and_resolved_addrs() {
        let g0 = [1u8; 56];
        let mut g1 = [1u8; 56];
        g1[4] = 2;
        let a0 = [[0x1000_0000u64, 1, 0, 0x2000_0000u64, 2, 0, 0, 0, 0]];
        let a1 = [[0x1000_0100u64, 1, 0, 0x2000_0000u64, 2, 0, 0, 0, 0]];
        let a2 = [[0x1000_0000u64, 1, 0x100, 0x2000_0000u64, 2, 0, 0, 0, 0]];
        let a3 = [[0x1000_0000u64, 99, 0, 0x2000_0000u64, 2, 0, 0, 0, 0]];
        let base = compute_blas_geom_sig(4, &g0, &a0);
        assert_eq!(base, compute_blas_geom_sig(4, &g0, &a0));
        assert_ne!(base, compute_blas_geom_sig(8, &g0, &a0));
        assert_ne!(base, compute_blas_geom_sig(4, &g1, &a0));
        assert_ne!(base, compute_blas_geom_sig(4, &g0, &a1));
        assert_ne!(base, compute_blas_geom_sig(4, &g0, &a2));
        assert_ne!(base, compute_blas_geom_sig(4, &g0, &a3));
    }

    #[test]
    fn dynamic_as_flags_cover_allow_update_fast_build_and_perform_update() {
        assert!(!is_dynamic_as_flags(0));
        assert!(!is_dynamic_as_flags(0x4));
        assert!(is_dynamic_as_flags(0x1));
        assert!(is_dynamic_as_flags(0x8));
        assert!(is_dynamic_as_flags(0x20));
        assert!(is_dynamic_as_flags(0x29));
    }

    #[test]
    fn ring_offset_bumps_aligns_and_wraps_without_overflow() {
        let mut cursor = 0u64;
        assert_eq!(bump_ring_offset(&mut cursor, 0x1000, 1024, 256, 300), Some((0x1000, 0, false)));
        assert_eq!(bump_ring_offset(&mut cursor, 0x1000, 1024, 256, 300), Some((0x1200, 512, false)));
        // Next 300 bytes starts at 0x1200 + 512 = 0x1400? cursor = 812 -> aligned 1024 + 300 > 1024 -> wraps cleanly!
        assert_eq!(bump_ring_offset(&mut cursor, 0x1000, 1024, 256, 300), Some((0x1000, 0, true)));
        assert_eq!(bump_ring_offset(&mut cursor, 0x1000, 1024, 256, 2048), None);
    }

    #[test]
    fn proactive_blas_eviction_and_coalesce_become_reusable_after_retire() {
        use vk::Handle;
        let mut st = LiveRtasState::default();
        let slab = vk::Buffer::from_raw(77);
        st.guest_blas.insert(0x1000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xA000,
            slab_buf: slab,
            offset: 0,
            capacity: 512,
            last_used_frame: 10,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: true,
            allow_update: false,
        });
        st.guest_blas.insert(0x2000, LiveAsHandle {
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0xB000,
            slab_buf: slab,
            offset: 512,
            capacity: 512,
            last_used_frame: 10,
            geom_sig: (0, 0),
            topo_sig: (0, 0),
            last_setup_epoch: 0,
            is_static: true,
            allow_update: false,
        });

        let retire = 50;
        let mut accels = Vec::new();
        assert_eq!(st.evict_stale_blas(200, 120, retire, &mut accels), 2);
        // Before retire passes, neither ready_free_bytes nor take_free_range can consume the pending range.
        assert_eq!(st.ready_free_bytes(retire - 1), 0);
        assert_eq!(st.take_free_range(1024, retire - 1), None);

        // Once completed >= retire, coalescing merges both 512B chunks into one 1024B reusable range.
        st.coalesce_free_ranges(retire);
        assert_eq!(st.ready_free_bytes(retire), 1024);
        assert_eq!(st.take_free_range(1024, retire), Some((slab, 0, 1024)));
    }

    #[test]
    fn inst_ring_pool_recycles_only_completed_and_sized_buffers() {
        let mut pool: VecDeque<(u64, (u32, u64))> = VecDeque::from([
            (10, (1, 16)), // completed at serial 12, but undersized -> retired
            (15, (2, 64)), // busy at serial 12 -> must stay untouched
            (11, (3, 64)), // completed at serial 12 and >= min_size -> recycled!
        ]);
        let mut retired = Vec::new();
        assert_eq!(
            take_ready_ring_buf(&mut pool, 12, 32, &mut retired, |x| x.1),
            Some((3, 64))
        );
        assert_eq!(retired, vec![(1, 16)]);
        assert_eq!(pool, VecDeque::from([(15, (2, 64))]));
        assert_eq!(take_ready_ring_buf(&mut pool, 12, 32, &mut retired, |x| x.1), None);
        assert_eq!(
            take_ready_ring_buf(&mut pool, 15, 32, &mut retired, |x| x.1),
            Some((2, 64))
        );
    }

    #[test]
    fn coalesce_prop_write_runs_groups_contiguous_and_splits_gaps() {
        use ash::vk::Handle;
        let a1 = vk::AccelerationStructureKHR::from_raw(1);
        let a2 = vk::AccelerationStructureKHR::from_raw(2);
        let a3 = vk::AccelerationStructureKHR::from_raw(3);
        let a4 = vk::AccelerationStructureKHR::from_raw(4);
        assert!(coalesce_prop_write_runs(&[]).is_empty());
        let runs = coalesce_prop_write_runs(&[(a3, 5), (a1, 1), (a2, 2), (a4, 6)]);
        assert_eq!(runs, vec![(1, vec![a1, a2]), (5, vec![a3, a4])]);
    }

    #[test]
    fn inst_ring_alloc_cap_bounds_default_and_grows_dynamically() {
        assert_eq!(inst_ring_alloc_cap(71 * 1024 + 16), 32 << 20);
        assert_eq!(inst_ring_alloc_cap(32 << 20), 32 << 20);
        assert_eq!(inst_ring_alloc_cap((32 << 20) + 16), 64 << 20);
    }

    #[test]
    fn reclaim_empty_slabs_coalesces_tail_and_releases_retired_tlas_pins() {
        use ash::vk::Handle;
        let mut st = LiveRtasState::default();
        let b1 = vk::Buffer::from_raw(10);
        let b2 = vk::Buffer::from_raw(11);
        st.slabs.push(Buf {
            buf: b1,
            mem: vk::DeviceMemory::null(),
            ptr: std::ptr::null_mut(),
            addr: 0,
            size: SLAB_BYTES,
        });
        st.slabs.push(Buf {
            buf: b2,
            mem: vk::DeviceMemory::null(),
            ptr: std::ptr::null_mut(),
            addr: 0,
            size: SLAB_BYTES,
        });
        // Simulate BLAS range [0, 60 MiB) retired at serial 5 + rotated slab tail [60 MiB, 64 MiB) at serial 0,
        // even while an unrelated compaction is pending on `b2`!
        st.free_ranges.push((5, b1, 0, 60 << 20));
        st.free_ranges.push((0, b1, 60 << 20, 4 << 20));
        st.pending_compacts.push(PendingCompact {
            dst_va: 0x2000,
            orig_accel: vk::AccelerationStructureKHR::null(),
            orig_da: 0xBEEF,
            query_idx: 0,
            ready_serial: 99,
        });
        st.guest_blas.insert(
            0x2000,
            LiveAsHandle {
                accel: vk::AccelerationStructureKHR::null(),
                device_address: 0xBEEF,
                slab_buf: b2,
                offset: 0,
                capacity: 1024,
                last_used_frame: 1,
                geom_sig: (0, 0),
                topo_sig: (0, 0),
                last_setup_epoch: 0,
                is_static: true,
                allow_update: false,
            },
        );
        let reclaimed = st.reclaim_empty_slabs(10);
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].buf, b1);
        assert_eq!(st.slabs.len(), 1);

        // Retired non-active TLAS ring slots drop their BLAS pins while active_idx keeps its pin.
        let mut ring = TlasRing { slots: Vec::new(), cursor: 0, active_idx: 1 };
        let mut s0_blas = crate::fx::HashSet::default();
        s0_blas.insert(0xAAAA);
        let mut s1_blas = crate::fx::HashSet::default();
        s1_blas.insert(0xBBBB);
        ring.slots.push(TlasSlot {
            buf: Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), addr: 0, size: 0 },
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0x1,
            capacity: 256,
            busy_serial: 8,
            used_blas: s0_blas,
        });
        ring.slots.push(TlasSlot {
            buf: Buf { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), addr: 0, size: 0 },
            accel: vk::AccelerationStructureKHR::null(),
            device_address: 0x2,
            capacity: 256,
            busy_serial: 8,
            used_blas: s1_blas,
        });
        st.tlas_rings.insert(0x5000, ring);
        assert!(st.is_blas_pinned(0xAAAA));
        st.release_completed_tlas_pins(10);
        assert!(!st.is_blas_pinned(0xAAAA));
        assert!(st.is_blas_pinned(0xBBBB));
    }

    #[test]
    fn blas_topo_sig_allows_buffer_address_changes_and_rejects_topology_drift() {
        let flags_upd = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
        let flags_fast = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
        let t0 = [[1u64, vk::Format::R32G32B32_SFLOAT.as_raw() as u64, 1024, vk::IndexType::UINT16.as_raw() as u64, 0, 512]];
        let sig0 = compute_blas_topo_sig(flags_upd, &t0);
        assert_eq!(sig0, compute_blas_topo_sig(flags_upd, &t0));
        // Different build flags, geom flags, format, vertex count, index type, transform presence, or prim count must all diverge.
        assert_ne!(sig0, compute_blas_topo_sig(flags_fast, &t0));
        for field in 0..6 {
            let mut mutated = t0;
            mutated[0][field] ^= 1;
            assert_ne!(sig0, compute_blas_topo_sig(flags_upd, &mutated));
        }
        assert!(wants_allow_update(0x1));
        assert!(wants_allow_update(0x20));
        assert!(wants_allow_update(0x29));
        assert!(!wants_allow_update(0x8));
    }

    #[test]
    fn setup_flush_advances_epoch_and_clears_war_guard() {
        let mut st = LiveRtasState::default();
        assert_eq!(st.setup_epoch, 1);
        st.blas_builds_pending_barrier = true;
        st.blas_update_war_guarded = true;
        st.on_setup_flushed();
        assert_eq!(st.setup_epoch, 2);
        assert!(!st.blas_builds_pending_barrier);
        assert!(!st.blas_update_war_guarded);
    }
}

//! BLAS/TLAS slab sub-allocation, free-range coalescing, empty-slab reclamation, scratch/instance
//! ring slicing, LRU eviction, and teardown methods for [`super::LiveRtasState`].
//!
//! Ownership & Threading: Owned inside `VulkanBackend::rtas.live` and mutated exclusively on the
//! single-threaded `vkback-live` renderer thread; timeline reuse is gated on `completed_serial`.

use super::*;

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
    pub(super) fn coalesce_free_ranges(&mut self, completed_serial: u64) {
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

    pub(super) fn ready_free_bytes(&self, completed_serial: u64) -> u64 {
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

    pub(super) fn take_free_range(&mut self, size: u64, completed_serial: u64) -> Option<(vk::Buffer, u64, u64)> {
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

    pub(super) fn alloc_slab_range(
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

    pub(super) fn alloc_scratch_slice(&mut self, d: &crate::dev::Dev, align: u64, need: u64, retired_temps: &mut Vec<Buf>) -> Result<(u64, bool), String> {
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

    /// Makes the first TLAS instance ring and one ready spare when live mode starts, with every page
    /// already written, so the first `live_build_tlas` calls never allocate (`vkAllocateMemory` +
    /// map) or first-touch a fresh mapping on the renderer.
    ///
    /// INVARIANT (#234): the ring the first TLAS build would make lazily (`inst_ring_alloc_cap`'s
    /// default, 32 MiB) and the one its first busy wrap would make (`alloc_inst_slice`) exist, CPU
    /// pages faulted in, before the title's first `RtasBuild`. Measured: those lazy steps landed in
    /// the opening cutscene's streaming burst and took 23-577 ms in `rtas:  tlas map+copy_insts`
    /// (the allocation ioctl and the first-touch faults wait behind amdgpu buffer reservations during
    /// the burst, #231). A failure here only leaves the lazy path as before.
    pub(crate) fn prewarm_inst_ring(&mut self, d: &crate::dev::Dev) -> Result<(), String> {
        let make = || -> Result<Buf, String> {
            let buf = d.buffer(inst_ring_alloc_cap(0), vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR, true)?;
            if !buf.ptr.is_null() {
                // SAFETY: `buf.ptr` maps all `buf.size` bytes of a buffer no GPU work uses yet.
                unsafe { std::ptr::write_bytes(buf.ptr, 0, buf.size as usize) };
            }
            Ok(buf)
        };
        if self.inst_ring.is_none() {
            self.inst_ring = Some(make()?);
            self.inst_ring_cursor = 0;
            self.inst_ring_busy_serial = 0;
        }
        if self.inst_ring_pool.is_empty() {
            self.inst_ring_pool.push_back((0, make()?));
        }
        Ok(())
    }

    // INVARIANT (#131): Never wrap `inst_ring` over uncompleted GPU reads; rotate to a pooled
    // completed buffer (`busy_serial <= completed_serial`) or allocate a fresh buffer instead.
    pub(super) fn alloc_inst_slice(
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

    pub(super) fn ensure_compact_query_pool(&mut self, d: &crate::dev::Dev) -> Option<(vk::QueryPool, u32)> {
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

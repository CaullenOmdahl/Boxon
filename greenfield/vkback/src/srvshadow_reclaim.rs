//! Budget-relative headroom, 2-hit low-VRAM admission filter, and pressure-triggered cold-slab
//! eviction for [`SrvShadowCache`] (`#503` Phase 3).
//!
//! # Ownership & threading
//! Child module of `crate::srvshadow`; shares `SrvShadowCache`'s `RwLock<Inner>`, lockless
//! `slab_last_serial` table, and `SlabAllocator`.
//! * `reclaim_under_pressure` and `reap_retired_slabs` are called from `vkback-live` (`Live::present`)
//!   and release `Inner`'s write lock before calling `SlabAllocator::free` (`vkFreeMemory`).
//! * `admit_check` is called from `mirror_slow` on descriptor helper threads; on `> 8 GiB` usable
//!   budgets `admit_two_hit` is `false` and the check is a single relaxed atomic load.
//!
//! # Invariants
//! * `// INVARIANT (#503)`: `SrvShadowCache` never grows past `min(78% cap, cap - scaled_headroom)`
//!   where `scaled_headroom = clamp(cap / 4, 1 GiB, 3 GiB)`.
//! * `// INVARIANT (#503)`: a cold-evicted slab's Vulkan memory is freed only after all its entries
//!   are marked `!alive`, their bound slots are queued in `pending_retry`, and both the graphics
//!   (`done_serial >= retire_at`) and async-compute (`comp_done >= retire_comp`) fences have passed.

use super::*;

/// The Vulkan implementation of [`SlabAllocator`].
pub(crate) struct VkAllocator {
    dev: ash::Device,
    mem: vk::PhysicalDeviceMemoryProperties,
    /// Distinct queue families for `VK_SHARING_MODE_CONCURRENT` slab buffers (`#264`).
    sharing_families: ([u32; 2], usize),
    /// `VK_EXT_memory_priority` enabled on the device (#453).
    memory_priority: bool,
}

impl VkAllocator {
    /// `None` when the physical device has no `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory
    /// type (no ReBAR): mirroring is then cleanly disabled.
    pub(crate) fn new(dev: &crate::Dev) -> Option<Self> {
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let any = (0..dev.mem.memory_type_count).any(|i| dev.mem.memory_types[i as usize].property_flags.contains(want));
        any.then(|| Self { dev: dev.dev.clone(), mem: dev.mem, sharing_families: dev.async_families_buf(), memory_priority: dev.memory_priority })
    }
}

impl SlabAllocator for VkAllocator {
    fn alloc(&self, size: u64) -> Option<Slab> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        unsafe {
            let (fams, fam_len) = self.sharing_families;
            let mut bci = vk::BufferCreateInfo::default().size(size).usage(usage);
            if fam_len > 1 {
                bci = bci
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&fams[..fam_len]);
            }
            let buf = self.dev.create_buffer(&bci, None).ok()?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let ty = (0..self.mem.memory_type_count).find(|&i| {
                req.memory_type_bits & (1 << i) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want)
            });
            let Some(ty) = ty else {
                self.dev.destroy_buffer(buf, None);
                return None;
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(0.4);
            let mut ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
            if self.memory_priority { ai = ai.push_next(&mut prio); }
            let mem = match self.dev.allocate_memory(&ai, None) {
                Ok(m) => m,
                Err(_) => {
                    self.dev.destroy_buffer(buf, None);
                    return None;
                }
            };
            if self.dev.bind_buffer_memory(buf, mem, 0).is_err() {
                self.dev.destroy_buffer(buf, None);
                self.dev.free_memory(mem, None);
                return None;
            }
            let ptr = match self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) {
                Ok(p) => p as *mut u8,
                Err(_) => {
                    self.dev.destroy_buffer(buf, None);
                    self.dev.free_memory(mem, None);
                    return None;
                }
            };
            let da = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Some(Slab { buf, mem, ptr: ptr as usize, da })
        }
    }

    fn free(&self, slab: Slab) {
        unsafe {
            if slab.ptr != 0 {
                self.dev.unmap_memory(slab.mem);
            }
            self.dev.destroy_buffer(slab.buf, None);
            self.dev.free_memory(slab.mem, None);
        }
    }
}

/// Minimum VRAM headroom floor kept free before taking a new slab (`1 GiB`, `#503`).
pub(crate) const MIN_HEADROOM: u64 = 1 << 30;
/// Physical VRAM usage percentage at or above which cold shadow slabs are evicted on `<= 8 GiB`
/// usable budgets (`82%`, `#503`).
pub(crate) const EVICT_VRAM_PCT: u64 = 82;
/// Emergency physical VRAM usage percentage at or above which cold shadow slabs are evicted even
/// on `> 8 GiB` GPUs (`90%`, `#503`), preventing false evictions during normal `16 GiB` `series-x`
/// peaks (`~83–85%`, `> 2 GiB` free) while still guarding against true exhaustion.
pub(crate) const EMERGENCY_EVICT_VRAM_PCT: u64 = 90;
/// Usable VRAM cap threshold at or below which 2-hit admission filtering activates (`8 GiB`, `#503`).
pub(crate) const TWO_HIT_CAP_BYTES: u64 = 8 << 30;
/// Maximum keys retained in the 2-hit admission filter before clearing to bound host RAM (`#503`).
pub(crate) const ADMIT_SEEN_CAP: usize = 8192;

/// Snapshot of device VRAM headroom and usage percentage used by [`SrvShadowCache`] (`#503`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VramState {
    pub(crate) room: u64,
    pub(crate) cap: u64,
    pub(crate) used_pct: u64,
}

impl SrvShadowCache {
    /// Budget-relative VRAM headroom floor (`clamp(cap / 4, 1 GiB, 3 GiB)`, `#503`).
    /// Keeps `3 GiB` on `>= 12 GiB` GPUs while unlocking ReBAR shadow slabs on `6–8 GiB` budgets.
    #[inline]
    pub(crate) fn scaled_headroom(cap: u64) -> u64 {
        (cap / 4).clamp(MIN_HEADROOM, HEADROOM)
    }

    /// Remaining VRAM bytes available for shadow slabs after enforcing both `scaled_headroom(cap)`
    /// and the `78%` VRAM cap (staying safely below `residency::vram_high_pressure`'s 85% cliff).
    // INVARIANT (#312, #503): never grow shadow slabs past `min(78% cap, cap - scaled_headroom)`
    // so streamed texture arena blocks do not spill into GTT while low-VRAM (<= 6 GiB) GPUs
    // still unlock ReBAR shadow slabs.
    pub(crate) fn room_in_budget(used: u64, cap: u64) -> u64 {
        let by_headroom = cap.saturating_sub(Self::scaled_headroom(cap)).saturating_sub(used);
        let pct_cap = cap.saturating_mul(MAX_VRAM_PCT) / 100;
        let by_pct = pct_cap.saturating_sub(used);
        by_headroom.min(by_pct)
    }

    /// Computes a [`VramState`] from a single `(used, cap)` pair.
    pub(crate) fn vram_state_from_pair(used: u64, cap: u64) -> VramState {
        let used_pct = used.saturating_mul(100).checked_div(cap).unwrap_or(100);
        VramState { room: Self::room_in_budget(used, cap), cap, used_pct }
    }

    /// Queries the live VRAM state and updates `admit_two_hit` (`cap <= 8 GiB`, `#503`).
    pub(super) fn query_vram_state(&self) -> Option<VramState> {
        let st = (self.vram_state)()?;
        self.admit_two_hit.store(st.cap <= TWO_HIT_CAP_BYTES, Relaxed);
        Some(st)
    }

    /// 2-hit admission filter active on `<= 8 GiB` usable VRAM budgets (`#503`).
    /// Returns `true` when `key` is eligible to mirror now, or `false` on its first cold touch
    /// (recording `key` in `admit_seen` so a second touch admits it into a ReBAR slab).
    pub(super) fn admit_check(&self, key: Key) -> bool {
        if !self.admit_two_hit.load(Relaxed) {
            return true;
        }
        if self.read().admit_seen.contains(&key) {
            return true;
        }
        let mut s = self.lock();
        if s.entries.contains_key(&key) || s.admit_seen.contains(&key) {
            return true;
        }
        if s.admit_seen.len() >= ADMIT_SEEN_CAP {
            s.admit_seen.clear();
        }
        s.admit_seen.insert(key);
        s.counters.cold_filtered += 1;
        false
    }

    /// Frees any retired slabs whose graphics (`done_serial`) and compute (`compute_done`) fences
    /// have completed, releasing `Inner`'s lock before invoking `SlabAllocator::free` (`#503`).
    pub(crate) fn reap_retired_slabs(&self, done_serial: u64) -> usize {
        if !self.has_retiring.load(Acquire) {
            return 0;
        }
        let comp_done = self.compute_done.load(Acquire);
        let ready = {
            let mut s = self.lock();
            let mut freed = Vec::new();
            let mut i = 0;
            while i < s.retiring_slabs.len() {
                if s.retiring_slabs[i].0 <= done_serial && s.retiring_slabs[i].1 <= comp_done {
                    freed.push(s.retiring_slabs.swap_remove(i).2);
                } else {
                    i += 1;
                }
            }
            s.has_retiring.store(!s.retiring_slabs.is_empty(), Release);
            s.counters.slabs_freed += freed.len() as u64;
            freed
        };
        let n = ready.len();
        for slab in ready {
            self.alloc.free(slab);
        }
        n
    }

    /// Returns whether physical VRAM pressure warrants evicting a cold shadow slab (`#503`).
    #[inline]
    pub(crate) fn evict_pressure_due(st: VramState) -> bool {
        (st.cap <= TWO_HIT_CAP_BYTES && st.used_pct >= EVICT_VRAM_PCT) || st.used_pct >= EMERGENCY_EVICT_VRAM_PCT
    }

    /// Under physical VRAM pressure (`>= 82%` on `<= 8 GiB` usable budgets, or `>= 90%` emergency
    /// on larger GPUs), evicts at most one coldest live slab per call, marks its entries `!alive`,
    /// queues bound slots for guest-VA restoration, and retires the slab for fence-gated
    /// `vkFreeMemory` (`#503`). Also reaps already-completed slabs.
    // INVARIANT (#503): a cold-evicted slab is never freed until `done_serial >= retire_at` and
    // `comp_done >= retire_comp`, and every descriptor bound to it is queued in `pending_retry`.
    pub(crate) fn reclaim_under_pressure(&self, done_serial: u64) -> usize {
        self.reap_retired_slabs(done_serial);
        let Some(st) = self.query_vram_state() else {
            return 0;
        };
        if !Self::evict_pressure_due(st) {
            return 0;
        }
        let mut s = self.lock();
        // Pick the live slab with the oldest last-hit serial (ties broken by lowest live bytes).
        let mut slab_bytes: Vec<u64> = vec![0; s.slabs.len()];
        for e in s.entries.values() {
            if let Some(b) = slab_bytes.get_mut(e.slab) {
                *b = b.saturating_add(e.len);
            }
        }
        let victim = s
            .slabs
            .iter()
            .enumerate()
            .filter_map(|(idx, sl)| {
                sl.as_ref()?;
                let last = self.slab_last_serial[idx.min(MAX_TRACKED_SLABS - 1)].load(Relaxed);
                Some((last, slab_bytes[idx], idx))
            })
            .min()
            .map(|(_, _, idx)| idx);
        let Some(victim) = victim else {
            return 0;
        };
        s.inv_gen = s.inv_gen.wrapping_add(1);
        let keys: Vec<Key> = s.entries.iter().filter(|(_, e)| e.slab == victim).map(|(&k, _)| k).collect();
        for key in keys {
            Self::evict_locked(&mut s, key, false);
        }
        s.free.retain(|f| f.slab != victim);
        let Some(slab) = s.slabs[victim].take() else {
            return 0;
        };
        s.slab_bytes = s.slab_bytes.saturating_sub(SLAB_BYTES);
        s.room_probe.store(0, Relaxed);
        let retire_at = s.serial.load(Relaxed).saturating_add(RETIRE_SERIALS);
        let retire_comp = s.compute_serial.load(Acquire);
        s.retiring_slabs.push((retire_at, retire_comp, slab));
        s.has_retiring.store(true, Release);
        s.counters.slabs_evicted += 1;
        1
    }

    /// One telemetry line for the 60-present window.
    pub(crate) fn telemetry_line(&self) -> String {
        let s = self.read();
        let (used, budget) = (s.bytes, s.budget);
        format!(
            "srv_shadow: entries={} ({:.1} / {:.1} MiB) hits={} misses={} cpu_inv={} gpu_copy_sync={} hot_banned={} retry_slots={} cold_filt={} slabs_evict={} slabs_free={} skip=(len:{},kind:{},span:{},excl:{},read:{},alloc:{},paced:{})",
            s.entries.len(),
            used as f64 / (1u64 << 20) as f64,
            budget as f64 / (1u64 << 20) as f64,
            self.stats.hits.load(Relaxed),
            self.stats.misses.load(Relaxed),
            s.counters.cpu_inv,
            s.counters.gpu_copy_sync,
            s.cpu_hot.len(),
            s.pending_retry.len(),
            s.counters.cold_filtered,
            s.counters.slabs_evicted,
            s.counters.slabs_freed,
            self.stats.skip_len.load(Relaxed),
            self.stats.skip_kind.load(Relaxed),
            self.stats.skip_span.load(Relaxed),
            self.stats.skip_excl.load(Relaxed),
            self.stats.skip_read.load(Relaxed),
            self.stats.skip_alloc.load(Relaxed),
            self.stats.skip_paced.load(Relaxed),
        )
    }

    /// Releases every live and retired slab; called from `VulkanBackend::drop` before device teardown.
    pub(crate) fn shutdown(&self, _dev: &crate::Dev) {
        let slabs = {
            let mut s = self.lock();
            s.disabled = true;
            s.entries.clear();
            s.id_slots.clear();
            s.snap_pending.clear();
            s.snap_dirty.store(false, Release);
            s.snap_shards = std::array::from_fn(|_| Arc::new(FxMap::default()));
            s.current_snap = Arc::new(ReadSnap { shards: s.snap_shards.clone() });
            let mut to_free: Vec<Slab> = s.slabs.drain(..).flatten().collect();
            to_free.extend(s.retiring_slabs.drain(..).map(|(_, _, sl)| sl));
            s.has_retiring.store(false, Release);
            s.slab_bytes = 0;
            s.free.clear();
            s.page_entries.clear();
            s.backing_pages.clear();
            s.page_refs.clear();
            s.admit_seen.clear();
            s.bytes = 0;
            to_free
        };
        for slab in slabs {
            self.alloc.free(slab);
        }
    }
}

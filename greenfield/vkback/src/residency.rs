//! Live texture residency, the D3D12 path's budget (resource.rs `room`, `let_go_idle`): when
//! textures filled from title memory may be made, which idle ones are let go, and making them
//! again when a slot or a copy names them; and what holds the card's memory (`mem_report`).
//!
//! `streaming_budget_mb` reaches this module only through `streambudget::resolve` (#272): `over_line`
//! takes the resolved cap on streamed bytes and `let_go_idle` the resolved pool floor of the idle
//! soft cap, both derived from the cached budget of the device's largest `DEVICE_LOCAL` heap
//! (`umem::Memory::local_heap_budget`, the heap streamed textures are placed in).
//!
//! INVARIANT (#272): the physical line (`compute_over_line`), `vram_high_pressure` and
//! `vram_has_safety_floor` read that same heap's budget and `VK_EXT_memory_budget` usage
//! (`umem::Memory::physical_line_budget`, cached once in `cached_line_budget`), never
//! `umem::Kind::Vram`'s heap alone: without resizable BAR that is a ~256 MiB CPU-visible heap the
//! streamed textures, render targets and arena blocks are not in, so the line would measure BAR
//! pressure and the streaming cap would be sized against a different heap than the one the line
//! guards. On ReBAR and UMA devices (one device-local heap) both are the same heap. Only a device
//! with no device-local heap falls back to `Kind::Vram`'s, as before. Renderer and descriptor
//! threads; no locks beyond the 50 ms budget caches.
//!
//! Host-RAM admission floor (#150): `over_line` also takes the host side of the GTT line from
//! `/proc/meminfo` `MemAvailable` (cached 250 ms). Boxon may keep at most
//! `avail - BOXON_HOST_RAM_FLOOR_MB` bytes above the GTT headroom; when less remains, `og` turns
//! positive, `room_for_textures` refuses new streamed textures, GTT demotions stop and
//! `let_go_idle` evicts idle textures, keeping host RAM out of swap so a long frame stall does not
//! trip the title's 30 s hang watchdog (and a 32 GiB host does not OOM/oomd-kill the launcher).
//! `BOXON_HOST_RAM_FLOOR_MB=0` disables the clamp (default 1024 MiB; `VKB_GTT_BUDGET_GB` still
//! caps the driver budget first).

use crate::{img_bytes, residency, VulkanBackend};
use ash::vk;

/// Idle-frame threshold for the `#503` Phase 0 stale GPU-written target census (`~10–20 s`).
pub(crate) const IDLE_TARGET_FRAMES: u64 = 600;

/// Read-only per-60f window counters for `vram_high_pressure` toggles and `arena_streamed_cap`
/// transitions (`#503` Phase 0). Persists `last_*` across window resets so boundary flips count.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct PressureWindowStats {
    pub(crate) last_high_pressure: Option<bool>,
    pub(crate) hp_toggles: u32,
    pub(crate) hp_frames: u32,
    pub(crate) last_streamed_cap: Option<u64>,
    pub(crate) cap_transitions: u32,
    pub(crate) cap_min: u64,
    pub(crate) cap_max: u64,
    pub(crate) samples: u32,
}

impl PressureWindowStats {
    /// Records one present's `vram_high_pressure` state and resolved `arena_streamed_cap` (bytes).
    pub(crate) fn record(&mut self, high_pressure: bool, streamed_cap: u64) {
        if let Some(prev) = self.last_high_pressure
            && prev != high_pressure
        {
            self.hp_toggles = self.hp_toggles.saturating_add(1);
        }
        self.last_high_pressure = Some(high_pressure);
        if high_pressure {
            self.hp_frames = self.hp_frames.saturating_add(1);
        }
        if let Some(prev) = self.last_streamed_cap
            && prev != streamed_cap
        {
            self.cap_transitions = self.cap_transitions.saturating_add(1);
        }
        self.last_streamed_cap = Some(streamed_cap);
        if self.samples == 0 {
            self.cap_min = streamed_cap;
            self.cap_max = streamed_cap;
        } else {
            self.cap_min = self.cap_min.min(streamed_cap);
            self.cap_max = self.cap_max.max(streamed_cap);
        }
        self.samples = self.samples.saturating_add(1);
    }

    /// Snapshots this window's counters and resets per-window tallies while keeping `last_*`.
    pub(crate) fn take_window(&mut self) -> Self {
        let snap = *self;
        self.hp_toggles = 0;
        self.hp_frames = 0;
        self.cap_transitions = 0;
        self.cap_min = 0;
        self.cap_max = 0;
        self.samples = 0;
        snap
    }
}

/// Summary of guest-VA interval overlaps among live `flags & 7 != 0` targets (`#503` Phase 0).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct TargetOverlapCensus {
    pub(crate) total_count: u64,
    pub(crate) total_bytes: u64,
    pub(crate) overlap_count: u64,
    pub(crate) overlap_bytes: u64,
    /// Upper bound on VRAM reclaimable by aliasing each overlapping cluster to its largest member.
    pub(crate) aliasable_bytes: u64,
}

/// Sweeps `(start_va, end_va, resource_id, img_bytes)` tuples for live `flags & 7 != 0` targets
/// and counts overlapping guest-VA clusters (`#503` Phase 0).
pub(crate) fn census_placed_target_overlaps(mut intervals: Vec<(u64, u64, u64, u64)>) -> TargetOverlapCensus {
    intervals.retain(|&(start, end, _, _)| start != 0 && end > start);
    intervals.sort_unstable_by_key(|&(start, end, id, _)| (start, end, id));
    let mut out = TargetOverlapCensus::default();
    let mut cluster_end = 0u64;
    let mut c_count = 0u64;
    let mut c_bytes = 0u64;
    let mut c_max = 0u64;
    let flush = |out: &mut TargetOverlapCensus, cnt: u64, bytes: u64, max_b: u64| {
        if cnt > 1 {
            out.overlap_count += cnt;
            out.overlap_bytes += bytes;
            out.aliasable_bytes += bytes.saturating_sub(max_b);
        }
    };
    for (start, end, _, bytes) in intervals {
        out.total_count += 1;
        out.total_bytes += bytes;
        if c_count == 0 {
            cluster_end = end;
            c_count = 1;
            c_bytes = bytes;
            c_max = bytes;
        } else if start < cluster_end {
            cluster_end = cluster_end.max(end);
            c_count += 1;
            c_bytes += bytes;
            c_max = c_max.max(bytes);
        } else {
            flush(&mut out, c_count, c_bytes, c_max);
            cluster_end = end;
            c_count = 1;
            c_bytes = bytes;
            c_max = bytes;
        }
    }
    flush(&mut out, c_count, c_bytes, c_max);
    out
}

/// Summary of live `flags & 7 != 0` targets untouched for `>= IDLE_TARGET_FRAMES` (`#503` Phase 0).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct TargetIdleCensus {
    pub(crate) idle_count: u64,
    pub(crate) idle_bytes: u64,
    pub(crate) idle_unnamed_count: u64,
    pub(crate) idle_unnamed_bytes: u64,
}

/// Counts live `flags & 7 != 0` targets untouched for at least `min_idle_frames` presents.
/// Each item is `(img_bytes, last_used_present, is_named_in_descriptor_slot)`.
pub(crate) fn census_idle_targets(
    present_no: u64,
    min_idle_frames: u64,
    targets: impl Iterator<Item = (u64, u64, bool)>,
) -> TargetIdleCensus {
    let mut out = TargetIdleCensus::default();
    for (bytes, last_used, named) in targets {
        if present_no.saturating_sub(last_used) >= min_idle_frames {
            out.idle_count += 1;
            out.idle_bytes += bytes;
            if !named {
                out.idle_unnamed_count += 1;
                out.idle_unnamed_bytes += bytes;
            }
        }
    }
    out
}

/// How `ensure_image_or` ended: a slot refused for want of room waits for room
/// (`refused_slots`), one whose image could not be made is tried again (`slotwrite::Exit::Retry`).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ensured {
    Made,
    /// The card or the PC is over its line (or the texture is not one let go or refused).
    NoRoom,
    /// The image could not be made (noted).
    Failed,
}

/// Hysteresis gap (bytes) between tripping the residency spill/refuse line (`ov >= 0` or `og >= 0`)
/// and draining `refused_slots` once memory drops back under the line (#194: lowered from 384 MiB
/// so transient RTAS bursts do not permanently lock VRAM placement off).
const ROOM_HYSTERESIS: i64 = 96 << 20;

/// Headroom kept below the physical GTT budget (`#272`): 10% bounded to `[2 GiB, budget/6]`.
#[inline]
pub(crate) fn gtt_headroom(gtt_budget: u64) -> u64 {
    (gtt_budget / 10).max(2 << 30).min(gtt_budget / 6)
}

/// Computes `(over_vram, over_gtt)` in bytes (negative means under the line / headroom remains).
///
/// Uses a single budget-relative VRAM headroom (`max(budget / 8, 1.5 GiB)`, capped at `budget / 4`
/// so low-VRAM GPUs never saturate `vram_line` to zero) and a scaled render-target reserve
/// (`min(budget / 10, 1.5 GiB)` minus existing render-target bytes), crediting all usable free
/// device-local arena bytes across allocated blocks.
///
/// INVARIANT (#108, #124, #194): Placement may credit usable `arena_free` below physical OOM so
/// ready arena holes are reused (#124), whereas VRAM-pressure eviction must observe physical
/// `heap_usage` and always skip `is_gtt` images (#108).
pub(crate) fn compute_over_line(
    vram_usage: u64,
    vram_budget: u64,
    gtt_usage: u64,
    gtt_budget: u64,
    targets: u64,
    arena_free: u64,
) -> (i64, i64) {
    let vram_headroom = crate::streambudget::vram_headroom(vram_budget);
    let vram_line = vram_budget.saturating_sub(vram_headroom);
    let rt_reserve = crate::streambudget::rt_reserve(vram_budget);
    let kept = rt_reserve.saturating_sub(targets);
    let ov = (vram_usage + kept).saturating_sub(arena_free) as i64 - vram_line as i64;
    let gtt_line = gtt_budget.saturating_sub(gtt_headroom(gtt_budget));
    let og = if gtt_budget == 0 {
        i64::MIN / 2
    } else {
        gtt_usage as i64 - gtt_line as i64
    };
    (ov, og)
}

/// Applies the user's `streaming_budget_mb` cap against streamed (non-target) texture bytes rather
/// than total device-local VRAM, returning `(effective_over_vram, effective_budget)`. The cap is
/// bounded by `phys_budget`, the budget of the heap streamed textures live in.
///
/// INVARIANT (#272): `phys_budget` is the physical line's heap, which is the largest `DEVICE_LOCAL`
/// heap (`umem::Memory::physical_line_budget`), the heap streamed textures are placed in (arena
/// images in `Dev::find_mem(bits, DEVICE_LOCAL)`) and the one `streambudget::resolve` sized the cap
/// from, so a cap is never bounded by (or compared with) a different heap than the line guards.
/// It is not `Kind::Vram`'s heap: without resizable BAR that is a ~256 MiB BAR heap, and bounding
/// by it would clamp every cap (and the no-extension `auto` cap) to 256 MiB.
#[inline]
pub(crate) fn apply_streaming_budget(
    phys_ov: i64,
    phys_budget: u64,
    streamed_bytes: u64,
    streaming_cap_bytes: u64,
) -> (i64, u64) {
    if streaming_cap_bytes == 0 {
        return (phys_ov, phys_budget);
    }
    let cap = phys_budget.min(streaming_cap_bytes);
    let streamed_ov = streamed_bytes as i64 - cap as i64;
    if streamed_ov > phys_ov {
        (streamed_ov, cap)
    } else {
        (phys_ov, phys_budget)
    }
}

/// Soft cap on idle streamed arena texture bytes (`clamp(budget / 6, 512 MiB, 2 GiB)`, raised to
/// the tier `pool_floor`), tightened to `clamp(budget / 8, 512 MiB, 1792 MiB)` under high VRAM
/// pressure (#163). The floor does not apply under pressure: real pressure must still evict.
#[cfg(test)]
#[inline]
pub(crate) fn arena_streamed_cap_bytes(vram_budget: u64) -> u64 {
    arena_streamed_cap_bytes_for(vram_budget, false, crate::streambudget::LEGACY_POOL_FLOOR)
}

/// INVARIANT (#272): `pool_floor` is `Resolved::pool_floor_bytes` (`>= 512 MiB`, `<= 2 GiB`), so
/// the result is never below the legacy value and equals it when `pool_floor == 512 MiB`.
#[inline]
pub(crate) fn arena_streamed_cap_bytes_for(vram_budget: u64, high_pressure: bool, pool_floor: u64) -> u64 {
    if high_pressure {
        (vram_budget / 8).clamp(512 << 20, 1792 << 20)
    } else {
        (vram_budget / 6).clamp(512 << 20, 2048 << 20).max(pool_floor)
    }
}

/// Proportional high-pressure headroom (`12.5%` of budget, clamped to `[768 MiB, 1,536 MiB]`,
/// `#503` Phase 2). Keeps `>= 12 GiB` GPUs at the exact `1,536 MiB` threshold while preventing
/// `6–8 GiB` usable budgets from triggering high-pressure prematurely.
#[inline]
pub(crate) fn high_pressure_headroom(budget: u64) -> u64 {
    (budget / 8).clamp(768 << 20, 1536 << 20)
}

/// Returns true when physical device-local VRAM usage exceeds 85% of budget or
/// headroom drops below [`high_pressure_headroom`] (`#163`, `#503`).
///
/// INVARIANT (#272, #503): `used`/`budget` are the physical line's heap (the largest `DEVICE_LOCAL`
/// heap, `Memory::physical_line_budget`), the heap the streaming budget is sized from.
#[inline]
pub(crate) fn vram_high_pressure(used: u64, budget: u64) -> bool {
    budget > 0
        && (used.saturating_mul(100) >= budget.saturating_mul(85)
            || budget.saturating_sub(used) < high_pressure_headroom(budget))
}

/// Evaluates [`vram_high_pressure`] with hysteresis (`#503` Phase 2): enters at `>= 85%` or
/// `headroom < high_pressure_headroom(budget)` and exits only once usage drops below `80%` AND
/// headroom recovers to at least `high_pressure_headroom(budget) + 256 MiB`.
#[inline]
pub(crate) fn vram_high_pressure_with_hysteresis(was_high: bool, used: u64, budget: u64) -> bool {
    if budget == 0 {
        return false;
    }
    if !was_high {
        vram_high_pressure(used, budget)
    } else {
        let exit_hr = high_pressure_headroom(budget).saturating_add(256 << 20);
        !(used.saturating_mul(100) < budget.saturating_mul(80)
            && budget.saturating_sub(used) >= exit_hr)
    }
}

/// Smooth piecewise-linear streamed-texture soft cap across `75%..=88%` physical VRAM usage,
/// quantized to `16 MiB` steps (`#503` Phase 2).
///
/// INVARIANT (#503): Replaces the binary `1,800 -> 768 MiB` cliff on `6–8 GiB` GPUs with a
/// monotonically non-increasing ramp (zero `> 256 MiB` single-percent discontinuities) while
/// staying strictly identical to `normal_cap` below `75%` and `tight_cap` at/above `88%`.
#[inline]
pub(crate) fn arena_streamed_cap_bytes_smooth(used: u64, budget: u64, pool_floor: u64) -> u64 {
    let normal_cap = arena_streamed_cap_bytes_for(budget, false, pool_floor);
    let tight_cap = arena_streamed_cap_bytes_for(budget, true, pool_floor);
    if budget == 0 || normal_cap <= tight_cap {
        return normal_cap;
    }
    let start = budget.saturating_mul(75) / 100;
    let end = (budget.saturating_mul(88) / 100)
        .min(budget.saturating_sub(high_pressure_headroom(budget)))
        .max(start.saturating_add(1));
    if used <= start {
        return normal_cap;
    }
    if used >= end {
        return tight_cap;
    }
    let span = (end - start) as u128;
    let prog = (used - start) as u128;
    let drop = ((normal_cap - tight_cap) as u128 * prog / span) as u64;
    let raw = normal_cap.saturating_sub(drop);
    const STEP: u64 = 16 << 20;
    ((raw + STEP / 2) / STEP * STEP).clamp(tight_cap, normal_cap)
}

/// `true` when `usage` stays at least 512 MiB below `budget`, or the heap reports no budget (`0`).
/// Pure body of `VulkanBackend::vram_has_safety_floor`.
#[inline]
pub(crate) fn has_safety_floor(usage: u64, budget: u64) -> bool {
    budget == 0 || usage.saturating_add(512 << 20) < budget
}

/// Default host available-RAM floor (MiB) kept free for the OS/desktop while Boxon's streamed
/// textures occupy GTT (`#150`). `BOXON_HOST_RAM_FLOOR_MB=0` disables the host clamp.
pub(crate) const HOST_RAM_FLOOR_DEFAULT_MB: u64 = 1024;
/// Upper bound accepted from `BOXON_HOST_RAM_FLOOR_MB` (1 TiB, effectively disabling the clamp).
const HOST_RAM_FLOOR_MAX_MB: u64 = 1 << 20;

/// Configured host available-RAM floor in bytes (`BOXON_HOST_RAM_FLOOR_MB`, read once; default
/// 1024 MiB, `0` = disabled).
///
/// #150: Owner/removal: keep the OS/desktop out of swap while streamed textures live in GTT;
/// remove once `umem`/`vkback` no longer place streamed textures in host-visible memory on
/// discrete GPUs.
pub(crate) fn host_ram_floor_bytes() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        crate::envc!("BOXON_HOST_RAM_FLOOR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(HOST_RAM_FLOOR_DEFAULT_MB)
            .min(HOST_RAM_FLOOR_MAX_MB)
            .saturating_mul(1 << 20)
    })
}

/// Pure parser for the `MemAvailable:` line of `/proc/meminfo` (bytes) (`#150`).
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_mem_available_bytes(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?;
        let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
        Some(kb.saturating_mul(1024))
    })
}

#[cfg(target_os = "linux")]
fn read_host_available_bytes() -> Option<u64> {
    parse_mem_available_bytes(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

#[cfg(not(target_os = "linux"))]
fn read_host_available_bytes() -> Option<u64> {
    None
}

/// Cached host `MemAvailable` bytes (250 ms TTL, zero per-frame syscalls); `None` when host RAM
/// availability is unavailable (non-Linux or unreadable `/proc/meminfo`) (`#150`).
pub(crate) fn host_available_bytes() -> Option<u64> {
    static CACHE: std::sync::Mutex<Option<(std::time::Instant, Option<u64>)>> =
        std::sync::Mutex::new(None);
    let mut g = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, value)) = *g
        && at.elapsed().as_millis() < 250
    {
        return value;
    }
    let value = read_host_available_bytes();
    *g = Some((std::time::Instant::now(), value));
    value
}

/// Host-RAM side of the GTT line (`#150`): positive bytes mean less than the GTT headroom of host
/// RAM remains above `floor`, so Boxon must stop adding GTT memory and evict textures. Negative
/// (or `i64::MIN / 2` when disabled/unavailable/zero budget) leaves the driver's GTT line in charge.
pub(crate) fn host_gtt_over(gtt_budget: u64, host_avail: Option<u64>, floor: u64) -> i64 {
    let Some(avail) = host_avail else {
        return i64::MIN / 2;
    };
    if floor == 0 || gtt_budget == 0 {
        return i64::MIN / 2;
    }
    let headroom = gtt_headroom(gtt_budget).min(i64::MAX as u64) as i64;
    let allowed = avail.saturating_sub(floor).min(i64::MAX as u64) as i64;
    headroom.saturating_sub(allowed)
}

/// Whether host available RAM is below the configured floor plus `gtt_budget`'s headroom.
pub(crate) fn host_ram_pressure_for(gtt_budget: u64) -> bool {
    host_gtt_over(gtt_budget, host_available_bytes(), host_ram_floor_bytes()) > 0
}

/// Evaluates whether there is room for new VRAM textures, requiring `hysteresis` extra headroom to
/// re-enable VRAM placement after having tripped the line.
#[inline]
pub(crate) fn room_with_hysteresis(was_room: bool, ov: i64, og: i64, hysteresis: i64) -> bool {
    if was_room {
        ov < 0 && og < 0
    } else {
        ov < -hysteresis && og < -hysteresis
    }
}

#[derive(Clone, Copy)]
struct BudgetCacheSlot {
    at: Option<std::time::Instant>,
    key: usize,
    budget: umem::Budget,
}

const EMPTY_BUDGET: umem::Budget = umem::Budget {
    heap_size: 0,
    heap_budget: 0,
    heap_usage: 0,
    held: 0,
    used: 0,
    budget_ext: false,
};

fn cached_budget_for(
    tm: &crate::tmem::TitleMemory,
    kind: umem::Kind,
    slot: &std::sync::Mutex<BudgetCacheSlot>,
) -> umem::Budget {
    cached_budget_with(tm, slot, |m| m.budget(kind))
}

/// `slot`'s budget if it is under 50 ms old and for this `umem::Memory`, else `fresh(m)` stored.
fn cached_budget_with(
    tm: &crate::tmem::TitleMemory,
    slot: &std::sync::Mutex<BudgetCacheSlot>,
    fresh: impl FnOnce(&umem::Memory) -> umem::Budget,
) -> umem::Budget {
    let key = &*tm.m as *const umem::Memory as usize;
    {
        let g = slot.lock().unwrap_or_else(|e| e.into_inner());
        if g.key == key && g.at.is_some_and(|t| t.elapsed().as_millis() < 50) {
            return g.budget;
        }
    }
    let fresh = fresh(&tm.m);
    let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
    *g = BudgetCacheSlot {
        at: Some(std::time::Instant::now()),
        key,
        budget: fresh,
    };
    fresh
}

impl VulkanBackend {
    /// Makes the image of a texture let go or refused, if there is room (or `force`: a copy needs
    /// it). False if it has none.
    pub(crate) fn ensure_image(&mut self, id: u64, force: bool) -> bool {
        self.ensure_image_or(id, force) == Ensured::Made
    }

    /// `ensure_image`, telling a refusal for want of room from a creation that failed.
    pub(crate) fn ensure_image_or(&mut self, id: u64, force: bool) -> Ensured {
        if self.res.images.contains_key(&id) {
            return Ensured::Made;
        }
        let Some(&(d, k)) = self.res.lazy.get(&id) else { return Ensured::NoRoom };
        if !force && self.texture_place() == crate::srclife::Place::None {
            return Ensured::NoRoom;
        }
        match self.make_image(&d, id, Some(k)) {
            Ok(i) => {
                self.res.images.insert(id, i);
                self.bump_tex_epoch();
                self.res.lazy.remove(&id);
                self.res.unnamed.insert(id, (std::time::Instant::now(), self.res.frame_no));
                Ensured::Made
            }
            Err(e) => {
                self.note("image creation failed", || format!("{id:#x}: {e}"));
                Ensured::Failed
            }
        }
    }

    /// Cached budget (50 ms TTL) of the physical VRAM line's heap so present sweeps and
    /// placed-image creation avoid thousands of redundant `vkGetPhysicalDeviceMemoryProperties2`
    /// driver ioctls (#193, #195).
    ///
    /// INVARIANT (#272): the largest `DEVICE_LOCAL` heap (`umem::Memory::physical_line_budget`),
    /// the same heap `cached_local_budget` / `streaming_policy` size the streaming budget from;
    /// `Kind::Vram`'s heap only on a device without a device-local heap.
    fn cached_line_budget(&self) -> Option<umem::Budget> {
        let tm = self.tm.as_ref()?;
        static CACHE: std::sync::Mutex<BudgetCacheSlot> =
            std::sync::Mutex::new(BudgetCacheSlot { at: None, key: 0, budget: EMPTY_BUDGET });
        Some(cached_budget_with(tm, &CACHE, |m| m.physical_line_budget()))
    }

    /// Cached budget (50 ms TTL) of the device's effective GPU memory pool
    /// (`umem::Memory::effective_gpu_budget`: largest `DEVICE_LOCAL` heap on discrete GPUs;
    /// unified carve-out + GTT pool on UMA / integrated APUs, `#272`, `#362`). `EMPTY_BUDGET`
    /// (`auto` -> legacy) when the device has no matching heap; `None` without title memory.
    fn cached_local_budget(&self) -> Option<umem::Budget> {
        let tm = self.tm.as_ref()?;
        static CACHE: std::sync::Mutex<BudgetCacheSlot> = std::sync::Mutex::new(BudgetCacheSlot {
            at: None,
            key: 0,
            budget: EMPTY_BUDGET,
        });
        Some(cached_budget_with(tm, &CACHE, |m| {
            m.effective_gpu_budget().map_or(EMPTY_BUDGET, |(_, b)| b)
        }))
    }

    /// The streaming-budget setting resolved for this card (`streambudget::resolve`, #272), and the
    /// largest device-local heap's budget it was resolved from. Writes one `vk.log` line
    /// (`streambudget::report_line`) the first time, and again whenever the setting changes.
    ///
    /// INVARIANT (#272): both the tier (pool floor) and the no-extension cap come from the largest
    /// `DEVICE_LOCAL` heap, never from `Kind::Vram`'s heap (a ~256 MiB BAR heap without resizable
    /// BAR), so `auto` resolves identically on ReBAR and non-ReBAR cards of the same VRAM. That is
    /// also the heap the physical line reads (`cached_line_budget`).
    fn streaming_policy(&self) -> (crate::streambudget::Resolved, umem::Budget) {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        static LOGGED: AtomicU32 = AtomicU32::new(u32::MAX);
        let local = self.cached_local_budget().unwrap_or(EMPTY_BUDGET);
        let mb = crate::config_overlay::streaming_budget_mb();
        let setting = crate::streambudget::Setting::from_mb(mb);
        let r = crate::streambudget::resolve(setting, local.into());
        if LOGGED.swap(mb, Relaxed) != mb
            && let Some(tm) = self.tm.as_ref()
        {
            let heap = tm.m.effective_gpu_budget().map(|(h, _)| h);
            let line_heap = self.cached_line_budget().map_or(0, |v| v.heap_size);
            crate::hotkey::log(&crate::streambudget::report_line(
                setting,
                heap,
                local.into(),
                line_heap,
                r,
            ));
        }
        (r, local)
    }

    /// How far the card's memory and the PC's (GTT) stand from their lines, in bytes (negative:
    /// under), and the VRAM budget: the D3D12 path's `room`.
    pub(crate) fn over_line(&self) -> Option<(i64, i64, u64)> {
        let tm = self.tm.as_ref()?;
        let v = self.cached_line_budget()?;
        let g = gtt_budget(tm);
        if v.heap_budget == 0 {
            return None;
        }
        // The bytes of render targets/depth/UAVs (`flags & 7 != 0`) and streamed textures (`flags & 7 == 0`),
        // summed over every image at most once a second (the sum per call was 1.4 % of the renderer, p28).
        let (targets, streamed) = match self.res.target_bytes.get() {
            (Some(at), t, s) if at.elapsed() < std::time::Duration::from_secs(1) => (t, s),
            _ => {
                let (mut t, mut s) = (0u64, 0u64);
                for i in self.res.images.values() {
                    if self.res.life.is_gtt(i.image) {
                        continue;
                    }
                    if i.desc.flags & 7 != 0 {
                        t += img_bytes(i);
                    } else {
                        s += img_bytes(i);
                    }
                }
                self.res.target_bytes.set((Some(std::time::Instant::now()), t, s));
                (t, s)
            }
        };
        // Credit all usable free bytes in device-local arena blocks (GTT blocks hold spilled textures).
        let arena_free = self.res.arena.free_where(|ty| self.device_local(ty));
        let (phys_ov, og) = compute_over_line(v.heap_usage, v.heap_budget, g.heap_usage, g.heap_budget, targets, arena_free);
        // INVARIANT (#150): the GTT line also obeys the host-RAM floor + GTT headroom, not only
        // the driver's `heapBudget` (RADV reports ~half of host RAM for GTT). Without this a
        // 32 GiB host fills 13+ GiB of GTT -> swap/OOM thrash -> title 30 s hang watchdog and
        // unclean launcher death; positive `og` refuses new textures, stops GTT demotions, and
        // lets `let_go_idle` evict them until `MemAvailable` recovers.
        let og = og.max(host_gtt_over(g.heap_budget, host_available_bytes(), host_ram_floor_bytes()));
        // INVARIANT (#272): `auto` resolves from the largest `DEVICE_LOCAL` heap
        // (`streambudget::resolve`); an explicit value resolves to exactly `N << 20` as before.
        // `v` is that same heap (`cached_line_budget`: where streamed textures live, and what the
        // physical line above measured), so the cap is bounded by the heap it was sized from.
        let (policy, _) = self.streaming_policy();
        let (ov, eff_budget) =
            apply_streaming_budget(phys_ov, v.heap_budget, streamed, policy.cap_bytes);
        Some((ov, og, eff_budget))
    }

    /// Drains any pooled images pinning otherwise-empty arena blocks, then reclaims excess empty
    /// blocks back to Vulkan under `high_pressure` (`#195`, `O7`).
    pub(crate) fn reclaim_arena_with_pool(&mut self, done: u64, high_pressure: bool) -> usize {
        let mem_types = &self.d.mem.memory_types[..self.d.mem.memory_type_count as usize];
        let is_vram = |ty: u32| {
            mem_types
                .get(ty as usize)
                .is_some_and(|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
        };
        let blks = self.res.arena.emptyable_pooled_blocks(
            |blk| self.res.img_pool.pooled_bytes_in(blk),
            high_pressure,
            is_vram,
        );
        for blk in blks {
            for (image, piece) in self.res.img_pool.drain_block(blk) {
                unsafe { self.d.dev.destroy_image(image, None); }
                self.res.arena.free(piece);
            }
        }
        self.res.arena
            .reclaim_empty_under_pressure(&self.d.dev, done, high_pressure, is_vram)
    }

    /// Whether textures filled from title memory may be made now (under both lines). Asked at most
    /// every 100 ms.
    pub(crate) fn room_for_textures(&mut self) -> bool {
        if self.res.room_at.0.elapsed().as_millis() < 100 {
            return self.res.room_at.1;
        }
        let high_pressure = self.device_local_pressure();
        if let Some(v) = self.cached_line_budget()
            && v.heap_budget > 0
        {
            let pool_floor = self.streaming_policy().0.pool_floor_bytes;
            let cap = arena_streamed_cap_bytes_smooth(v.heap_usage, v.heap_budget, pool_floor);
            let mut pw = self.res.pressure_win.get();
            pw.record(high_pressure, cap);
            self.res.pressure_win.set(pw);
        }
        let host_pressure = self.host_ram_pressure();
        let completed = self.completed_serial();
        self.reclaim_arena_with_pool(completed, high_pressure || host_pressure);
        self.res.life.gtt_room_at = None;
        let was_room = self.res.room_at.1;
        let over = self.over_line();
        // INVARIANT (#150): host-RAM pressure denies new texture placement even if the driver's
        // GTT budget still shows room; the GTT line's own positive `og` also keeps `room` false.
        let room = !host_pressure
            && over.is_none_or(|(v, g, _)| room_with_hysteresis(was_room, v, g, ROOM_HYSTERESIS));
        let any_place = room || (!host_pressure && over.is_none_or(|(_, g, _)| g < 0));
        // Room again (in VRAM or GTT): wake refused slots so they can spill or re-enter VRAM (#194).
        if (room && !was_room) || (any_place && !self.desc.refused_slots.is_empty()) {
            let refused: Vec<u64> = self.desc.refused_slots.drain().collect();
            self.desc.uncache.extend_from_slice(&refused);
            self.desc.retry_slots.extend(refused);
        }
        self.res.room_at = (std::time::Instant::now(), room);
        room
    }

    /// Whether the card's physical VRAM is under high pressure (`vram_high_pressure_with_hysteresis`, `#163`, `#503`).
    ///
    /// INVARIANT (#272, #503): reads the physical line's heap (the largest `DEVICE_LOCAL` heap, with its
    /// `VK_EXT_memory_budget` usage), the heap the streaming budget is sized from; not `Kind::Vram`'s heap.
    pub(crate) fn device_local_pressure(&self) -> bool {
        let Some(v) = self.cached_line_budget() else { return false };
        let was_high = self.res.pressure_win.get().last_high_pressure.unwrap_or(false);
        vram_high_pressure_with_hysteresis(was_high, v.heap_usage, v.heap_budget)
    }

    /// True when physical VRAM stays at least 512 MiB below budget so existing ready VRAM arena
    /// holes can be reused before spilling streamed textures to GTT (#194).
    ///
    /// INVARIANT (#272): the physical line's heap (the largest `DEVICE_LOCAL` heap), not `Kind::Vram`'s.
    pub(crate) fn vram_has_safety_floor(&self) -> bool {
        self.cached_line_budget()
            .is_none_or(|v| has_safety_floor(v.heap_usage, v.heap_budget))
    }

    /// True when the host-RAM floor (`#150`) currently pushes the GTT line positive, so texture
    /// placement and GTT demotion must stop and idle textures should drain.
    pub(crate) fn host_ram_pressure(&self) -> bool {
        let Some(tm) = self.tm.as_ref() else { return false };
        host_ram_pressure_for(gtt_budget(tm).heap_budget)
    }

    /// Marks a live `flags & 7 != 0` target as used on the current present (`#503` Phase 0/5).
    /// O(1) lookup-only fast path: non-target IDs never allocate or insert into `target_last_used`,
    /// and `gtt_targets` is only checked when at least one target has been demoted to GTT.
    #[inline]
    pub(crate) fn touch_target(&mut self, id: u64) {
        if let Some(last) = self.res.target_last_used.get_mut(&id) {
            *last = self.present_no;
            if !self.res.life.gtt_targets.is_empty() && self.res.life.gtt_targets.contains(&id) {
                self.res.life.gtt_target_touched.insert(id);
            }
        }
    }

    /// The D3D12 path's `let_go_idle` with its keep rule (`vram_keep`), at each present. Only
    /// images of textures filled from title memory that no slot names, idle 4 frames and:
    /// - under the line less 2 % of the budget: none go;
    /// - up to the line plus 5 %: those idle 5 s, oldest first, until 5 % under the line;
    /// - beyond: those idle 1.5 s, the same way.
    ///
    /// They are retired once the GPU is past them and made again from title memory when a slot or
    /// a copy names them (`ensure_image`).
    pub(crate) fn let_go_idle(&mut self) {
        let t0 = crate::tick::Tick::now();
        let high_pressure = self.device_local_pressure();
        let host_pressure = self.host_ram_pressure();
        if let Some(v) = self.cached_line_budget()
            && v.heap_budget > 0
        {
            let pool_floor = self.streaming_policy().0.pool_floor_bytes;
            let cap = arena_streamed_cap_bytes_smooth(v.heap_usage, v.heap_budget, pool_floor);
            let mut pw = self.res.pressure_win.get();
            pw.record(high_pressure, cap);
            self.res.pressure_win.set(pw);
        }
        let completed = self.completed_serial();
        self.compact_sparse_arena_block(completed);
        self.promote_hot_gtt_textures(completed, high_pressure);
        self.promote_touched_gtt_targets(completed, high_pressure);
        self.demote_stale_targets(completed, high_pressure);
        let reclaimed = self.reclaim_arena_with_pool(completed, high_pressure || host_pressure);
        if reclaimed > 0 {
            self.res.room_at.0 = std::time::Instant::now() - std::time::Duration::from_secs(1);
            self.res.life.gtt_room_at = None;
        }
        // #149: Periodically null stale slots pinning destroyed images in `kept_shown`.
        if !self.res.kept_shown.is_empty() && self.present_no.is_multiple_of(120) {
            self.sweep_kept_shown();
        }
        if self.res.unnamed.is_empty() {
            return;
        }
        let Some((ov, og, budget)) = self.over_line() else { return };
        let pct = (budget / 100) as i64;
        let over = ov.max(og);
        let streamed_bytes = self.res.target_bytes.get().2;
        let pool_floor = self.streaming_policy().0.pool_floor_bytes;
        let streamed_cap = match self.cached_line_budget() {
            Some(v) if v.heap_budget == budget => {
                arena_streamed_cap_bytes_smooth(v.heap_usage, budget, pool_floor)
            }
            _ => arena_streamed_cap_bytes_for(budget, high_pressure, pool_floor),
        };
        let over_streamed_cap = streamed_bytes > streamed_cap;
        let sweep_ms = if self.res.room_at.1 && !over_streamed_cap { 250u128 } else { 100u128 };
        if self.res.life.sweep_at.is_some_and(|t| t.elapsed().as_millis() < sweep_ms) {
            return;
        }
        self.res.life.sweep_at = Some(std::time::Instant::now());
        let soft_cap = over < -2 * pct && (self.res.unnamed.len() > 2048 || over_streamed_cap);
        if (over < -2 * pct || (budget >= (20 << 30) && over < 0)) && !soft_cap {
            self.pf("tex: let go idle (sweep)", t0);
            return;
        }
        let ms = if !soft_cap {
            if over <= 5 * pct { 5000 } else { 1500 }
        } else if over_streamed_cap {
            2500
        } else {
            10_000
        };
        // INVARIANT (#195, #194): Smooth per-sweep eviction caps (256 when over `streamed_cap` so
        // unnamed cutscene textures stay bounded near `streamed_cap` instead of growing to 3+ GiB,
        // 128 when over VRAM line, 64 otherwise) and hoist `now` + `bump_tex_epoch` outside the loop.
        let max_evict = if soft_cap && over_streamed_cap {
            256
        } else if over > 0 {
            128
        } else {
            64
        };
        // INVARIANT (#150): host-RAM pressure also evicts GTT-resident idle textures (not only
        // VRAM ones) and forbids warm VRAM -> GTT demotion while host RAM is under the floor.
        let vram_pressure = !soft_cap && !host_pressure && ov >= og;
        let mut to_free = if soft_cap {
            (streamed_bytes.saturating_sub(streamed_cap) as i64).max(if self.res.unnamed.len() > 2048 { 64 << 20 } else { 0 })
        } else {
            over + 5 * pct
        };
        let frame = self.res.frame_no;
        let now = std::time::Instant::now();
        // INVARIANT (#194): Prefer evicting idle textures from the least-occupied arena blocks
        // (bucketed to 8 MiB) so `reclaim_empty_under_pressure` empties whole 64 MiB BOs back to
        // RADV instead of scattering holes across dozens of pinned blocks.
        let mut blk_used = self.res.arena.block_used_bytes_snapshot();
        // INVARIANT (#195): Subtract parked pooled bytes (O7) so emptyable pooled blocks are not
        // treated as full (skipping `u64::MAX` tombstones).
        for (blk, used) in blk_used.iter_mut().enumerate() {
            if *used != u64::MAX {
                *used = used.saturating_sub(self.res.img_pool.pooled_bytes_in(blk));
            }
        }
        let mut idle: Vec<(u64, std::time::Instant, u64)> = self
            .res
            .unnamed
            .iter()
            .filter(|&(id, &(at, f))| {
                frame.saturating_sub(f) >= 4
                    && now.saturating_duration_since(at).as_millis() >= ms
                    && (!vram_pressure || !self.res.images.get(id).is_some_and(|img| self.res.life.is_gtt(img.image)))
                    && (!soft_cap || self.res.images.get(id).is_some_and(|img| self.res.arena_of.contains_key(&img.image)))
            })
            .map(|(&id, &(at, _))| {
                let occ = self
                    .res
                    .images
                    .get(&id)
                    .and_then(|img| self.res.arena_of.get(&img.image))
                    .and_then(|&(blk, _, _)| blk_used.get(blk).copied())
                    .map_or(u64::MAX, |u| u >> 23);
                (occ, at, id)
            })
            .collect();
        if idle.len() > max_evict {
            idle.select_nth_unstable(max_evict);
            idle.truncate(max_evict);
        }
        idle.sort_unstable();
        let gtt_has_room = og < -2 * pct;
        let mut warm_count = 0usize;
        let mut warm_bytes = 0u64;
        let mut evicted = false;
        for (_, at, id) in idle {
            if to_free <= 0 {
                break;
            }
            let idle_ms = now.saturating_duration_since(at).as_millis();
            let is_gtt = self
                .res
                .images
                .get(&id)
                .is_some_and(|img| self.res.life.is_gtt(img.image));
            if crate::tiering::classify_eviction(
                vram_pressure,
                gtt_has_room,
                is_gtt,
                idle_ms,
                warm_count,
                warm_bytes,
            ) == crate::tiering::EvictAction::WarmDemoteGtt
                && let Some(freed) = self.try_warm_demote_idle(id, completed)
            {
                to_free -= freed as i64;
                warm_count += 1;
                warm_bytes += freed;
                evicted = true;
                continue;
            }
            self.res.unnamed.remove(&id);
            if !self.evictable(id) || self.res.naming.contains_key(&id) {
                continue;
            }
            let Some(img) = self.res.images.remove(&id) else { continue };
            to_free -= img_bytes(&img) as i64;
            let key = self.tex_key_of(id);
            self.res.lazy.insert(id, (img.desc, key));
            let views = self.take_views(img.image);
            self.retire_image(img, views, "image let go idle while descriptors show it");
            if self.res.texw.watched(id) {
                self.res.texw.remove(id);
            }
            self.res.tex_keys.remove(&id);
            self.res.fill_info.remove(&id);
            self.res.img_slots.remove(&id);
            self.res.let_go.0 += 1;
            evicted = true;
        }
        if evicted {
            self.bump_tex_epoch();
            self.res.texw.publish();
            self.res.room_at.0 = std::time::Instant::now() - std::time::Duration::from_secs(1);
            self.res.life.gtt_room_at = None;
        }
        self.pf("tex: let go idle (sweep)", t0);
    }
}

impl VulkanBackend {
    /// Live: what holds GPU memory (diagnostics): images by their own or arena memory, their
    /// approximate bytes (top mip, all layers, x4/3 with mips), images retired and not yet freed,
    /// arena blocks and their free bytes.
    pub fn mem_report(&self) -> String {
        let approx = img_bytes;
        let (mut own, mut own_b, mut ar, mut ar_b) = (0u64, 0u64, 0u64, 0u64);
        // Of the arena's images: GPU-written ones (render target, depth, UAV: desc flags & 7), count and bytes; the
        // rest are copies of title textures (VRAM breakdown, 2026-11-29).
        let (mut ar_t, mut ar_t_b) = (0u64, 0u64);
        for i in self.res.images.values() {
            if self.res.arena_of.contains_key(&i.image) {
                ar += 1;
                ar_b += approx(i);
                if i.desc.flags & 7 != 0 {
                    ar_t += 1;
                    ar_t_b += approx(i);
                }
            } else { own += 1; own_b += approx(i); }
        }
        let retired = self.res.retired.iter().filter(|r| r.2.is_some()).count();
        let retired_b: u64 = self.res.retired.iter().filter_map(|r| r.2.as_ref()).map(approx).sum();
        let (blocks, free) = self.res.arena.usage();
        let (v_blk, v_free) = self.res.arena.usage_where(|ty| self.device_local(ty));
        let (g_blk, g_free) = self.res.arena.usage_where(|ty| !self.device_local(ty));
        let (empty, largest) = self.res.arena.empty_and_largest();
        let pad = self.res.arena.pad_report().line();
        let heaps = self.tm.as_ref().map(|t| {
            let (v, g) = (t.m.budget(umem::Kind::Vram), residency::gtt_budget(t));
            format!("; VRAM {}/{} MB, GTT {}/{} MB (use/budget)", v.heap_usage >> 20, v.heap_budget >> 20, g.heap_usage >> 20, g.heap_budget >> 20)
        }).unwrap_or_default();
        // #150: surface the host-RAM clamp only while it is active so future reports show why
        // streamed textures were refused / evicted.
        let host_note = match (self.tm.as_ref(), host_available_bytes(), host_ram_floor_bytes()) {
            (Some(t), Some(avail), floor) if floor > 0 => {
                let g = gtt_budget(t);
                let over = host_gtt_over(g.heap_budget, Some(avail), floor);
                if over > 0 {
                    format!(
                        "; host RAM low: available {} MB, floor {} MB (GTT host over {} MB)",
                        avail >> 20,
                        floor >> 20,
                        over >> 20
                    )
                } else {
                    String::new()
                }
            }
            _ => String::new(),
        };
        let kept_b: u64 = self.res.kept_shown.values().map(|(_, i)| approx(i)).sum();
        let temps: u64 = self.sync.inflight_temps.iter().flat_map(|(_, b)| b.iter()).map(|b| b.size).sum();
        let report = umem::memreport::summary();
        let report = if report.is_empty() { report } else { format!("; device memory by owner: {report}") };
        // Placement census (row 5a, with UMEM_MEMREPORT): placed textures live now by 256 MiB of title address,
        // GPU-written (render target, depth, UAV: desc flags & 7) and sampled, in MB. Says which objects sit in which
        // of the title's view spaces (boxon-hle viewspace.rs).
        let report = if report.is_empty() { report } else {
            let mut by: std::collections::BTreeMap<u64, [u64; 2]> = Default::default();
            for (&(at, id), &end) in &self.res.placed_at {
                let written = self.res.placed_keys.get(&id).and_then(|(_, w)| {
                    let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                    frame::d3d::ResourceDesc::parse(&b)
                }).is_some_and(|d| d.flags & 7 != 0);
                by.entry(at >> 28).or_default()[usize::from(!written)] += end.saturating_sub(at);
            }
            let parts: Vec<String> = by.iter().map(|(b, [w, r])| format!("{:#x}: written {} sampled {}", b << 28, w >> 20, r >> 20)).collect();
            format!("{report}; placed textures by address (MB): {}", parts.join(", "))
        };
        let (pool_hits, pool_misses, pool_evicted, pool_expired) = self.res.img_pool.stats();
        let (pre_hits, pre_made, pre_ready) = self.res.img_pool.precreator_stats();
        // #503 Phase 0 read-only census: overlapping guest-VA targets, stale >=600f targets,
        // and per-60f `vram_high_pressure` / `arena_streamed_cap` transition counts.
        let mut target_intervals: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(self.res.target_va.len());
        let mut seen_target_ids: crate::fx::HashSet<u64> = crate::fx::HashSet::default();
        for (&id, &(start, end)) in &self.res.target_va {
            if let Some(i) = self.res.images.get(&id)
                && i.desc.flags & 7 != 0
            {
                seen_target_ids.insert(id);
                target_intervals.push((start, end, id, approx(i)));
            }
        }
        for (&(at, id), &end) in &self.res.placed_at {
            if !seen_target_ids.contains(&id)
                && let Some(i) = self.res.images.get(&id)
                && i.desc.flags & 7 != 0
            {
                seen_target_ids.insert(id);
                target_intervals.push((at, end, id, approx(i)));
            }
        }
        let ov_census = census_placed_target_overlaps(target_intervals);
        let idle_census = census_idle_targets(
            self.present_no,
            IDLE_TARGET_FRAMES,
            self.res
                .images
                .iter()
                .filter(|(_, i)| i.desc.flags & 7 != 0 && !self.res.life.is_gtt(i.image))
                .map(|(&id, i)| {
                    let last = self.res.target_last_used.get(&id).copied().unwrap_or(self.present_no);
                    (approx(i), last, self.res.naming.contains_key(&id))
                }),
        );
        let mut pw = self.res.pressure_win.get();
        let pw_snap = pw.take_window();
        self.res.pressure_win.set(pw);
        let census = format!(
            "; target census: va_overlap {}/{} (~{} MB, aliasable ~{} MB), idle>={}f {} (~{} MB; unnamed {} ~{} MB); pressure_win: hp_toggles {} hp_frames {}/{} cap_transitions {} cap_mb {}..{}",
            ov_census.overlap_count,
            ov_census.total_count,
            ov_census.overlap_bytes >> 20,
            ov_census.aliasable_bytes >> 20,
            IDLE_TARGET_FRAMES,
            idle_census.idle_count,
            idle_census.idle_bytes >> 20,
            idle_census.idle_unnamed_count,
            idle_census.idle_unnamed_bytes >> 20,
            pw_snap.hp_toggles,
            pw_snap.hp_frames,
            pw_snap.samples,
            pw_snap.cap_transitions,
            pw_snap.cap_min >> 20,
            pw_snap.cap_max >> 20,
        );
        format!("images own memory {own} (~{} MB), in the arena {ar} (~{} MB; GPU-written {ar_t} ~{} MB, texture copies {} ~{} MB); retired, not freed yet {retired} (~{} MB); img_pool {} (~{} MB, hits {pool_hits} misses {pool_misses} evicted {pool_evicted} expired {pool_expired}; precreated {pre_ready} ready, hits {pre_hits} made {pre_made}); kept for the slots showing them {} (~{} MB); depth twins {}; temporary buffers ~{} MB; arena blocks {blocks} ({} MB free; VRAM {v_blk} blks {} MB free, GTT {g_blk} blks {} MB free; {empty} empty, largest free range {} MB){heaps}{host_note}{pad}; CPU uploads {} ({} MB; host_image_copy {} / {} MB); copies of views not on 4 bytes: {} held ({} KB), {} made, {} written back{census}{report}", own_b >> 20, ar_b >> 20, ar_t_b >> 20, ar - ar_t, (ar_b - ar_t_b) >> 20, retired_b >> 20, self.res.img_pool.len(), self.res.img_pool.total_bytes() >> 20, self.res.kept_shown.len(), kept_b >> 20, self.desc.twins.len(), temps >> 20, free >> 20, v_free >> 20, g_free >> 20, largest >> 20, self.res.cpu_uploads.0, self.res.cpu_uploads.1 >> 20, self.res.host_image_copies.0, self.res.host_image_copies.1 >> 20, self.desc.exact.usage().0, self.desc.exact.usage().1 >> 10, self.desc.exact_copies, self.desc.exact_backs)
    }

    /// Gives the command pool's free list back once a second (`retire`).
    pub(crate) fn trim_pool(&mut self) {
        // Freed command buffers go to the pool's free list with their command-stream memory, which
        // RADV places in VRAM here and keeps at the largest size each buffer reached (probe
        // <scratch>/vram/probe/cbmem.c: 128 buffers of 20k fills hold 171 MB after vkFreeCommandBuffers,
        // 11 MB after vkTrimCommandPool). Not proven yet: which share of the VRAM no allocation of ours
        // names (2.8 GB after 211 world s in vram/m1, growing with the streaming) this is; a run with and
        // without the trim proves it (vram.md). Once a second: a buffer made fresh costs ~30 us against
        // 0.4 us recycled (cbcost.c), so only the buffers of the next second are made fresh. Every pool
        // call is on the renderer thread (the submission thread only submits), as the trim needs.
        if self.sync.pool_trimmed.elapsed() >= std::time::Duration::from_millis(1000) {
            self.sync.pool_trimmed = std::time::Instant::now();
            // Once a second in the latency trace: the pool's command buffers (made fresh, reused,
            // freed into the pool since the last line; recording, pending, kept, on the free list).
            let st = self.vk.ledger.take_stats();
            let (rec, pending) = self.vk.ledger.counts();
            let (spare, free) = self.vk.ledger.kept();
            crate::lat::ev_text("cbpool", &format!("fresh={} reused={} pooled={} rec={rec} pending={pending} spare={spare} poolfree={free}", st[0], st[1], st[2]));
            // With every buffer recycled (cbpool.rs) the free list holds only the overflow past
            // `cbpool::SPARE_ALL`; nothing there, nothing to trim.
            if free == 0 {
                return;
            }
            let t0 = crate::tick::Tick::now();
            umem::bindlog_line(format_args!("pool trim free={free}"));
            unsafe { self.d.dev.trim_command_pool(self.d.pool, vk::CommandPoolTrimFlags::empty()) };
            self.vk.ledger.trimmed();
            self.pf("retire: command pool trimmed (free list memory)", t0);
        }
    }
}

/// Cached physical GTT budget (50 ms TTL) matching [`VulkanBackend::cached_line_budget`] so
/// high-frequency `texture_place` / `over_line` checks avoid uncached `vkGetPhysicalDeviceMemoryProperties2`
/// ioctls (`#195`), with `heap_budget` capped by `VKB_GTT_BUDGET_GB` when set.
pub(crate) fn gtt_budget(tm: &crate::tmem::TitleMemory) -> umem::Budget {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static CACHE: std::sync::Mutex<BudgetCacheSlot> =
        std::sync::Mutex::new(BudgetCacheSlot { at: None, key: 0, budget: EMPTY_BUDGET });
    let cap = *CAP.get_or_init(|| crate::envc!("VKB_GTT_BUDGET_GB").ok().and_then(|v| v.parse::<f64>().ok()).map(|gb| (gb * (1u64 << 30) as f64) as u64));
    let mut g = cached_budget_for(tm, umem::Kind::GttCached, &CACHE);
    if let Some(c) = cap {
        g.heap_budget = g.heap_budget.min(c);
    }
    g
}

#[cfg(test)]
mod tests {
    use super::{
        apply_streaming_budget, arena_streamed_cap_bytes, compute_over_line, gtt_headroom,
        host_gtt_over, parse_mem_available_bytes, room_with_hysteresis, ROOM_HYSTERESIS,
    };

    const MIB: u64 = 1 << 20;

    #[test]
    fn budget_16gb_credits_arena_free_without_premature_spill() {
        let (ov, og) = compute_over_line(
            11_232 * MIB,
            14_256 * MIB,
            12_287 * MIB,
            31_980 * MIB,
            500 * MIB,
            2_405 * MIB,
        );
        assert!(ov < 0, "16 GB GPU with 2.4 GB arena free must remain under VRAM line (ov={ov})");
        assert!(og < 0, "GTT with ~20 GB headroom must remain under GTT line (og={og})");
    }

    #[test]
    fn multi_block_arena_free_is_not_clamped_to_single_block() {
        let single_block = compute_over_line(12_000 * MIB, 14_256 * MIB, 0, 31_980 * MIB, 1_536 * MIB, 256 * MIB).0;
        let multi_block = compute_over_line(12_000 * MIB, 14_256 * MIB, 0, 31_980 * MIB, 1_536 * MIB, 2_048 * MIB).0;
        assert_eq!(single_block - multi_block, ((2_048 - 256) * MIB) as i64);
        assert!(multi_block < 0);
    }

    #[test]
    fn hysteresis_prevents_retry_oscillation() {
        assert!(room_with_hysteresis(true, -1, -1, ROOM_HYSTERESIS));
        assert!(!room_with_hysteresis(true, 0, -1_000_000, ROOM_HYSTERESIS));
        assert!(!room_with_hysteresis(false, -(50 * MIB as i64), -1_000_000_000, ROOM_HYSTERESIS));
        assert!(!room_with_hysteresis(false, -ROOM_HYSTERESIS, -1_000_000_000, ROOM_HYSTERESIS));
        assert!(room_with_hysteresis(false, -ROOM_HYSTERESIS - 1, -ROOM_HYSTERESIS - 1, ROOM_HYSTERESIS));
    }

    #[test]
    fn small_vram_budget_does_not_saturate_line_to_zero() {
        let (ov, _) = compute_over_line(512 * MIB, 1_024 * MIB, 0, 16_384 * MIB, 256 * MIB, 0);
        assert!(ov < 0, "512 MiB used on 1024 MiB budget must remain under 768 MiB line (ov={ov})");
    }

    #[test]
    fn streaming_budget_caps_streamed_textures_not_total_vram() {
        let (phys_ov, _) = compute_over_line(6_900 * MIB, 14_256 * MIB, 0, 31_980 * MIB, 1_536 * MIB, 512 * MIB);
        assert!(phys_ov < 0);
        // 600 MiB of streamed textures under a 1024 MiB streaming budget must NOT trip eviction,
        // even though total VRAM (targets + umem + buffers) is 6.9 GiB.
        let (ov_under, _) =
            apply_streaming_budget(phys_ov, 14_256 * MIB, 600 * MIB, 1_024 * MIB);
        assert!(ov_under < 0, "streamed textures under 1024 MiB cap must stay under line (ov={ov_under})");
        // Exceeding 1024 MiB of streamed textures trips cleanly by the excess amount.
        let (ov_over, eff_budget) =
            apply_streaming_budget(phys_ov, 14_256 * MIB, 1_200 * MIB, 1_024 * MIB);
        assert_eq!(ov_over, (176 * MIB) as i64);
        assert_eq!(eff_budget, 1_024 * MIB);
    }

    #[test]
    fn gtt_headroom_caps_cleanly_on_16gb_ram_hosts() {
        // 8 GiB GTT budget must reserve 8 GiB / 6 (~1.33 GiB), not a fixed 2 GiB (25%).
        let (_, og) = compute_over_line(4_096 * MIB, 8_192 * MIB, 6_400 * MIB, 8_192 * MIB, 512 * MIB, 0);
        assert!(og < 0, "6.4 GiB used on 8 GiB GTT must stay under ~6.67 GiB line (og={og})");
        assert_eq!(arena_streamed_cap_bytes(14_256 * MIB), 2_048 * MIB);
        assert_eq!(arena_streamed_cap_bytes(6_144 * MIB), 1_024 * MIB);
        assert_eq!(arena_streamed_cap_bytes(2_048 * MIB), 512 * MIB);
    }

    #[test]
    fn high_vram_pressure_tightens_streamed_cap_and_host_ram_floor_zero_never_blocks() {
        assert!(!super::vram_high_pressure(10_000 * MIB, 14_400 * MIB));
        assert!(super::vram_high_pressure(13_742 * MIB, 14_426 * MIB));
        assert_eq!(super::arena_streamed_cap_bytes_for(14_426 * MIB, true, 512 * MIB), 1_792 * MIB);
        assert_eq!(super::arena_streamed_cap_bytes_for(14_426 * MIB, false, 512 * MIB), 2_048 * MIB);
    }

    /// INVARIANT (#150): host available RAM below floor + GTT headroom turns the GTT line
    /// positive (evict/refuse) so a 32 GiB host cannot be pushed into swap by streamed textures.
    #[test]
    fn host_ram_floor_clamps_gtt_line_below_floor_plus_headroom_150() {
        let budget = 15_520 * MIB;
        let headroom = gtt_headroom(budget);
        assert_eq!(headroom, 2_048 * MIB, "10% of 15520 MiB clamps to the 2 GiB floor (below budget/6)");
        // Healthy host: plenty of RAM above the floor, so the host side stays negative.
        assert!(host_gtt_over(budget, Some(16_384 * MIB), 1_024 * MIB) < 0);
        // Exactly floor + headroom available: on the line boundary (not yet over).
        assert_eq!(
            host_gtt_over(budget, Some(1_024 * MIB + headroom), 1_024 * MIB),
            0
        );
        // Below the floor: allowed host growth is zero, so the whole headroom is over.
        assert_eq!(
            host_gtt_over(budget, Some(512 * MIB), 1_024 * MIB),
            headroom as i64
        );
        assert_eq!(
            host_gtt_over(budget, Some(0), 1_024 * MIB),
            headroom as i64
        );
        // Disabled floor, no GTT budget, or an unavailable host probe never blocks.
        assert_eq!(host_gtt_over(budget, Some(0), 0), i64::MIN / 2);
        assert_eq!(host_gtt_over(0, Some(0), 1_024 * MIB), i64::MIN / 2);
        assert_eq!(host_gtt_over(budget, None, 1_024 * MIB), i64::MIN / 2);
    }

    #[test]
    fn meminfo_memavailable_parser_reads_bytes_150() {
        let text = "MemTotal: 32768000 kB\nMemFree: 100 kB\nMemAvailable: 1310720 kB\n";
        assert_eq!(parse_mem_available_bytes(text), Some(1_310_720 * 1024));
        assert_eq!(parse_mem_available_bytes("MemFree: 1 kB\n"), None);
        assert_eq!(parse_mem_available_bytes("MemAvailable: junk kB\n"), None);
    }

    /// INVARIANT (#272): the streamed-bytes cap is bounded by the physical line's heap, which is
    /// the heap streamed textures live in (the largest `DEVICE_LOCAL` heap), so an 8 GiB card
    /// behaves the same with and without resizable BAR; had the line stayed on `Kind::Vram`'s
    /// ~256 MiB BAR heap, every cap would clamp to it.
    #[test]
    fn streaming_cap_is_bounded_by_the_line_heap_not_the_bar_heap() {
        let bar = 256 * MIB;
        let vram = 8_192 * MIB;
        let phys_ov = -(64 * MIB as i64);
        // 1.5 GiB streamed under a 4 GiB cap, 8 GiB card: under the cap, the physical result.
        let (ov, eff) = super::apply_streaming_budget(phys_ov, vram, 1_536 * MIB, 4_096 * MIB);
        assert_eq!(
            (ov, eff),
            (phys_ov, vram),
            "under the cap: the physical result, untouched"
        );
        // Over the cap: the cap and its own budget.
        let (ov, eff) = super::apply_streaming_budget(phys_ov, vram, 4_608 * MIB, 4_096 * MIB);
        assert_eq!((ov, eff), ((512 * MIB) as i64, 4_096 * MIB));
        // A cap larger than the heap is bounded by the heap; no cap leaves the physical result.
        assert_eq!(
            super::apply_streaming_budget(phys_ov, vram, 9_216 * MIB, 16_384 * MIB),
            ((1_024 * MIB) as i64, vram)
        );
        assert_eq!(
            super::apply_streaming_budget(phys_ov, vram, 9_216 * MIB, 0),
            (phys_ov, vram)
        );
        // Evidence for the invariant: against the BAR heap (the old line on a non-ReBAR card) the
        // same 1.5 GiB would be 1.25 GiB over.
        let (ov_bar, _) = super::apply_streaming_budget(phys_ov, bar, 1_536 * MIB, 4_096 * MIB);
        assert_eq!(ov_bar, (1_280 * MIB) as i64);
    }

    #[test]
    fn the_safety_floor_is_512_mib_under_the_budget_and_absent_budget_never_blocks() {
        assert!(super::has_safety_floor(7_000 * MIB, 8_000 * MIB));
        assert!(!super::has_safety_floor(7_700 * MIB, 8_000 * MIB));
        assert!(
            !super::has_safety_floor(7_488 * MIB, 8_000 * MIB),
            "exactly 512 MiB under is no floor"
        );
        assert!(
            super::has_safety_floor(u64::MAX, 0),
            "a heap with no budget never blocks"
        );
        assert!(
            !super::has_safety_floor(u64::MAX, 8_000 * MIB),
            "saturating, no overflow"
        );
    }

    /// INVARIANT (#272): the `auto` pool floor lifts the idle soft cap on small cards, never lowers
    /// it, never applies under pressure, and leaves cards of 12 GiB and up on the legacy value.
    #[test]
    fn auto_pool_floor_lifts_small_card_soft_cap_only() {
        use crate::streambudget::{resolve, Setting, VramInfo};
        let cap = |gib: u64, hp: bool, ext: bool| {
            let v = gib * 1024 * MIB;
            let info = VramInfo { heap_size: v, heap_budget: v, budget_ext: ext };
            let floor = resolve(Setting::Auto, info).pool_floor_bytes;
            (super::arena_streamed_cap_bytes_for(v, hp, floor), super::arena_streamed_cap_bytes(v))
        };
        for ext in [true, false] {
            // (auto, legacy) soft cap in MiB per tier.
            let mib = |(a, l): (u64, u64)| (a / MIB, l / MIB);
            assert_eq!(mib(cap(4, false, ext)), (1_800, 682));
            assert_eq!(mib(cap(6, false, ext)), (1_800, 1_024));
            assert_eq!(mib(cap(8, false, ext)), (2_048, 1_365));
            assert_eq!(mib(cap(12, false, ext)), (2_048, 2_048));
            assert_eq!(mib(cap(16, false, ext)), (2_048, 2_048));
            // Under pressure the floor is ignored: the tightened legacy cap still evicts.
            for g in [4, 6, 8, 12, 16] {
                let v = g * 1024 * MIB;
                assert_eq!(cap(g, true, ext).0, (v / 8).clamp(512 * MIB, 1_792 * MIB), "{g} GiB under pressure");
            }
        }
        // Explicit setting: floor stays at today's 512 MiB, so the cap is exactly the legacy one.
        let r = resolve(Setting::Mb(1024), VramInfo { heap_size: 4_096 * MIB, heap_budget: 4_096 * MIB, budget_ext: true });
        assert_eq!(super::arena_streamed_cap_bytes_for(4_096 * MIB, false, r.pool_floor_bytes), super::arena_streamed_cap_bytes(4_096 * MIB));
    }

    #[test]
    fn placed_target_overlap_census_detects_clusters_and_aliasable_bytes_503() {
        let c = super::census_placed_target_overlaps(vec![
            // Cluster 1: two overlapping targets at same base VA (64 MiB + 32 MiB -> 32 MiB aliasable).
            (0x8000_0000, 0x8400_0000, 1, 64 * MIB),
            (0x8000_0000, 0x8200_0000, 2, 32 * MIB),
            // Disjoint adjacent target [0x8400_0000, 0x8600_0000) -> NOT overlapping.
            (0x8400_0000, 0x8600_0000, 3, 32 * MIB),
            // Cluster 2: staggered chain (16 + 24 + 16 = 56 MiB -> 32 MiB aliasable).
            (0x9000_0000, 0x9100_0000, 4, 16 * MIB),
            (0x9080_0000, 0x9200_0000, 5, 24 * MIB),
            (0x9180_0000, 0x9280_0000, 6, 16 * MIB),
            // Zero/empty intervals ignored.
            (0, 16 * MIB, 7, 16 * MIB),
            (0xA000_0000, 0xA000_0000, 8, 8 * MIB),
        ]);
        assert_eq!(c.total_count, 6);
        assert_eq!(c.total_bytes, 184 * MIB);
        assert_eq!(c.overlap_count, 5);
        assert_eq!(c.overlap_bytes, 152 * MIB);
        assert_eq!(c.aliasable_bytes, 64 * MIB);
    }

    #[test]
    fn idle_target_census_distinguishes_active_named_and_unnamed_stale_targets_503() {
        let items = [
            (32 * MIB, 950, false), // active (idle 50 < 600)
            (16 * MIB, 400, true),  // idle 600, still named in a descriptor slot
            (48 * MIB, 100, false), // idle 900, unnamed (stale)
            (8 * MIB, 1100, false), // future/saturating safe
        ];
        let c = super::census_idle_targets(1000, super::IDLE_TARGET_FRAMES, items.into_iter());
        assert_eq!(c.idle_count, 2);
        assert_eq!(c.idle_bytes, 64 * MIB);
        assert_eq!(c.idle_unnamed_count, 1);
        assert_eq!(c.idle_unnamed_bytes, 48 * MIB);
    }

    #[test]
    fn pressure_window_tracks_high_pressure_toggles_and_cap_transitions_503() {
        let mut pw = super::PressureWindowStats::default();
        pw.record(false, 1_800 * MIB);
        pw.record(true, 768 * MIB);
        pw.record(true, 768 * MIB);
        pw.record(false, 1_800 * MIB);
        let w1 = pw.take_window();
        assert_eq!(w1.hp_toggles, 2);
        assert_eq!(w1.hp_frames, 2);
        assert_eq!(w1.samples, 4);
        assert_eq!(w1.cap_transitions, 2);
        assert_eq!(w1.cap_min, 768 * MIB);
        assert_eq!(w1.cap_max, 1_800 * MIB);
        // Boundary flip across windows still counts because `last_*` is preserved.
        pw.record(true, 768 * MIB);
        let w2 = pw.take_window();
        assert_eq!(w2.hp_toggles, 1);
        assert_eq!(w2.hp_frames, 1);
        assert_eq!(w2.cap_transitions, 1);
        assert_eq!(w2.cap_min, 768 * MIB);
        assert_eq!(w2.cap_max, 768 * MIB);
    }

    #[test]
    fn smooth_streamed_cap_is_monotonic_with_no_cliff_and_hysteresis_prevents_oscillation_503() {
        for (budget_mib, pool_floor_mib) in [(6_144u64, 1_800u64), (8_192, 2_048), (14_400, 2_048)] {
            let budget = budget_mib * MIB;
            let floor = pool_floor_mib * MIB;
            let mut prev = super::arena_streamed_cap_bytes_smooth(0, budget, floor);
            assert_eq!(prev, super::arena_streamed_cap_bytes_for(budget, false, floor));
            for pct in 1..=100u64 {
                let used = budget * pct / 100;
                let cur = super::arena_streamed_cap_bytes_smooth(used, budget, floor);
                assert!(
                    cur <= prev,
                    "smooth cap must be monotonic non-increasing at {pct}% on {budget_mib} MiB: {cur} > {prev}"
                );
                assert!(
                    prev - cur <= 256 * MIB,
                    "smooth cap jump > 256 MiB at {pct}% on {budget_mib} MiB: {} -> {} MiB",
                    prev / MIB,
                    cur / MIB
                );
                prev = cur;
            }
            assert_eq!(prev, super::arena_streamed_cap_bytes_for(budget, true, floor));
        }
        // Proportional headroom: 6 GiB card at 75% (4,608 / 6,144 MiB, 1,536 MiB free) is NOT high pressure.
        assert!(!super::vram_high_pressure(4_608 * MIB, 6_144 * MIB));
        assert!(super::vram_high_pressure(5_400 * MIB, 6_144 * MIB));
        // Hysteresis: once high at 86%, staying at 82% remains high; dropping to 78% with >= hp_hr+256 MiB exits.
        let b8 = 8_192 * MIB;
        assert!(super::vram_high_pressure_with_hysteresis(false, b8 * 86 / 100, b8));
        assert!(super::vram_high_pressure_with_hysteresis(true, b8 * 82 / 100, b8));
        assert!(!super::vram_high_pressure_with_hysteresis(true, b8 * 78 / 100, b8));
    }
}

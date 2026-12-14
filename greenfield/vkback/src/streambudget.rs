//! Tier-aware `streaming_budget_mb = auto` policy (#272): what the setting means for a card of a
//! given size, as a pure function of the setting and the device's VRAM heap, so every tier is
//! testable offline (including the heap layouts of ReBAR, non-ReBAR and UMA devices, built as
//! `vk::PhysicalDeviceMemoryProperties` and read through the same `umem::gpusel` code the live
//! device uses).
//!
//! Ownership / dataflow:
//! - `config_overlay` stores the setting as one `u32` (`0` = `auto`, else MiB) and uses [`parse_mb`]
//!   for the text form, so `auto`, `AUTO` and `0` are the same setting.
//! - `residency` builds a [`VramInfo`] from the cached `umem::Memory::local_heap_budget` (the
//!   largest `DEVICE_LOCAL` heap, `umem::gpusel::largest_device_local_heap`, with its
//!   `VK_EXT_memory_budget` budget when present) and calls [`resolve`] in `over_line` (the cap on
//!   streamed texture bytes) and in `let_go_idle` (the pool floor of the idle soft cap); the first
//!   resolution (and each setting change) writes one `vk.log` line, [`report_line`].
//!
//! Which heap (INVARIANT, #272): the largest `DEVICE_LOCAL` heap, the rule `umem::gpusel` already
//! uses for `vram_limit` and the GPU report. Not `umem::Kind::Vram`'s heap: that is the first
//! `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` type, which without resizable BAR (RADV, the NVIDIA
//! driver) sits on a separate ~256 MiB BAR heap, so `auto` would tier every non-ReBAR card as a
//! 256 MiB card. Streamed textures are arena images in the first plain `DEVICE_LOCAL` type
//! (`Dev::find_mem`), i.e. in that large heap, so both the floor and the no-extension cap are sized
//! from it, and `residency::apply_streaming_budget` bounds the cap by it too. The physical line
//! (`compute_over_line`), `vram_high_pressure` and `vram_has_safety_floor` read that same heap's
//! budget and `VK_EXT_memory_budget` usage (`umem::Memory::physical_line_budget`, INVARIANT
//! (#272)), so the pressure signals guard the heap the budget was sized from; before this they read
//! `Kind::Vram`'s heap, which on a non-ReBAR card is the BAR heap (`docs/wiki/unknowns.md`
//! `U32`). Only a device with no device-local heap falls back to `Kind::Vram`'s heap (and
//! `auto` to the legacy behaviour). On a UMA / integrated device the largest
//! device-local heap is the carve-out or shared system RAM; the floor never exceeds
//! [`SOFT_CAP_CEILING`] and from [`HIGH_TIER_LIMIT`] up `auto` equals the legacy behaviour, so a
//! large shared heap cannot produce an absurd floor or cap.
//! - Called from `vkback-live` (present sweep) and the descriptor shards (`over_line`); the
//!   functions here are pure and take no locks.
//!
//! What `auto` does, by tier (`V` = the largest `DEVICE_LOCAL` heap's `heap_budget` with the
//! extension, its `heap_size` without it):
//! - **Pool floor** (lower bound of the idle streamed-texture soft cap, `residency::
//!   arena_streamed_cap_bytes_for`): `min(1800 MiB, V/2)` below `6200 MiB`, `min(2048 MiB, V/2)`
//!   at or above, never below today's `512 MiB`. `2048 MiB` is today's soft-cap ceiling, so the
//!   floor is continuous with the legacy `V/6` rule and at `V >= 12 GiB` it changes nothing.
//! - **Cap on streamed bytes** (`apply_streaming_budget`): none with `VK_EXT_memory_budget` (the
//!   physical line in `compute_over_line` already follows real usage). Without the extension
//!   `heap_usage` is a placeholder `0`, so that line can never trip; below `12 GiB` the cap is
//!   then the physical line minus the render-target reserve, so streaming cannot oversubscribe a
//!   card whose usage is invisible. Never below the pool floor.
//! - An explicit `N` MiB keeps its exact old meaning: cap `N`, floor `512 MiB`.
//!
//! The MiniXS margin (`budget/32` below 7 GiB, `budget/16` above, `160 MiB` minimum) is not
//! ported: `compute_over_line`'s headroom (`clamp(V/8, 1.5 GiB, V/4)`) is at least that at every
//! tier, so a second margin would only tighten the existing line (AGENTS.md rule 8).

/// One mebibyte.
pub const MIB: u64 = 1 << 20;
/// Largest explicit setting, in MiB (the existing clamp).
pub const MAX_EXPLICIT_MB: u32 = 16384;
/// Today's lower clamp of the idle streamed soft cap; no setting goes below it.
pub const LEGACY_POOL_FLOOR: u64 = 512 * MIB;
/// Today's upper clamp of the idle streamed soft cap; the `auto` floor never exceeds it.
pub const SOFT_CAP_CEILING: u64 = 2048 * MIB;
/// Below this VRAM the small-card pool floor applies (6 GB laptop-class cards report < 6200 MiB).
pub const SMALL_TIER_LIMIT: u64 = 6200 * MIB;
/// Pool floor below [`SMALL_TIER_LIMIT`].
pub const SMALL_TIER_FLOOR: u64 = 1800 * MIB;
/// From this VRAM up `auto` never adds a cap (the reference-card behaviour stays exactly as is).
pub const HIGH_TIER_LIMIT: u64 = 12 * 1024 * MIB;

/// The user's `streaming_budget_mb`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setting {
    /// Derive the budget and pool floor from the device.
    Auto,
    /// Exactly this many MiB (`1..=16384`), as before.
    Mb(u32),
}

impl Setting {
    /// The stored `u32` (`0` = auto) as a setting; values above [`MAX_EXPLICIT_MB`] clamp to it.
    #[inline]
    pub fn from_mb(mb: u32) -> Self {
        if mb == 0 {
            Setting::Auto
        } else {
            Setting::Mb(mb.min(MAX_EXPLICIT_MB))
        }
    }
}

/// Parses the text form of the setting into the stored `u32` (`0` = auto): `auto` (any case) or
/// a number of MiB clamped to [`MAX_EXPLICIT_MB`]; anything else is `None` (key left unchanged).
pub fn parse_mb(v: &str) -> Option<u32> {
    let v = v.trim();
    if v.eq_ignore_ascii_case("auto") {
        Some(0)
    } else {
        v.parse::<u32>().ok().map(|mb| mb.min(MAX_EXPLICIT_MB))
    }
}

/// The device's largest `DEVICE_LOCAL` heap as the policy sees it (built from the `umem::Budget`
/// of `umem::Memory::local_heap_budget`; constructible in tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramInfo {
    /// `VkMemoryHeap::size` of the largest device-local heap.
    pub heap_size: u64,
    /// `VK_EXT_memory_budget` budget, or `heap_size` when the extension is absent.
    pub heap_budget: u64,
    /// Whether `heap_budget` (and the usage next to it) came from `VK_EXT_memory_budget`.
    pub budget_ext: bool,
}

impl From<umem::Budget> for VramInfo {
    fn from(b: umem::Budget) -> Self {
        VramInfo {
            heap_size: b.heap_size,
            heap_budget: b.heap_budget,
            budget_ext: b.budget_ext,
        }
    }
}

impl VramInfo {
    /// The VRAM the process may really use: the budget with the extension (it can be below the
    /// heap size), the heap size without it. `0` when the device reported nothing.
    pub fn effective(&self) -> u64 {
        let size = self.heap_size;
        let budget = self.heap_budget;
        match (self.budget_ext, size, budget) {
            (true, 0, b) => b,
            (true, s, 0) => s,
            (true, s, b) => s.min(b),
            (false, 0, b) => b,
            (false, s, _) => s,
        }
    }
}

/// What the setting resolves to on this device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// Cap on streamed (non-target) texture bytes; `0` = no cap beyond the physical line.
    pub cap_bytes: u64,
    /// Lower bound of the idle streamed-texture soft cap, bytes (at least [`LEGACY_POOL_FLOOR`]).
    pub pool_floor_bytes: u64,
}

/// Headroom kept under the VRAM budget by the physical line (`compute_over_line`).
#[inline]
pub(crate) fn vram_headroom(vram_budget: u64) -> u64 {
    (vram_budget / 8).max(1536 * MIB).min(vram_budget / 4)
}

/// Render-target / RT reserve credited against the physical line (`compute_over_line`).
#[inline]
pub(crate) fn rt_reserve(vram_budget: u64) -> u64 {
    (vram_budget / 10).min(1536 * MIB)
}

/// The `auto` pool floor for `v` bytes of VRAM (see the module docs).
pub fn auto_pool_floor(v: u64) -> u64 {
    let tier = if v < SMALL_TIER_LIMIT {
        SMALL_TIER_FLOOR
    } else {
        SOFT_CAP_CEILING
    };
    tier.min(v / 2).max(LEGACY_POOL_FLOOR)
}

/// The `auto` tier `v` bytes of VRAM fall in: `none` (device reported nothing), `small` (below
/// [`SMALL_TIER_LIMIT`]), `mid` (below [`HIGH_TIER_LIMIT`]), `high`. For the `vk.log` line.
pub fn tier_name(v: u64) -> &'static str {
    match v {
        0 => "none",
        v if v < SMALL_TIER_LIMIT => "small",
        v if v < HIGH_TIER_LIMIT => "mid",
        _ => "high",
    }
}

/// The one `vk.log` line saying what the setting resolved to (review r272 #7): the setting, the
/// heap it was resolved from (index, size, budget, whether `VK_EXT_memory_budget` gave the budget),
/// the tier, the pool floor and the cap, and the size of the physical line's heap
/// (`Memory::physical_line_budget`; INVARIANT (#272): the same heap as the resolved one on every
/// card with a device-local heap, so a live run can check that the two agree), so a live run can
/// attribute residency behaviour to the resolution.
pub fn report_line(
    setting: Setting,
    heap: Option<u32>,
    vram: VramInfo,
    line_heap_size: u64,
    r: Resolved,
) -> String {
    let what = match setting {
        Setting::Auto => format!("auto, tier {}", tier_name(vram.effective())),
        Setting::Mb(mb) => format!("explicit {mb} MiB"),
    };
    let heap = heap.map_or_else(|| "none".to_owned(), |h| h.to_string());
    let cap = match r.cap_bytes {
        0 => "none".to_owned(),
        c => format!("{} MiB", c / MIB),
    };
    format!(
        "vkback streaming budget: {what}; floor {} MiB, cap {cap}; from device-local heap {heap} ({} MiB, budget {} MiB, VK_EXT_memory_budget {}); physical-line heap {} MiB",
        r.pool_floor_bytes / MIB,
        vram.heap_size / MIB,
        vram.effective() / MIB,
        if vram.budget_ext { "yes" } else { "no" },
        line_heap_size / MIB,
    )
}

/// Resolves `setting` for `vram`. Pure.
///
/// INVARIANT (#272): an explicit setting resolves exactly as before this module existed (cap `N`
/// MiB, floor `512 MiB`), and `auto` at `V >= 12 GiB` with the extension resolves to no cap and a
/// floor that never raises the legacy soft cap, so the reference card is unchanged.
pub fn resolve(setting: Setting, vram: VramInfo) -> Resolved {
    match setting {
        Setting::Mb(mb) => Resolved {
            cap_bytes: u64::from(mb.min(MAX_EXPLICIT_MB)) * MIB,
            pool_floor_bytes: LEGACY_POOL_FLOOR,
        },
        Setting::Auto => {
            let v = vram.effective();
            if v == 0 {
                return Resolved {
                    cap_bytes: 0,
                    pool_floor_bytes: LEGACY_POOL_FLOOR,
                };
            }
            let floor = auto_pool_floor(v);
            let cap_bytes = if vram.budget_ext || v >= HIGH_TIER_LIMIT {
                0
            } else {
                v.saturating_sub(vram_headroom(v))
                    .saturating_sub(rt_reserve(v))
                    .max(floor)
            };
            Resolved {
                cap_bytes,
                pool_floor_bytes: floor,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * MIB;
    const TIERS_GIB: [u64; 5] = [4, 6, 8, 12, 16];

    fn ext(v: u64) -> VramInfo {
        VramInfo {
            heap_size: v,
            heap_budget: v,
            budget_ext: true,
        }
    }
    fn noext(v: u64) -> VramInfo {
        VramInfo {
            heap_size: v,
            heap_budget: v,
            budget_ext: false,
        }
    }

    #[test]
    fn parse_auto_and_numeric_forms() {
        assert_eq!(parse_mb("auto"), Some(0));
        assert_eq!(parse_mb("AUTO"), Some(0));
        assert_eq!(parse_mb(" Auto "), Some(0));
        assert_eq!(parse_mb("0"), Some(0));
        assert_eq!(parse_mb("1024"), Some(1024));
        assert_eq!(parse_mb("99999"), Some(MAX_EXPLICIT_MB));
        assert_eq!(parse_mb("-1"), None);
        assert_eq!(parse_mb("1.5"), None);
        assert_eq!(parse_mb(""), None);
        assert_eq!(parse_mb("max"), None);
    }

    #[test]
    fn setting_zero_is_auto_and_explicit_clamps() {
        assert_eq!(Setting::from_mb(0), Setting::Auto);
        assert_eq!(Setting::from_mb(2048), Setting::Mb(2048));
        assert_eq!(Setting::from_mb(u32::MAX), Setting::Mb(MAX_EXPLICIT_MB));
    }

    #[test]
    fn explicit_value_ignores_the_device_exactly_as_before() {
        for g in [2, 4, 6, 8, 12, 16, 24] {
            for info in [ext(g * GIB), noext(g * GIB)] {
                let r = resolve(Setting::Mb(1024), info);
                assert_eq!(
                    r,
                    Resolved {
                        cap_bytes: 1024 * MIB,
                        pool_floor_bytes: 512 * MIB
                    }
                );
            }
        }
        // Explicit beats auto: the same device resolves differently once a number is given.
        assert_ne!(
            resolve(Setting::Mb(512), noext(6 * GIB)),
            resolve(Setting::Auto, noext(6 * GIB))
        );
    }

    #[test]
    fn auto_pool_floor_per_tier() {
        let floors: Vec<u64> = TIERS_GIB
            .iter()
            .map(|g| resolve(Setting::Auto, ext(g * GIB)).pool_floor_bytes / MIB)
            .collect();
        // 4 GiB and 6 GiB (< 6200 MiB) use the small-card floor; 8 GiB and up the soft-cap ceiling.
        assert_eq!(floors, vec![1800, 1800, 2048, 2048, 2048]);
        // The 6200 MiB boundary itself.
        assert_eq!(auto_pool_floor(6199 * MIB) / MIB, 1800);
        assert_eq!(auto_pool_floor(6200 * MIB) / MIB, 2048);
        // A 2 GiB card never claims more than half its VRAM, and never drops below today's floor.
        assert_eq!(auto_pool_floor(2 * GIB), 1024 * MIB);
        assert_eq!(auto_pool_floor(GIB / 2), LEGACY_POOL_FLOOR);
    }

    #[test]
    fn auto_floor_and_cap_are_monotone_in_vram() {
        let mut prev_floor = 0;
        let mut prev_cap_noext = 0;
        let mut v = 2 * GIB;
        while v < HIGH_TIER_LIMIT {
            let f = resolve(Setting::Auto, ext(v)).pool_floor_bytes;
            assert!(f >= prev_floor, "floor dropped at {} MiB", v / MIB);
            prev_floor = f;
            let c = resolve(Setting::Auto, noext(v)).cap_bytes;
            assert!(
                c >= prev_cap_noext,
                "no-extension cap dropped at {} MiB",
                v / MIB
            );
            prev_cap_noext = c;
            v += 64 * MIB;
        }
    }

    #[test]
    fn auto_with_extension_adds_no_cap_at_any_tier() {
        for g in TIERS_GIB {
            assert_eq!(resolve(Setting::Auto, ext(g * GIB)).cap_bytes, 0, "{g} GiB");
        }
    }

    #[test]
    fn auto_without_extension_caps_below_the_high_tier_only() {
        for g in [4u64, 6, 8] {
            let v = g * GIB;
            let r = resolve(Setting::Auto, noext(v));
            let line = v - vram_headroom(v) - rt_reserve(v);
            assert_eq!(r.cap_bytes, line, "{g} GiB");
            assert!(r.cap_bytes < v, "cap must leave room under the heap");
            assert!(
                r.cap_bytes >= r.pool_floor_bytes,
                "cap never below the floor"
            );
        }
        assert_eq!(resolve(Setting::Auto, noext(12 * GIB)).cap_bytes, 0);
        assert_eq!(resolve(Setting::Auto, noext(16 * GIB)).cap_bytes, 0);
    }

    #[test]
    fn auto_cap_never_below_floor_even_on_tiny_heaps() {
        for v in [GIB, 2 * GIB, 3 * GIB] {
            let r = resolve(Setting::Auto, noext(v));
            assert!(r.cap_bytes >= r.pool_floor_bytes, "{} MiB", v / MIB);
            assert!(r.pool_floor_bytes >= LEGACY_POOL_FLOOR);
        }
    }

    #[test]
    fn reference_card_is_unchanged_by_auto() {
        // 16 GiB with the extension (budget below size): no cap; the floor never lifts the legacy
        // soft cap (`clamp(V/6, 512, 2048)`), which is already at the ceiling there.
        let info = VramInfo {
            heap_size: 16 * GIB,
            heap_budget: 14_256 * MIB,
            budget_ext: true,
        };
        let r = resolve(Setting::Auto, info);
        assert_eq!(r.cap_bytes, 0);
        for v in [12 * GIB, 14_256 * MIB, 16 * GIB] {
            let legacy = (v / 6).clamp(512 * MIB, 2048 * MIB);
            assert_eq!(legacy.max(auto_pool_floor(v)), legacy, "{} MiB", v / MIB);
        }
    }

    #[test]
    fn effective_prefers_the_budget_only_with_the_extension() {
        let shrunk = VramInfo {
            heap_size: 8 * GIB,
            heap_budget: 6 * GIB,
            budget_ext: true,
        };
        assert_eq!(shrunk.effective(), 6 * GIB);
        // Without the extension the placeholder budget is the size; the size wins.
        let plain = VramInfo {
            heap_size: 8 * GIB,
            heap_budget: 6 * GIB,
            budget_ext: false,
        };
        assert_eq!(plain.effective(), 8 * GIB);
        assert_eq!(
            VramInfo {
                heap_size: 0,
                heap_budget: 0,
                budget_ext: true
            }
            .effective(),
            0
        );
        assert_eq!(
            VramInfo {
                heap_size: 0,
                heap_budget: 4 * GIB,
                budget_ext: true
            }
            .effective(),
            4 * GIB
        );
        assert_eq!(
            VramInfo {
                heap_size: 4 * GIB,
                heap_budget: 0,
                budget_ext: true
            }
            .effective(),
            4 * GIB
        );
    }

    #[test]
    fn a_budget_shrunk_by_other_apps_lowers_the_tier() {
        // 16 GiB card, other processes leave 5 GiB: the extension makes it a small-card tier.
        let r = resolve(
            Setting::Auto,
            VramInfo {
                heap_size: 16 * GIB,
                heap_budget: 5 * GIB,
                budget_ext: true,
            },
        );
        assert_eq!(r.pool_floor_bytes, SMALL_TIER_FLOOR);
    }

    /// Injected heap layouts (#272, review r272 #3): built as `vk::PhysicalDeviceMemoryProperties`
    /// and read through `umem::gpusel::local_heap_budget`, the same code `Memory::local_heap_budget`
    /// runs on the live device.
    mod layouts {
        use super::super::*;
        use ash::vk;

        const GIB: u64 = 1024 * MIB;
        const HOST: u64 = 32 * GIB;
        const BAR: u64 = 256 * MIB;
        const DL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        const HV: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        const HC: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
        const CA: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_CACHED;
        const NONE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::empty();

        /// `heaps`: (size, device-local); `types`: (flags, heap index).
        fn props(
            heaps: &[(u64, bool)],
            types: &[(vk::MemoryPropertyFlags, u32)],
        ) -> vk::PhysicalDeviceMemoryProperties {
            let mut mp = vk::PhysicalDeviceMemoryProperties {
                memory_heap_count: heaps.len() as u32,
                memory_type_count: types.len() as u32,
                ..Default::default()
            };
            for (i, &(size, local)) in heaps.iter().enumerate() {
                mp.memory_heaps[i] = vk::MemoryHeap {
                    size,
                    flags: if local {
                        vk::MemoryHeapFlags::DEVICE_LOCAL
                    } else {
                        vk::MemoryHeapFlags::empty()
                    },
                };
            }
            for (i, &(property_flags, heap_index)) in types.iter().enumerate() {
                mp.memory_types[i] = vk::MemoryType {
                    property_flags,
                    heap_index,
                };
            }
            mp
        }

        /// One resizable-BAR heap: all of VRAM is device-local and host-visible.
        fn rebar(v: u64) -> vk::PhysicalDeviceMemoryProperties {
            props(
                &[(v, true), (HOST, false)],
                &[(DL, 0), (HV | HC, 1), (DL | HV | HC, 0), (HV | HC | CA, 1)],
            )
        }
        /// RADV without resizable BAR: VRAM heap 0, GTT heap 1, the 256 MiB CPU-visible heap 2.
        fn amd_no_rebar(v: u64) -> vk::PhysicalDeviceMemoryProperties {
            props(
                &[(v, true), (HOST, false), (BAR, true)],
                &[(DL, 0), (HV | HC, 1), (DL | HV | HC, 2), (HV | HC | CA, 1)],
            )
        }
        /// The NVIDIA driver without resizable BAR: a typeless host type first, the BAR heap last.
        fn nvidia_no_rebar(v: u64) -> vk::PhysicalDeviceMemoryProperties {
            props(
                &[(v, true), (HOST, false), (BAR, true)],
                &[
                    (NONE, 1),
                    (DL, 0),
                    (DL, 0),
                    (HV | HC, 1),
                    (HV | HC | CA, 1),
                    (DL | HV | HC, 2),
                ],
            )
        }
        /// Integrated / UMA: one device-local heap that is (part of) system RAM.
        fn uma(v: u64) -> vk::PhysicalDeviceMemoryProperties {
            props(&[(v, true)], &[(DL | HV | HC | CA, 0), (DL | HV | HC, 0)])
        }

        /// `VK_EXT_memory_budget` output: each heap's budget is `pct`% of its size, usage 1/8.
        fn budget(
            mp: &vk::PhysicalDeviceMemoryProperties,
            pct: u64,
        ) -> vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'static> {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            for h in 0..mp.memory_heap_count as usize {
                b.heap_budget[h] = mp.memory_heaps[h].size / 100 * pct;
                b.heap_usage[h] = mp.memory_heaps[h].size / 8;
            }
            b
        }

        /// What `auto` resolves to on this layout, and the heap it read.
        fn auto(mp: &vk::PhysicalDeviceMemoryProperties, ext: bool) -> (Option<u32>, Resolved) {
            let bud = budget(mp, 94);
            match umem::gpusel::local_heap_budget(mp, ext.then_some(&bud)) {
                Some((h, b)) => (Some(h), resolve(Setting::Auto, b.into())),
                None => (
                    None,
                    resolve(
                        Setting::Auto,
                        VramInfo {
                            heap_size: 0,
                            heap_budget: 0,
                            budget_ext: ext,
                        },
                    ),
                ),
            }
        }

        /// The heap `umem` `Kind::Vram` reads (`device.rs`: the first `DEVICE_LOCAL | HOST_VISIBLE |
        /// HOST_COHERENT` type without `HOST_CACHED`, `umem::gpusel::vram_kind_type`): what `auto`
        /// tiered from, and the physical line read, before `#272`'s review fixes.
        fn kind_vram_heap(mp: &vk::PhysicalDeviceMemoryProperties) -> u32 {
            let t = umem::gpusel::vram_kind_type(mp).expect("a DEVICE_LOCAL | HOST_VISIBLE type");
            mp.memory_types[t as usize].heap_index
        }

        /// What `Memory::physical_line_budget` returns live on this layout: the budget the physical
        /// line, `vram_high_pressure` and `vram_has_safety_floor` read.
        fn line(
            mp: &vk::PhysicalDeviceMemoryProperties,
            bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
        ) -> umem::Budget {
            umem::gpusel::physical_line_budget(
                mp,
                bud,
                umem::gpusel::vram_kind_type(mp)
                    .map_or(0, |t| mp.memory_types[t as usize].heap_index),
            )
        }

        /// What the physical line read before: `Kind::Vram`'s heap.
        fn old_line(
            mp: &vk::PhysicalDeviceMemoryProperties,
            bud: Option<&vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>,
        ) -> umem::Budget {
            umem::gpusel::heap_budget_of(mp, bud, kind_vram_heap(mp))
        }

        /// `(over_vram, high_pressure, has_safety_floor)` the pressure signals give for `b`, with
        /// no render targets and no arena holes (so `ov` is the line against usage alone).
        fn signals(b: umem::Budget) -> (i64, bool, bool) {
            (
                crate::residency::compute_over_line(b.heap_usage, b.heap_budget, 0, 0, 0, 0).0,
                crate::residency::vram_high_pressure(b.heap_usage, b.heap_budget),
                crate::residency::has_safety_floor(b.heap_usage, b.heap_budget),
            )
        }

        #[test]
        fn auto_resolves_identically_on_rebar_and_non_rebar_cards_of_the_same_vram() {
            for g in [4u64, 6, 8, 12, 16] {
                let v = g * GIB;
                for ext in [true, false] {
                    let (h_rebar, r_rebar) = auto(&rebar(v), ext);
                    let (h_amd, r_amd) = auto(&amd_no_rebar(v), ext);
                    let (h_nv, r_nv) = auto(&nvidia_no_rebar(v), ext);
                    assert_eq!(
                        (h_rebar, h_amd, h_nv),
                        (Some(0), Some(0), Some(0)),
                        "{g} GiB ext={ext}: the VRAM heap"
                    );
                    assert_eq!(r_amd, r_rebar, "{g} GiB ext={ext}: AMD without ReBAR");
                    assert_eq!(r_nv, r_rebar, "{g} GiB ext={ext}: NVIDIA without ReBAR");
                }
            }
            // The tiers #272 targets really lift on a non-ReBAR card: 1800 MiB at 4/6 GiB, 2048 MiB at 8.
            let floors: Vec<u64> = [4u64, 6, 8]
                .iter()
                .map(|g| auto(&amd_no_rebar(g * GIB), true).1.pool_floor_bytes / MIB)
                .collect();
            assert_eq!(floors, vec![1800, 1800, 2048]);
        }

        #[test]
        fn the_bar_heap_kind_vram_reads_would_mis_tier_a_non_rebar_card() {
            // Regression evidence for review r272 #3: tiering from `Kind::Vram`'s heap (the old
            // input) sees 256 MiB on a non-ReBAR 8 GiB card: legacy floor, and a cap clamped to it.
            for mp in [amd_no_rebar(8 * GIB), nvidia_no_rebar(8 * GIB)] {
                let h = kind_vram_heap(&mp);
                assert_eq!(mp.memory_heaps[h as usize].size, BAR);
                let bar = umem::gpusel::heap_budget_of(&mp, None, h);
                let old = resolve(Setting::Auto, bar.into());
                assert_eq!(old.pool_floor_bytes, LEGACY_POOL_FLOOR);
                let new = auto(&mp, false).1;
                assert_eq!(new.pool_floor_bytes, 2048 * MIB);
                assert!(
                    new.cap_bytes > BAR,
                    "the no-extension cap is sized from VRAM, not the BAR heap"
                );
            }
            // On a ReBAR card the two are the same heap: nothing changes there.
            let mp = rebar(8 * GIB);
            assert_eq!(
                Some(kind_vram_heap(&mp)),
                umem::gpusel::largest_device_local_heap(&mp)
            );
        }

        #[test]
        fn the_extension_budget_of_the_large_heap_feeds_the_tier() {
            // A 16 GiB non-ReBAR card whose budget other processes squeezed to 5 GiB tiers small; the
            // BAR heap's own budget is not what is read.
            let mp = amd_no_rebar(16 * GIB);
            let mut bud = budget(&mp, 94);
            bud.heap_budget[0] = 5 * GIB;
            let (h, b) = umem::gpusel::local_heap_budget(&mp, Some(&bud)).unwrap();
            assert_eq!(
                (h, b.heap_size, b.heap_budget, b.heap_usage, b.budget_ext),
                (0, 16 * GIB, 5 * GIB, 2 * GIB, true)
            );
            let r = resolve(Setting::Auto, b.into());
            assert_eq!((r.pool_floor_bytes, r.cap_bytes), (SMALL_TIER_FLOOR, 0));
            // Without the extension the budget is the heap size and usage a placeholder.
            let (_, b) = umem::gpusel::local_heap_budget(&mp, None).unwrap();
            assert_eq!(
                (b.heap_budget, b.heap_usage, b.budget_ext),
                (16 * GIB, 0, false)
            );
        }

        #[test]
        fn the_largest_of_several_device_local_heaps_is_used() {
            // BAR heap listed first, then two VRAM heaps: the largest wins, wherever it sits.
            let mp = props(
                &[(BAR, true), (HOST, false), (4 * GIB, true), (8 * GIB, true)],
                &[(DL | HV | HC, 0), (HV | HC, 1), (DL, 2), (DL, 3)],
            );
            let (h, r) = auto(&mp, false);
            assert_eq!(h, Some(3));
            assert_eq!(r, auto(&rebar(8 * GIB), false).1);
            // Equal sizes: the first.
            let tie = props(&[(6 * GIB, true), (6 * GIB, true)], &[(DL, 0), (DL, 1)]);
            assert_eq!(umem::gpusel::largest_device_local_heap(&tie), Some(0));
            // A host heap larger than VRAM is never picked.
            assert_eq!(
                umem::gpusel::largest_device_local_heap(&amd_no_rebar(4 * GIB)),
                Some(0)
            );
        }

        #[test]
        fn uma_heaps_never_produce_an_absurd_floor_or_cap() {
            // A shared-RAM heap (24 GiB of a 32 GiB laptop, or a 64 GiB workstation's APU) is the
            // high tier: no cap, floor at the legacy soft-cap ceiling, i.e. exactly legacy behaviour.
            for g in [16u64, 24, 48] {
                let v = g * GIB;
                for ext in [true, false] {
                    let (h, r) = auto(&uma(v), ext);
                    assert_eq!(h, Some(0));
                    assert_eq!(r.cap_bytes, 0, "{g} GiB UMA ext={ext}");
                    assert_eq!(
                        r.pool_floor_bytes, SOFT_CAP_CEILING,
                        "{g} GiB UMA ext={ext}"
                    );
                    assert!(
                        r.pool_floor_bytes <= (v / 6).clamp(512 * MIB, 2048 * MIB),
                        "never above the legacy soft cap"
                    );
                }
            }
            // Small carve-outs: the floor never exceeds half the heap, never drops below 512 MiB.
            // (Exact values without the extension; with it the 94% budget is the input, at most these.)
            for (v, floor) in [
                (GIB / 2, 512 * MIB),
                (GIB, 512 * MIB),
                (2 * GIB, GIB),
                (4 * GIB, 1800 * MIB),
            ] {
                assert_eq!(
                    auto(&uma(v), false).1.pool_floor_bytes,
                    floor,
                    "{} MiB carve-out",
                    v / MIB
                );
                for ext in [true, false] {
                    let r = auto(&uma(v), ext).1;
                    assert!(
                        r.pool_floor_bytes <= floor && r.pool_floor_bytes >= LEGACY_POOL_FLOOR,
                        "{} MiB ext={ext}",
                        v / MIB
                    );
                    assert!(r.pool_floor_bytes <= (v / 2).max(LEGACY_POOL_FLOOR));
                    assert!(r.cap_bytes <= v, "the cap never exceeds the heap");
                }
            }
        }

        /// INVARIANT (#272): the physical line reads the heap the streaming budget is sized from,
        /// on every layout and with and without `VK_EXT_memory_budget`: ReBAR (one big
        /// `DEVICE_LOCAL | HOST_VISIBLE` heap), non-ReBAR (big `DEVICE_LOCAL` heap + a ~256 MiB BAR
        /// heap, AMD and NVIDIA type orders) and UMA (one shared device-local heap).
        #[test]
        fn the_physical_line_reads_the_heap_the_budget_was_sized_from() {
            for g in [4u64, 6, 8, 12, 16] {
                let v = g * GIB;
                let layouts = [
                    ("rebar", rebar(v)),
                    ("amd no rebar", amd_no_rebar(v)),
                    ("nvidia no rebar", nvidia_no_rebar(v)),
                    ("uma", uma(v)),
                ];
                for (name, mp) in &layouts {
                    for ext in [true, false] {
                        let bud = budget(mp, 94);
                        let b = ext.then_some(&bud);
                        let (h, local) = umem::gpusel::local_heap_budget(mp, b).unwrap();
                        let l = line(mp, b);
                        assert_eq!(
                            (l.heap_size, l.heap_budget, l.heap_usage, l.budget_ext),
                            (
                                local.heap_size,
                                local.heap_budget,
                                local.heap_usage,
                                local.budget_ext
                            ),
                            "{name} {g} GiB ext={ext}: the line's heap is the budget's heap (heap {h})"
                        );
                        assert_eq!(l.heap_size, v, "{name} {g} GiB ext={ext}: the card's VRAM");
                        assert_eq!(
                            resolve(Setting::Auto, l.into()),
                            auto(mp, ext).1,
                            "{name} {g} GiB ext={ext}: `auto` resolves identically from the line's budget"
                        );
                    }
                }
            }
        }

        /// The defect this fixes, and what it does not change: on a non-ReBAR card `Kind::Vram`'s
        /// heap is the 256 MiB BAR heap, so the old signals were independent of the large heap: `ov`
        /// stayed under the line however full the large heap was, while `vram_high_pressure` (a
        /// `1536 MiB` headroom floor against a ~240 MiB budget) was true and the safety floor false
        /// at every usage, i.e. permanent high pressure; on ReBAR and UMA cards the two readings are
        /// identical field by field.
        #[test]
        fn non_rebar_pressure_is_seen_in_the_large_heap_and_rebar_and_uma_are_unchanged() {
            for g in [4u64, 6, 8, 16] {
                let v = g * GIB;
                for mp in [amd_no_rebar(v), nvidia_no_rebar(v)] {
                    // Streamed textures and targets fill the large heap (heap 0) to 94 % of its
                    // budget while the BAR heap (title memory) holds 64 MiB.
                    let mut bud = budget(&mp, 94);
                    bud.heap_usage[0] = v / 100 * 93;
                    bud.heap_usage[2] = 64 * MIB;
                    let new = signals(line(&mp, Some(&bud)));
                    let old = signals(old_line(&mp, Some(&bud)));
                    assert_eq!(
                        old_line(&mp, Some(&bud)).heap_size,
                        BAR,
                        "{g} GiB: `Kind::Vram` is the BAR heap"
                    );
                    assert!(
                        new.0 > 0 && new.1 && !new.2,
                        "{g} GiB non-ReBAR: over the line, high pressure, no safety floor; got {new:?}"
                    );
                    assert!(
                        old.0 < 0 && old.1 && !old.2,
                        "{g} GiB non-ReBAR: the old reading never saw the large heap; got {old:?}"
                    );
                    // The same card with the large heap nearly empty is calm now; the old reading
                    // still said high pressure with no safety floor.
                    bud.heap_usage[0] = v / 10;
                    let calm = signals(line(&mp, Some(&bud)));
                    let old_calm = signals(old_line(&mp, Some(&bud)));
                    assert!(calm.0 < 0 && !calm.1 && calm.2, "{g} GiB idle: {calm:?}");
                    assert_eq!(
                        old_calm, old,
                        "{g} GiB: the old signals did not depend on the large heap"
                    );
                }
                // One device-local heap (ReBAR, UMA): the two readings are the same, every field.
                for mp in [rebar(v), uma(v)] {
                    for ext in [true, false] {
                        let mut bud = budget(&mp, 94);
                        bud.heap_usage[0] = v / 100 * 93;
                        let b = ext.then_some(&bud);
                        let (l, o) = (line(&mp, b), old_line(&mp, b));
                        assert_eq!(
                            (l.heap_size, l.heap_budget, l.heap_usage, l.budget_ext),
                            (o.heap_size, o.heap_budget, o.heap_usage, o.budget_ext),
                            "{g} GiB ext={ext}"
                        );
                        assert_eq!(signals(l), signals(o));
                    }
                }
            }
        }

        /// A device with no device-local heap, or one whose budget extension reports `0` for it,
        /// keeps reading `Kind::Vram`'s heap, exactly as before `#272`.
        #[test]
        fn a_device_without_a_usable_device_local_heap_falls_back_to_kind_vram() {
            let host_only = props(&[(HOST, false)], &[(HV | HC, 0)]);
            assert!(umem::gpusel::vram_kind_type(&host_only).is_none());
            let l = umem::gpusel::physical_line_budget(&host_only, None, 0);
            assert_eq!((l.heap_size, l.heap_budget), (HOST, HOST));
            // The extension reports a zero budget for the large heap: the BAR heap's, as before.
            let mp = amd_no_rebar(8 * GIB);
            let mut bud = budget(&mp, 94);
            bud.heap_budget[0] = 0;
            let l = line(&mp, Some(&bud));
            assert_eq!(l.heap_size, BAR);
            assert_eq!(l.heap_budget, bud.heap_budget[2]);
        }

        #[test]
        fn kind_vram_type_is_the_first_visible_device_local_type_without_host_cached() {
            let g = GIB;
            assert_eq!(umem::gpusel::vram_kind_type(&rebar(8 * g)), Some(2));
            assert_eq!(umem::gpusel::vram_kind_type(&amd_no_rebar(8 * g)), Some(2));
            assert_eq!(
                umem::gpusel::vram_kind_type(&nvidia_no_rebar(8 * g)),
                Some(5)
            );
            assert_eq!(umem::gpusel::vram_kind_type(&uma(8 * g)), Some(1));
            assert_eq!(
                umem::gpusel::vram_kind_type(&props(&[(g, true)], &[(DL, 0)])),
                None
            );
        }

        #[test]
        fn no_device_local_heap_resolves_to_legacy() {
            let mp = props(&[(HOST, false)], &[(HV | HC, 0)]);
            assert!(umem::gpusel::local_heap_budget(&mp, None).is_none());
            for ext in [true, false] {
                assert_eq!(
                    auto(&mp, ext),
                    (
                        None,
                        Resolved {
                            cap_bytes: 0,
                            pool_floor_bytes: LEGACY_POOL_FLOOR
                        }
                    )
                );
            }
        }

        #[test]
        fn report_line_names_the_heap_tier_floor_and_cap() {
            let mp = amd_no_rebar(8 * GIB);
            let (h, b) = umem::gpusel::local_heap_budget(&mp, None).unwrap();
            let r = resolve(Setting::Auto, b.into());
            let line_heap = line(&mp, None).heap_size;
            assert_eq!(
                line_heap,
                8 * GIB,
                "the physical line reads the same heap as the tier"
            );
            let line = report_line(Setting::Auto, Some(h), b.into(), line_heap, r);
            assert!(
                line.starts_with("vkback streaming budget: auto, tier mid; floor 2048 MiB, cap "),
                "{line}"
            );
            assert!(
                line.contains(&format!("cap {} MiB", r.cap_bytes / MIB)),
                "{line}"
            );
            assert!(
                line.contains(
                    "from device-local heap 0 (8192 MiB, budget 8192 MiB, VK_EXT_memory_budget no)"
                ),
                "{line}"
            );
            assert!(line.ends_with("physical-line heap 8192 MiB"), "{line}");
            let bud = budget(&mp, 94);
            let (_, b) = umem::gpusel::local_heap_budget(&mp, Some(&bud)).unwrap();
            let line = report_line(
                Setting::Auto,
                Some(0),
                b.into(),
                8 * GIB,
                resolve(Setting::Auto, b.into()),
            );
            assert!(
                line.contains("cap none") && line.contains("VK_EXT_memory_budget yes"),
                "{line}"
            );
            let line = report_line(
                Setting::Mb(1024),
                None,
                VramInfo {
                    heap_size: 0,
                    heap_budget: 0,
                    budget_ext: false,
                },
                0,
                resolve(Setting::Mb(1024), b.into()),
            );
            assert!(
                line.contains(
                    "explicit 1024 MiB; floor 512 MiB, cap 1024 MiB; from device-local heap none"
                ),
                "{line}"
            );
            assert_eq!(
                [
                    tier_name(0),
                    tier_name(4 * GIB),
                    tier_name(8 * GIB),
                    tier_name(16 * GIB)
                ],
                ["none", "small", "mid", "high"]
            );
        }
    }

    #[test]
    fn unknown_device_resolves_to_legacy_behaviour() {
        let r = resolve(
            Setting::Auto,
            VramInfo {
                heap_size: 0,
                heap_budget: 0,
                budget_ext: false,
            },
        );
        assert_eq!(
            r,
            Resolved {
                cap_bytes: 0,
                pool_floor_bytes: LEGACY_POOL_FLOOR
            }
        );
    }

    /// `#362`: high-RAM UMA APUs with a small BIOS carve-out (e.g. 512 MiB `DEVICE_LOCAL` + 32 GiB
    /// GTT) resolve `auto` from the combined unified pool (`high` tier) rather than clamping to the
    /// 512 MiB carve-out, and single-unified-heap UMA drivers do not double-count.
    #[test]
    fn uma_carveout_apu_resolves_high_tier_without_carveout_clamp_362() {
        use ash::vk;
        let mut radv_apu = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            ..Default::default()
        };
        radv_apu.memory_heaps[0] = vk::MemoryHeap {
            size: 512 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        radv_apu.memory_heaps[1] = vk::MemoryHeap {
            size: 32 * GIB,
            flags: vk::MemoryHeapFlags::empty(),
        };
        let mut bud = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        bud.heap_budget[0] = 480 * MIB;
        bud.heap_usage[0] = 420 * MIB; // >85% of carve-out alone!
        bud.heap_budget[1] = 28 * GIB;
        bud.heap_usage[1] = 4 * GIB;

        let (_, uma_b) = umem::gpusel::effective_gpu_budget(
            &radv_apu,
            Some(&bud),
            umem::gpusel::GpuType::Integrated,
        )
        .unwrap();
        let r_uma = resolve(Setting::Auto, uma_b.into());
        assert_eq!(r_uma.cap_bytes, 0, "high-RAM APU with budget ext needs no artificial cap");
        assert_eq!(r_uma.pool_floor_bytes, SOFT_CAP_CEILING);
        // Physical pressure reads the unified pool, so 420/480 MiB carve-out usage does NOT trip
        // high-pressure eviction while 24 GiB of unified GTT is free.
        let line_uma = umem::gpusel::physical_line_budget_for(
            &radv_apu,
            Some(&bud),
            0,
            umem::gpusel::GpuType::Integrated,
        );
        assert!(!crate::residency::vram_high_pressure(
            line_uma.heap_usage,
            line_uma.heap_budget
        ));
        assert!(crate::residency::has_safety_floor(
            line_uma.heap_usage,
            line_uma.heap_budget
        ));

        // Same carve-out without budget ext also resolves to high tier (no carve-out cap).
        let (_, uma_no_ext) = umem::gpusel::effective_gpu_budget(
            &radv_apu,
            None,
            umem::gpusel::GpuType::Integrated,
        )
        .unwrap();
        let r_no_ext = resolve(Setting::Auto, uma_no_ext.into());
        assert_eq!(r_no_ext.cap_bytes, 0);
        assert_eq!(r_no_ext.pool_floor_bytes, SOFT_CAP_CEILING);
    }
}

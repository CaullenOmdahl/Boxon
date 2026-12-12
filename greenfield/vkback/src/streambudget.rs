//! Tier-aware `streaming_budget_mb = auto` policy (#272): what the setting means for a card of a
//! given size, as a pure function of the setting and the device's VRAM heap, so every tier is
//! testable offline.
//!
//! Ownership / dataflow:
//! - `config_overlay` stores the setting as one `u32` (`0` = `auto`, else MiB) and uses [`parse_mb`]
//!   for the text form, so `auto`, `AUTO` and `0` are the same setting.
//! - `residency` builds a [`VramInfo`] from the cached `umem::Budget` (the real heap, read from
//!   `VK_EXT_memory_budget` when present) and calls [`resolve`] in `over_line` (the cap on streamed
//!   texture bytes) and in `let_go_idle` (the pool floor of the idle soft cap).
//! - Called from `vkback-live` (present sweep) and the descriptor shards (`over_line`); the
//!   functions here are pure and take no locks.
//!
//! What `auto` does, by tier (`V` = `heap_budget` with the extension, `heap_size` without it):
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

/// The device-local heap as the policy sees it (built from `umem::Budget`; constructible in tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramInfo {
    /// `VkMemoryHeap::size` of the device-local heap.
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
}

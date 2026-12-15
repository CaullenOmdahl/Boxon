//! MoE-style hot-asset activation frequency scoring for placed-texture pacing and idle eviction
//! (`#486`).
//!
//! # Ownership & Threading
//! Owned exclusively by [`crate::state::ResidencyState`] on the renderer thread (`VulkanBackend`).
//! No locks, no atomics, no GPU shader/SPIR-V instrumentation, and no floating-point or wall-clock
//! math: all scoring and decay are deterministic integer operations driven by `frame_no`.
//!
//! # VA-Reuse Safety (`#486`)
//! Placed textures reuse virtual addresses when titles stream assets out and place new assets at
//! the same 64 KiB-aligned address. A per-`id` score is therefore invalidated (score reset to `0`,
//! epoch bumped, content link cleared) on:
//! - first `!source_mapped` observation in `srclife::source_sweep`,
//! - any title write/remap hitting a watched texture in `refresh::title_written`, and
//! - head-overlap retirement in `placed::supersede_placed`.
//!
//! When a fast, mapped, CPU-readable tail/head sample is available (bounded per present and never
//! reading slow VRAM/WC-GTT), a secondary content table keyed by `(normalized_desc, tiled_bytes,
//! sample_hash)` lets recurring assets retain their hot score across new VAs and idle evictions
//! without transferring heat to unrelated content at a reused VA.

use crate::fx::HashMap;

/// Maximum entries tracked in either `by_id` or `by_content` (~0.3 MiB total host RAM).
pub(crate) const HOT_TABLE_CAP: usize = 8_192;

/// Saturating activation score added once per frame when a texture is named by a descriptor slot.
pub(crate) const ACTIVATION_STEP: u16 = 1_024;

/// Minimum activation score required to treat an inactive placed texture as "hot" for pacing
/// promotion (`Low -> Normal` + hot sub-queue ordering, never `Urgent`/`High`).
pub(crate) const HOT_PROMOTE_THRESHOLD: u16 = 3_072;

/// Right-shift applied during each 4-present decay sweep (`score -= (score >> 8).max(1)`),
/// giving ~11.8 s half-life at 60 Hz while decaying unused entries cleanly to zero.
pub(crate) const DECAY_SHIFT: u32 = 8;

/// Frames a zero-score entry may sit idle before being pruned from the table.
const ZERO_PRUNE_FRAMES: u32 = 64;

/// Bytes sampled from a CPU-readable placed texture for cross-VA content identity (two BC blocks).
pub(crate) const SAMPLE_BYTES: usize = 32;

/// Maximum content fingerprint samples attempted per present (<= 2 KiB/present).
pub(crate) const MAX_SAMPLES_PER_PRESENT: u32 = 64;

/// Per-live-resource activation state keyed by synthetic placed texture `id`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IdHot {
    /// Decaying saturating activation score (`0` = cold, `>= HOT_PROMOTE_THRESHOLD` = hot).
    pub score: u16,
    /// Monotonic invalidation epoch bumped on unmap/overwrite to prevent VA-reuse aliasing.
    pub epoch: u16,
    /// Last `frame_no` (truncated to `u32`) in which an activation was recorded for this `id`.
    pub last_frame: u32,
    /// Optional content key linking this `id` to `HotAssets::by_content` when a sample was taken.
    pub content_key: Option<u64>,
}

/// Cross-VA recurring-asset score keyed by `content_key(normalized_desc, tiled_bytes, sample)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ContentHot {
    score: u16,
    last_frame: u32,
}

/// Renderer-thread activation-frequency table for placed textures (`#486`).
#[derive(Debug, Default)]
pub(crate) struct HotAssets {
    by_id: HashMap<u64, IdHot>,
    by_content: HashMap<u64, ContentHot>,
    sample_frame: u64,
    samples_in_frame: u32,
    /// Cumulative per-frame activations recorded across `slot_set` and `apply_fast_tex_deltas`.
    pub activations: u64,
    /// Cumulative VA-reuse / overwrite invalidations.
    pub invalidations: u64,
    /// Cumulative paced-slot placements that used hot priority (`#486`).
    pub hot_promotions: u64,
    /// Cumulative cross-VA content-key restorations on newly placed textures.
    pub content_hits: u64,
    /// Cumulative content samples taken (within per-present cap).
    pub samples_taken: u64,
    /// Cumulative content sample attempts skipped (unmapped, non-CPU-readable, or over cap).
    pub samples_skipped: u64,
}

/// Computes a deterministic 64-bit content identity key from normalized 14-word descriptor header,
/// `tiled_bytes`, and a small byte sample using FNV-1a (`crate::hash_bytes`).
///
/// Heuristic priority key only: a hash collision can at worst adjust pacing/eviction priority and
/// never affects texture contents or eviction validity.
#[inline]
pub(crate) fn content_key(normalized_desc: &[u32; 14], tiled_bytes: u64, sample: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in normalized_desc {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    for b in tiled_bytes.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in sample {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl HotAssets {
    /// Returns true if no `id` entries are currently tracked.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    /// Number of tracked `id` entries.
    #[inline]
    pub(crate) fn id_len(&self) -> usize {
        self.by_id.len()
    }

    /// Number of tracked content-key entries.
    #[inline]
    pub(crate) fn content_len(&self) -> usize {
        self.by_content.len()
    }

    /// Current decaying activation score of `id` (`0` if untracked or invalidated).
    #[inline]
    pub(crate) fn score_of(&self, id: u64) -> u16 {
        self.by_id.get(&id).map_or(0, |e| e.score)
    }

    /// Current invalidation epoch of `id` (`0` if untracked).
    #[cfg(test)]
    #[inline]
    pub(crate) fn epoch_of(&self, id: u64) -> u16 {
        self.by_id.get(&id).map_or(0, |e| e.epoch)
    }

    /// Whether `id` has accumulated enough recurring activation heat to earn hot pacing priority.
    #[inline]
    pub(crate) fn is_hot(&self, id: u64) -> bool {
        self.score_of(id) >= HOT_PROMOTE_THRESHOLD
    }

    /// Records at most one activation per `frame_no` for placed texture `id`.
    ///
    /// Called from both `slot_set` and `apply_fast_tex_deltas` so serial and parallel `FastCommit`
    /// transitions agree (`#486`). Only synthetic placed texture IDs (`id & (1 << 63) != 0`) are
    /// tracked so non-evictable render/UAV targets never pollute the table.
    pub(crate) fn record_activation(&mut self, id: u64, frame_no: u64) {
        if id & (1u64 << 63) == 0 {
            return;
        }
        let f = frame_no as u32;
        if let Some(entry) = self.by_id.get_mut(&id) {
            if entry.last_frame == f && entry.score > 0 {
                return;
            }
            entry.score = entry.score.saturating_add(ACTIVATION_STEP);
            entry.last_frame = f;
            self.activations += 1;
            if let Some(ck) = entry.content_key {
                let c = self.by_content.entry(ck).or_insert(ContentHot { score: 0, last_frame: f });
                if c.last_frame != f || c.score == 0 {
                    c.score = c.score.saturating_add(ACTIVATION_STEP).max(entry.score);
                    c.last_frame = f;
                }
            }
            return;
        }
        if self.by_id.len() >= HOT_TABLE_CAP {
            self.evict_coldest_id();
        }
        self.by_id.insert(
            id,
            IdHot {
                score: ACTIVATION_STEP,
                epoch: 0,
                last_frame: f,
                content_key: None,
            },
        );
        self.activations += 1;
    }

    /// Invalidates `id`'s live activation score on VA unmap or title write/remap (`#486`).
    ///
    /// Preserves any existing `by_content` entry so the same recurring asset streamed to a new VA
    /// can restore its score once fingerprinted, while ensuring a different asset placed at the
    /// reused VA starts cold at score `0`.
    // INVARIANT (#486): VA unmap or dirty write MUST reset the per-id score and clear `content_key`
    // so a newly mapped texture at the same virtual address never inherits stale activation heat.
    pub(crate) fn invalidate_id(&mut self, id: u64) {
        if let Some(entry) = self.by_id.get_mut(&id) {
            if entry.score != 0 || entry.content_key.is_some() {
                self.invalidations += 1;
            }
            entry.score = 0;
            entry.epoch = entry.epoch.wrapping_add(1);
            entry.content_key = None;
        }
    }

    /// Removes `id` from the live table when `supersede_placed` permanently retires it.
    pub(crate) fn remove_id(&mut self, id: u64) {
        if self.by_id.remove(&id).is_some() {
            self.invalidations += 1;
        }
    }

    /// Consumes one slot of the per-present content-sampling budget (`MAX_SAMPLES_PER_PRESENT`).
    /// Returns `false` when the budget for `frame_no` is exhausted.
    pub(crate) fn try_sample_budget(&mut self, frame_no: u64) -> bool {
        if self.sample_frame != frame_no {
            self.sample_frame = frame_no;
            self.samples_in_frame = 0;
        }
        if self.samples_in_frame >= MAX_SAMPLES_PER_PRESENT {
            self.samples_skipped += 1;
            return false;
        }
        self.samples_in_frame += 1;
        self.samples_taken += 1;
        true
    }

    /// Records a skipped sample (e.g., source unmapped or non-CPU-readable VRAM/WC-GTT).
    #[inline]
    pub(crate) fn note_sample_skipped(&mut self) {
        self.samples_skipped += 1;
    }

    /// Attaches a content fingerprint to placed texture `id`.
    ///
    /// If `by_content` already holds a higher score for the same `(desc, tiled_bytes, sample)`,
    /// restores that score onto `id` (cross-VA hot-asset continuity). Otherwise records `id`'s
    /// current score under the content key.
    pub(crate) fn attach_content_sample(
        &mut self,
        id: u64,
        normalized_desc: &[u32; 14],
        tiled_bytes: u64,
        sample: &[u8],
        frame_no: u64,
    ) {
        if id & (1u64 << 63) == 0 || sample.is_empty() {
            return;
        }
        let ck = content_key(normalized_desc, tiled_bytes, sample);
        let f = frame_no as u32;
        let restored = self.by_content.get(&ck).map_or(0, |c| c.score);
        if !self.by_id.contains_key(&id) && self.by_id.len() >= HOT_TABLE_CAP {
            self.evict_coldest_id();
        }
        let entry = self.by_id.entry(id).or_insert(IdHot {
            score: 0,
            epoch: 0,
            last_frame: f,
            content_key: None,
        });
        if restored > entry.score {
            entry.score = restored;
            entry.last_frame = f;
            self.content_hits += 1;
        }
        entry.content_key = Some(ck);
        let merged = entry.score;
        if !self.by_content.contains_key(&ck) && self.by_content.len() >= HOT_TABLE_CAP {
            self.evict_coldest_content();
        }
        let c = self.by_content.entry(ck).or_insert(ContentHot { score: 0, last_frame: f });
        if merged > c.score {
            c.score = merged;
        }
        c.last_frame = f;
    }

    /// Decays all tracked scores on the 4-present maintenance cadence (`O6`) and prunes expired
    /// zero-score entries so table size stays bounded in steady state.
    pub(crate) fn decay_sweep(&mut self, frame_no: u64) {
        let f = frame_no as u32;
        self.by_id.retain(|_, e| {
            if e.score > 0 && e.last_frame != f {
                let step = (e.score >> DECAY_SHIFT).max(1);
                e.score = e.score.saturating_sub(step);
            }
            e.score > 0 || f.wrapping_sub(e.last_frame) < ZERO_PRUNE_FRAMES
        });
        self.by_content.retain(|_, c| {
            if c.score > 0 && c.last_frame != f {
                let step = (c.score >> DECAY_SHIFT).max(1);
                c.score = c.score.saturating_sub(step);
            }
            c.score > 0 || f.wrapping_sub(c.last_frame) < ZERO_PRUNE_FRAMES
        });
    }

    fn evict_coldest_id(&mut self) {
        if let Some((&victim, _)) = self.by_id.iter().min_by_key(|&(_, e)| (e.score, e.last_frame)) {
            self.by_id.remove(&victim);
        }
    }

    fn evict_coldest_content(&mut self) {
        if let Some((&victim, _)) = self.by_content.iter().min_by_key(|&(_, c)| (c.score, c.last_frame)) {
            self.by_content.remove(&victim);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLACED_A: u64 = 0x8000_0000_0000_0001;
    const PLACED_B: u64 = 0x8000_0000_0000_0002;
    const TARGET_ID: u64 = 42;

    #[test]
    fn activation_counts_once_per_frame_across_slots_and_decays_saturating() {
        let mut h = HotAssets::default();
        // Non-placed target IDs are ignored.
        h.record_activation(TARGET_ID, 1);
        assert_eq!(h.score_of(TARGET_ID), 0);
        assert_eq!(h.id_len(), 0);

        // Multiple slot binds in the same frame count once.
        h.record_activation(PLACED_A, 10);
        h.record_activation(PLACED_A, 10);
        h.record_activation(PLACED_A, 10);
        assert_eq!(h.score_of(PLACED_A), ACTIVATION_STEP);
        assert!(!h.is_hot(PLACED_A));

        // Three distinct frames reach HOT_PROMOTE_THRESHOLD.
        h.record_activation(PLACED_A, 11);
        h.record_activation(PLACED_A, 12);
        assert_eq!(h.score_of(PLACED_A), 3 * ACTIVATION_STEP);
        assert!(h.is_hot(PLACED_A));

        // Saturates cleanly at u16::MAX.
        for f in 13..120 {
            h.record_activation(PLACED_A, f);
        }
        assert_eq!(h.score_of(PLACED_A), u16::MAX);

        // Decay reduces score deterministically on later frames.
        let before = h.score_of(PLACED_A);
        h.decay_sweep(124);
        let after = h.score_of(PLACED_A);
        assert!(after < before);
        assert_eq!(after, before - (before >> DECAY_SHIFT));
    }

    #[test]
    fn va_unmap_or_write_invalidates_epoch_and_clears_stale_score() {
        let mut h = HotAssets::default();
        let desc = [1u32; 14];
        let sample_old = [0xAAu8; SAMPLE_BYTES];
        let sample_new = [0x55u8; SAMPLE_BYTES];

        for f in 1..=4 {
            h.record_activation(PLACED_A, f);
        }
        h.attach_content_sample(PLACED_A, &desc, 4096, &sample_old, 4);
        assert!(h.is_hot(PLACED_A));
        let ep0 = h.epoch_of(PLACED_A);

        // VA unmap / dirty write resets score and bumps epoch.
        h.invalidate_id(PLACED_A);
        assert_eq!(h.score_of(PLACED_A), 0);
        assert!(!h.is_hot(PLACED_A));
        assert_eq!(h.epoch_of(PLACED_A), ep0.wrapping_add(1));

        // Different content at the same address+desc does NOT inherit the old score.
        h.attach_content_sample(PLACED_A, &desc, 4096, &sample_new, 5);
        assert_eq!(h.score_of(PLACED_A), 0);
        assert!(!h.is_hot(PLACED_A));
    }

    #[test]
    fn content_key_retains_score_across_new_address_and_idle_eviction() {
        let mut h = HotAssets::default();
        let desc = [7u32; 14];
        let other_desc = [8u32; 14];
        let sample = [0x3Cu8; SAMPLE_BYTES];

        for f in 1..=5 {
            h.record_activation(PLACED_A, f);
        }
        h.attach_content_sample(PLACED_A, &desc, 65_536, &sample, 5);
        let orig_score = h.score_of(PLACED_A);
        assert!(h.is_hot(PLACED_A));

        // Same asset streams back at a brand-new VA (PLACED_B): content key restores heat.
        h.attach_content_sample(PLACED_B, &desc, 65_536, &sample, 10);
        assert_eq!(h.score_of(PLACED_B), orig_score);
        assert!(h.is_hot(PLACED_B));
        assert_eq!(h.content_hits, 1);

        // Descriptor mismatch misses even with the same sample bytes.
        let placed_c = 0x8000_0000_0000_0003;
        h.attach_content_sample(placed_c, &other_desc, 65_536, &sample, 11);
        assert_eq!(h.score_of(placed_c), 0);
    }

    #[test]
    fn fingerprint_read_budget_skips_unmapped_and_caps_samples() {
        let mut h = HotAssets::default();
        let mut allowed = 0u32;
        for _ in 0..(MAX_SAMPLES_PER_PRESENT + 10) {
            if h.try_sample_budget(1) {
                allowed += 1;
            }
        }
        assert_eq!(allowed, MAX_SAMPLES_PER_PRESENT);
        assert_eq!(h.samples_taken, u64::from(MAX_SAMPLES_PER_PRESENT));
        assert_eq!(h.samples_skipped, 10);

        // Next frame resets the budget.
        assert!(h.try_sample_budget(2));
        h.note_sample_skipped();
        assert_eq!(h.samples_skipped, 11);
    }

    #[test]
    fn hash_key_cost_bounded_table_evicts_lowest_score() {
        let mut h = HotAssets::default();
        // Make PLACED_A hot.
        for f in 1..=5 {
            h.record_activation(PLACED_A, f);
        }
        // Fill table past HOT_TABLE_CAP with cold 1-hit entries.
        for i in 2..=(HOT_TABLE_CAP as u64 + 64) {
            let id = 0x8000_0000_0000_0000 | i;
            h.record_activation(id, 10);
        }
        assert!(h.id_len() <= HOT_TABLE_CAP);
        // Hot entry survived cap eviction.
        assert!(h.is_hot(PLACED_A));
    }
}

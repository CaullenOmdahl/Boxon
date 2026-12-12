//! The queue of paced `index_slots` placed-image slots (#283, after #210 and #233): slot
//! addresses whose placed image the per-present budget (`texwatch::INDEX_PLACED_MAX_COUNT` /
//! `INDEX_PLACED_MAX_US`) refused, written again by `placed::drain_paced_slots` on a later present.
//!
//! Four FIFO buckets, drained strictly `0 → 1 → 2 → 3`, replace the one FIFO of before:
//!
//! | Bucket | Slot |
//! | :--- | :--- |
//! | 0 urgent | in the current `Execute`'s root-table windows (`TexWatch::active_root_ranges`, #210) and showing nothing: no ready previous SRV, no tail fallback (binds null / black) |
//! | 1 high | in the active windows and showing a fallback: a `<= 128x128` tail-mip image (#210), the previous ready SRV, or the resident lower mips (`hold_lower`, the clamped view) |
//! | 2 normal | not in the active windows, texture of at most [`SMALL_PACED_MAX_BYTES`] over all mips and layers (`placed::placed_bytes_at_most`, the byte count of #233's tiny exemption) |
//! | 3 low | everything else (large speculative mip-0 upgrades) |
//!
//! "Has a tail-mip fallback" is the call site's knowledge when it paces the slot (it just bound
//! the tail, kept the previous SRV, or kept the lower mips); a previous SRV or resident lower mips
//! count as a fallback like the tail does, since the slot shows real texels and does not bind null.
//!
//! The dedup set is a map from slot address to its [`Tag`] (bucket, push sequence, fallback). A
//! queued slot that becomes active (drain-time [`PacedSlots::promote_active`]) or is paced again
//! with a higher class ([`PacedSlots::push`]) gets a new entry in the higher bucket; the old entry
//! no longer matches the map's tag and is skipped when popped (never drained twice, never counted
//! against the budget). Stale entries do not leak: all buckets are emptied whenever the map is, and
//! a push compacts them (`VecDeque::retain`, amortized O(1)) once they outnumber the live ones.
//!
//! Everything is O(1) per push and pop, no sorting, no heap, no allocation once the deques have
//! grown. Only the over-budget path pushes; under budget the queue is empty and nothing here runs.
//! Renderer thread only (a field of `TexWatch`, behind `&mut VulkanBackend`); the parallel slot
//! prep reads it through a shared snapshot reference (`contains`, `is_empty`).

use crate::fx::HashMap;
use std::collections::VecDeque;

/// Number of priority buckets.
pub const BUCKETS: usize = 4;
/// Largest non-active paced texture (bytes over all mips and layers) that goes to bucket 2.
pub const SMALL_PACED_MAX_BYTES: u64 = 256 << 10;
/// Descriptor slot stride of the view heaps (`slot_index`: `(addr - start) >> 5`).
const SLOT: u64 = 32;
/// Stale entries tolerated beyond the live count before a push compacts the buckets.
const COMPACT_SLACK: usize = 64;
/// Bucket names, in drain order, for the telemetry line.
const NAMES: [&str; BUCKETS] = ["urgent", "high", "normal", "low"];

/// What the pacing call site knows of a slot when it queues it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PacedClass {
    /// The slot lies in the current `Execute`'s root-table windows (`TexWatch::is_active_root_addr`).
    pub active: bool,
    /// The slot shows something while it waits: a tail-mip image, its previous ready SRV, or
    /// the resident lower mips.
    pub fallback: bool,
    /// The texture is at most [`SMALL_PACED_MAX_BYTES`].
    pub small: bool,
}

impl PacedClass {
    /// The bucket this class drains from (0 first).
    pub fn bucket(self) -> u8 {
        match (self.active, self.fallback, self.small) {
            (true, false, _) => 0,
            (true, true, _) => 1,
            (false, _, true) => 2,
            (false, _, false) => 3,
        }
    }
}

/// A queued slot's live entry: the bucket and push sequence of the one deque entry that is live.
#[derive(Clone, Copy, Debug)]
struct Tag {
    seq: u64,
    bucket: u8,
    fallback: bool,
}

/// Paced slot addresses: the dedup map and the four buckets (module docs).
#[derive(Default, Debug)]
pub struct PacedSlots {
    live: HashMap<u64, Tag>,
    q: [VecDeque<(u64, u64)>; BUCKETS],
    seq: u64,
    /// Slots drained per bucket since the last telemetry line (`take_window_line`).
    drained: [u64; BUCKETS],
    /// Slots moved to a higher bucket since the last telemetry line.
    promoted: u64,
}

impl PacedSlots {
    /// No slot is queued.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    /// Number of queued slots (stale deque entries not counted).
    pub fn len(&self) -> usize {
        self.live.len()
    }

    /// Whether `addr` is queued.
    #[inline]
    pub fn contains(&self, addr: &u64) -> bool {
        self.live.contains_key(addr)
    }

    /// The bucket `addr` is queued in.
    pub fn bucket_of(&self, addr: u64) -> Option<u8> {
        self.live.get(&addr).map(|t| t.bucket)
    }

    /// Takes `addr` off the queue (its slot was written some other way). Its deque entry turns
    /// stale. Returns whether it was queued.
    /// Postcondition: when the last slot goes, every bucket is empty (no stale entry outlives it).
    pub fn remove(&mut self, addr: &u64) -> bool {
        if self.live.remove(addr).is_none() {
            return false;
        }
        if self.live.is_empty() {
            self.q.iter_mut().for_each(VecDeque::clear);
        }
        true
    }

    /// Queues `addr` in `class`'s bucket, once. Already queued: moves it to `class`'s bucket only
    /// if that drains earlier (never later), and keeps `class.fallback` for a drain-time promotion.
    /// Returns whether `addr` was newly queued.
    pub fn push(&mut self, addr: u64, class: PacedClass) -> bool {
        let b = class.bucket();
        if let Some(tag) = self.live.get_mut(&addr) {
            tag.fallback = class.fallback;
            if b < tag.bucket {
                self.seq += 1;
                *tag = Tag {
                    seq: self.seq,
                    bucket: b,
                    fallback: class.fallback,
                };
                self.q[usize::from(b)].push_back((addr, self.seq));
                self.promoted += 1;
                self.compact_if_stale();
            }
            return false;
        }
        self.seq += 1;
        self.live.insert(
            addr,
            Tag {
                seq: self.seq,
                bucket: b,
                fallback: class.fallback,
            },
        );
        self.q[usize::from(b)].push_back((addr, self.seq));
        self.compact_if_stale();
        true
    }

    /// Moves queued non-active slots (buckets 2 and 3) inside `ranges` (sorted, merged
    /// `[start, end)` root-table windows of the `Execute` about to run) to bucket 0, or 1 if they
    /// show a fallback, so they drain ahead of background work as #210's drain did. Costs
    /// `min(window slots, entries in buckets 2-3)`: it probes the map at every 32-byte slot of the
    /// windows, or, when the windows are larger than the queue, walks buckets 2 and 3 once.
    /// Postcondition: the slots it moves join buckets 0 and 1 in push order (sequence), however
    /// they were found.
    pub fn promote_active(&mut self, ranges: &[(u64, u64)]) {
        let low = self.q[2].len() + self.q[3].len();
        if ranges.is_empty() || self.live.is_empty() || low == 0 {
            return;
        }
        let start = [self.q[0].len(), self.q[1].len()];
        let window = ranges.iter().fold(0u64, |n, &(s, e)| {
            n.saturating_add(e.saturating_sub(s).div_ceil(SLOT))
        });
        if window <= low as u64 {
            for &(s, e) in ranges {
                let mut a = s;
                while a < e {
                    self.promote_to_active(a);
                    a = a.saturating_add(SLOT);
                }
            }
        } else {
            for b in 2..BUCKETS {
                for i in 0..self.q[b].len() {
                    let addr = self.q[b][i].0;
                    if crate::texwatch::in_root_ranges(ranges, addr) {
                        self.promote_to_active(addr);
                    }
                }
            }
        }
        // INVARIANT (#283, #210): the probe finds slots in window address order and the walk
        // bucket 2 before 3; #210's drain took active slots in FIFO order, so the moved entries
        // (still carrying their old sequence) are put back in push order, then renumbered.
        let Self { live, q, seq, .. } = self;
        for (b, s) in start.into_iter().enumerate() {
            if q[b].len() == s {
                continue;
            }
            let moved = &mut q[b].make_contiguous()[s..];
            moved.sort_unstable_by_key(|e| e.1);
            for e in moved {
                *seq += 1;
                e.1 = *seq;
                if let Some(t) = live.get_mut(&e.0) {
                    t.seq = *seq;
                }
            }
        }
    }

    /// Moves a queued bucket 2-3 slot to bucket 0 (1 with a fallback), keeping its sequence until
    /// `promote_active` renumbers the moved entries: the old entry is stale by its bucket already.
    fn promote_to_active(&mut self, addr: u64) {
        let Some(tag) = self.live.get_mut(&addr) else {
            return;
        };
        if tag.bucket < 2 {
            return;
        }
        let b = if tag.fallback { 1 } else { 0 };
        tag.bucket = b;
        self.q[usize::from(b)].push_back((addr, tag.seq));
        self.promoted += 1;
    }

    /// Takes up to `budget` queued slots, bucket 0 first, FIFO within a bucket, handing each to
    /// `out`. Stale entries are dropped on the way and cost no budget. Returns the count taken.
    // INVARIANT (#283): strict 0 → 1 → 2 → 3 drain order: a slot that would bind null in a draw
    // of this Execute is never left behind a speculative upgrade while budget remains.
    pub fn drain(&mut self, budget: usize, mut out: impl FnMut(u64)) -> usize {
        let mut n = 0usize;
        for b in 0..BUCKETS {
            while n < budget {
                let Some((addr, seq)) = self.q[b].pop_front() else {
                    break;
                };
                if self
                    .live
                    .get(&addr)
                    .is_some_and(|t| usize::from(t.bucket) == b && t.seq == seq)
                {
                    self.live.remove(&addr);
                    out(addr);
                    n += 1;
                    self.drained[b] += 1;
                }
            }
        }
        if self.live.is_empty() {
            self.q.iter_mut().for_each(VecDeque::clear);
        }
        n
    }

    /// The telemetry window's line (drains per bucket, promotions, slots queued now), and the
    /// window counters start over; `None` (and nothing formatted) when nothing was paced.
    pub fn take_window_line(&mut self) -> Option<String> {
        if self.drained == [0; BUCKETS] && self.promoted == 0 && self.live.is_empty() {
            return None;
        }
        let d = std::mem::take(&mut self.drained);
        let mut line = String::from("paced placed slots since the last line (#283): drained");
        for (name, n) in NAMES.iter().zip(d) {
            line.push_str(&format!(" {name} {n}"));
        }
        line.push_str(&format!(
            ", promoted {}, queued now {}",
            std::mem::take(&mut self.promoted),
            self.live.len()
        ));
        Some(line)
    }

    /// Entries held by the buckets, stale ones included (tests: the leak bound).
    #[cfg(test)]
    pub(crate) fn entries(&self) -> usize {
        self.q.iter().map(VecDeque::len).sum()
    }

    /// Live addresses of bucket `b` in drain order (tests).
    #[cfg(test)]
    pub(crate) fn live_in(&self, b: usize) -> Vec<u64> {
        self.q[b]
            .iter()
            .filter(|&&(a, s)| {
                self.live
                    .get(&a)
                    .is_some_and(|t| usize::from(t.bucket) == b && t.seq == s)
            })
            .map(|e| e.0)
            .collect()
    }

    /// Live addresses of every bucket in drain order (tests).
    #[cfg(test)]
    pub(crate) fn live_order(&self) -> Vec<u64> {
        (0..BUCKETS).flat_map(|b| self.live_in(b)).collect()
    }

    fn compact_if_stale(&mut self) {
        let total: usize = self.q.iter().map(VecDeque::len).sum();
        if total <= 2 * self.live.len() + COMPACT_SLACK {
            return;
        }
        let Self { live, q, .. } = self;
        for (b, dq) in q.iter_mut().enumerate() {
            dq.retain(|&(a, s)| {
                live.get(&a)
                    .is_some_and(|t| usize::from(t.bucket) == b && t.seq == s)
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{COMPACT_SLACK, PacedClass, PacedSlots};

    const URGENT: PacedClass = PacedClass {
        active: true,
        fallback: false,
        small: false,
    };
    const HIGH: PacedClass = PacedClass {
        active: true,
        fallback: true,
        small: false,
    };
    const NORMAL: PacedClass = PacedClass {
        active: false,
        fallback: false,
        small: true,
    };
    const LOW: PacedClass = PacedClass {
        active: false,
        fallback: false,
        small: false,
    };

    fn drain(q: &mut PacedSlots, budget: usize) -> Vec<u64> {
        let mut out = Vec::new();
        q.drain(budget, |a| out.push(a));
        out
    }

    #[test]
    fn classes_map_to_buckets_283() {
        assert_eq!(URGENT.bucket(), 0);
        assert_eq!(
            PacedClass {
                small: true,
                ..URGENT
            }
            .bucket(),
            0,
            "active and showing nothing: size does not matter"
        );
        assert_eq!(HIGH.bucket(), 1);
        assert_eq!(NORMAL.bucket(), 2);
        assert_eq!(
            PacedClass {
                fallback: true,
                ..NORMAL
            }
            .bucket(),
            2
        );
        assert_eq!(LOW.bucket(), 3);
    }

    #[test]
    fn drains_0_1_2_3_and_fifo_within_a_bucket_283() {
        let mut q = PacedSlots::default();
        // Pushed in reverse priority, interleaved.
        for (a, c) in [
            (0x30, LOW),
            (0x20, NORMAL),
            (0x31, LOW),
            (0x10, HIGH),
            (0x21, NORMAL),
            (0x00, URGENT),
            (0x11, HIGH),
            (0x01, URGENT),
        ] {
            assert!(q.push(a, c));
        }
        assert_eq!(drain(&mut q, 3), vec![0x00, 0x01, 0x10]);
        assert_eq!(drain(&mut q, 3), vec![0x11, 0x20, 0x21]);
        // A later urgent slot goes ahead of what is left.
        q.push(0x02, URGENT);
        assert_eq!(drain(&mut q, 10), vec![0x02, 0x30, 0x31]);
        assert!(q.is_empty());
        assert_eq!(q.entries(), 0);
    }

    #[test]
    fn dedups_and_a_later_lower_class_never_demotes_283() {
        let mut q = PacedSlots::default();
        assert!(q.push(0x40, HIGH));
        assert!(!q.push(0x40, HIGH));
        assert!(
            !q.push(0x40, LOW),
            "already queued higher: stays in bucket 1"
        );
        assert_eq!(q.bucket_of(0x40), Some(1));
        assert_eq!(q.len(), 1);
        assert_eq!(q.entries(), 1);
        assert_eq!(drain(&mut q, 10), vec![0x40]);
    }

    #[test]
    fn promotion_drains_once_in_the_higher_bucket_and_leaves_no_stale_entry_283() {
        let mut q = PacedSlots::default();
        for a in [0x100, 0x120, 0x140] {
            q.push(a, LOW);
        }
        q.push(0x200, HIGH);
        // 0x140 is paced again from an active draw with its fallback: bucket 1, behind 0x200.
        assert!(!q.push(0x140, HIGH));
        // 0x120 loses its fallback in an active draw: straight to bucket 0.
        assert!(!q.push(0x120, URGENT));
        assert_eq!(q.bucket_of(0x120), Some(0));
        assert_eq!(q.live_order(), vec![0x120, 0x200, 0x140, 0x100]);
        // A slot in bucket 1 that loses its fallback moves to 0 as well.
        assert!(!q.push(0x200, URGENT));
        assert_eq!(q.live_order(), vec![0x120, 0x200, 0x140, 0x100]);
        let all = drain(&mut q, 100);
        assert_eq!(
            all,
            vec![0x120, 0x200, 0x140, 0x100],
            "each address once, in its promoted bucket"
        );
        assert!(q.is_empty());
        assert_eq!(
            q.entries(),
            0,
            "stale entries of promoted slots are gone with the last live one"
        );
    }

    #[test]
    fn stale_entries_cost_no_budget_and_are_bounded_283() {
        let mut q = PacedSlots::default();
        for a in 0..8u64 {
            q.push(a * 32, LOW);
        }
        // Promote half, remove two others: four stale entries in bucket 3.
        for a in [0u64, 2, 4, 6] {
            q.push(a * 32, NORMAL);
        }
        assert!(q.remove(&32));
        assert!(q.remove(&(3 * 32)));
        assert!(!q.remove(&32));
        assert_eq!(drain(&mut q, 4), vec![0, 64, 128, 192]);
        assert_eq!(
            drain(&mut q, 1),
            vec![5 * 32],
            "stale bucket-3 heads are skipped for free"
        );
        assert_eq!(drain(&mut q, 1), vec![7 * 32]);
        assert_eq!(q.entries(), 0);

        // Churn with removals: the buckets never hold more than twice the live slots plus slack.
        let mut q = PacedSlots::default();
        for round in 0..10_000u64 {
            let a = round * 32;
            q.push(a, LOW);
            q.push(a, NORMAL);
            q.push(a, HIGH);
            if round >= 16 {
                q.remove(&((round - 16) * 32));
            }
            // A push compacts past `2 * live + slack`; the removal after it takes one live slot.
            assert!(
                q.entries() <= 2 * (q.len() + 1) + COMPACT_SLACK,
                "round {round}: {} entries for {} live",
                q.entries(),
                q.len()
            );
        }
        assert_eq!(q.len(), 16);
    }

    #[test]
    fn active_windows_promote_by_probe_and_by_walk_alike_283() {
        let ranges = [(0x8000u64, 0x8000 + 128 * 32)];
        let build = |extra: u64| {
            let mut q = PacedSlots::default();
            q.push(0x1000, NORMAL);
            q.push(0x8020, LOW);
            q.push(
                0x8040,
                PacedClass {
                    fallback: true,
                    ..LOW
                },
            );
            q.push(0x9000, LOW); // the window's end: not inside
            for i in 0..extra {
                q.push(0x10_0000 + i * 32, LOW);
            }
            q
        };
        // Few queued (walk) and many queued (probe the 128 window slots): same result.
        for extra in [0u64, 200] {
            let mut q = build(extra);
            q.promote_active(&ranges);
            assert_eq!(q.bucket_of(0x8020), Some(0));
            assert_eq!(
                q.bucket_of(0x8040),
                Some(1),
                "its fallback was kept from the push"
            );
            assert_eq!(q.bucket_of(0x9000), Some(3));
            assert_eq!(q.bucket_of(0x1000), Some(2));
            q.promote_active(&ranges);
            let order = drain(&mut q, 1000);
            assert_eq!(&order[..4], &[0x8020, 0x8040, 0x1000, 0x9000]);
            assert_eq!(
                order.len() as u64,
                4 + extra,
                "promoted twice, drained once"
            );
            assert_eq!(q.entries(), 0);
        }
    }

    /// Slots promoted by the windows keep their push order (#210's drain took active slots in
    /// FIFO order), whether the probe (window address order) or the walk (bucket 2 before 3)
    /// found them: with a budget of one, the earliest pushed active slot drains.
    #[test]
    fn promoted_slots_keep_push_order_by_probe_and_by_walk_283() {
        let ranges = [(0x8000u64, 0x8000 + 128 * 32)];
        for extra in [0u64, 200] {
            let mut q = PacedSlots::default();
            q.push(0x8060, LOW);
            q.push(0x8040, NORMAL);
            q.push(0x8020, LOW);
            for i in 0..extra {
                q.push(0x10_0000 + i * 32, LOW);
            }
            q.promote_active(&ranges);
            assert_eq!(
                q.live_in(0),
                vec![0x8060, 0x8040, 0x8020],
                "extra {extra}: push order"
            );
            assert_eq!(drain(&mut q, 1), vec![0x8060], "extra {extra}");
            let rest = drain(&mut q, 1000);
            assert_eq!(&rest[..2], &[0x8040, 0x8020], "extra {extra}");
            assert_eq!(rest.len() as u64, 2 + extra, "extra {extra}: each once");
            assert_eq!(q.entries(), 0);
        }
    }

    /// The single FIFO this replaces (`paced_slots` + `paced_set`, drain without active windows).
    #[derive(Default)]
    struct OldFifo {
        q: std::collections::VecDeque<u64>,
        set: std::collections::HashSet<u64>,
    }

    impl OldFifo {
        fn push(&mut self, a: u64) {
            if self.set.insert(a) {
                self.q.push_back(a);
            }
        }
        fn drain(&mut self, budget: usize) -> Vec<u64> {
            let mut out = Vec::new();
            while out.len() < budget {
                let Some(a) = self.q.pop_front() else { break };
                if self.set.remove(&a) {
                    out.push(a);
                }
            }
            out
        }
    }

    /// One class (as every slot is while no window is active and sizes agree): pushes, repeats,
    /// removals and drains of any budget give exactly the old FIFO's output.
    #[test]
    fn one_class_behaves_as_the_old_fifo_283() {
        for class in [URGENT, HIGH, NORMAL, LOW] {
            let (mut old, mut new) = (OldFifo::default(), PacedSlots::default());
            let mut x = 0x2545_f491_4f6c_dd1du64;
            let mut next_addr = 0u64;
            let mut queued: Vec<u64> = Vec::new();
            for _ in 0..20_000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                match x % 8 {
                    0..=3 => {
                        next_addr += 32;
                        old.push(next_addr);
                        new.push(next_addr, class);
                        queued.push(next_addr);
                    }
                    4 if !queued.is_empty() => {
                        let a = queued[(x >> 8) as usize % queued.len()];
                        old.push(a);
                        new.push(a, class);
                    }
                    5 if !queued.is_empty() => {
                        let a = queued.swap_remove((x >> 8) as usize % queued.len());
                        assert_eq!(old.set.remove(&a), new.remove(&a));
                    }
                    _ => {
                        let budget = (x >> 8) as usize % 6;
                        let got = drain(&mut new, budget);
                        assert_eq!(old.drain(budget), got);
                        queued.retain(|a| !got.contains(a));
                    }
                }
                assert_eq!(old.set.len(), new.len());
            }
        }
    }
}

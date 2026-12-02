//! Bounded retries. What failed for a cause that can pass (a texture refill refused because part
//! of its memory is not umem's yet, a slot whose view could not be made) is tried again one tick
//! later, then after 2, 4, ... up to [`MAX_WAIT`] ticks, for as long as it keeps failing. A tick
//! is a present (`VulkanBackend::frame_no`). One definition for the texture watch
//! (`texwatch::TexWatch::refused`) and the slot writes (`slotwrite::Exit::Retry`): before it, a
//! refused refill was dropped from the dirty set and a slot nulled on a failure kept its words in
//! live's slot cache, so neither was ever tried again (audit A1, A2), while the refusals that did
//! come again came at every write report (~2,000 a second in high-write scenes).

use crate::fx::HashMap;
use std::collections::BTreeSet;

/// The longest wait between two tries, in ticks: about 3 s at 20 presents a second.
pub const MAX_WAIT: u64 = 64;

/// The wait after `tries` failures in a row: 1, 2, 4, ... [`MAX_WAIT`] ticks.
pub fn wait_after(tries: u32) -> u64 {
    (1u64 << tries.saturating_sub(1).min(63)).min(MAX_WAIT)
}

#[derive(Default)]
pub struct Backoff {
    /// key -> (the tick of its next try, the tries that failed so far).
    of: HashMap<u64, (u64, u32)>,
    /// (the tick of the next try, key) of the keys whose try is not handed out yet ([`Backoff::due`]).
    queue: BTreeSet<(u64, u64)>,
    bloom: u64,
    now: u64,
}

impl Backoff {
    #[inline(always)]
    fn bit(key: u64) -> u64 {
        1u64 << ((key.wrapping_shr(5) ^ key.wrapping_shr(17)) & 63)
    }

    /// The clock is at `now` (for a user that fails keys between its calls of [`Backoff::due`]).
    pub fn clock(&mut self, now: u64) {
        self.now = self.now.max(now);
    }

    /// `key` failed (again): its next try is scheduled. The tries that failed so far.
    pub fn failed(&mut self, key: u64) -> u32 {
        self.bloom |= Self::bit(key);
        let e = self.of.entry(key).or_insert((0, 0));
        self.queue.remove(&(e.0, key));
        e.1 += 1;
        e.0 = self.now + wait_after(e.1);
        self.queue.insert((e.0, key));
        e.1
    }

    /// `key` is to be looked at again in `ticks` ticks, without counting a failure (a texture filled
    /// from the part of its memory that is mapped: read again later, `TexWatch::partial`).
    pub fn after(&mut self, key: u64, ticks: u64) {
        self.bloom |= Self::bit(key);
        let e = self.of.entry(key).or_insert((0, 0));
        self.queue.remove(&(e.0, key));
        e.0 = self.now + ticks.max(1);
        self.queue.insert((e.0, key));
    }

    /// `key` went through, or is gone: forgotten. The tries that had failed, if any.
    #[inline]
    pub fn done(&mut self, key: u64) -> Option<u32> {
        if (self.bloom & Self::bit(key)) == 0 {
            return None;
        }
        let (due, tries) = self.of.remove(&key)?;
        self.queue.remove(&(due, key));
        if self.of.is_empty() {
            self.bloom = 0;
        }
        Some(tries)
    }

    /// The clock is at `now`: the keys whose try is due, each handed out once (a key keeps its
    /// count until [`Backoff::done`] or its next [`Backoff::failed`]).
    pub fn due(&mut self, now: u64) -> Vec<u64> {
        self.now = self.now.max(now);
        let mut out = vec![];
        while let Some(&(due, key)) = self.queue.first() {
            if due > self.now {
                break;
            }
            self.queue.remove(&(due, key));
            out.push(key);
        }
        out
    }

    /// Whether `key` waits for a try that is not due yet.
    pub fn waits(&self, key: u64) -> bool {
        self.of.get(&key).is_some_and(|&(due, _)| due > self.now)
    }

    /// Something changed for `key` while it waits (its memory was written): its try comes with
    /// the next tick at the latest, so a key that changes every tick is tried once a tick.
    pub fn hurry(&mut self, key: u64) {
        let soon = self.now + 1;
        if let Some(e) = self.of.get_mut(&key).filter(|e| e.0 > soon) {
            self.queue.remove(&(e.0, key));
            e.0 = soon;
            self.queue.insert((soon, key));
        }
    }

    /// The keys that failed and did not go through since.
    pub fn len(&self) -> usize {
        self.of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_looked_at_later_comes_due_once_without_a_failure() {
        let mut b = Backoff::default();
        b.after(5, 30);
        assert!(b.waits(5) && b.due(29).is_empty());
        assert_eq!(b.due(30), vec![5]);
        assert_eq!(b.done(5), Some(0));
    }

    #[test]
    fn the_wait_doubles_up_to_the_cap() {
        let waits: Vec<u64> = (1..=9).map(wait_after).collect();
        assert_eq!(waits, [1, 2, 4, 8, 16, 32, 64, 64, 64]);
        assert_eq!(wait_after(u32::MAX), MAX_WAIT);
    }

    #[test]
    fn a_failed_key_comes_due_once_and_later_each_time() {
        let mut b = Backoff::default();
        assert_eq!(b.failed(7), 1);
        assert!(b.waits(7));
        assert!(b.due(0).is_empty());
        assert_eq!(b.due(1), vec![7]);
        // Handed out once; it stays known until it goes through or fails again.
        assert!(b.due(1).is_empty() && !b.waits(7) && b.len() == 1);
        assert_eq!(b.failed(7), 2);
        assert!(b.due(2).is_empty());
        assert_eq!(b.due(3), vec![7]);
        assert_eq!(b.failed(7), 3);
        assert_eq!(b.due(6), Vec::<u64>::new());
        assert_eq!(b.due(7), vec![7]);
        assert_eq!(b.done(7), Some(3));
        assert!(b.is_empty() && b.due(1000).is_empty());
    }

    /// The bound the audit asked for: a key that fails for good costs one try per 64 ticks, not
    /// one per report.
    #[test]
    fn a_key_that_never_goes_through_is_tried_once_per_max_wait() {
        let mut b = Backoff::default();
        b.failed(1);
        let mut tries = 0;
        for tick in 1..=10 * MAX_WAIT + 127 {
            for k in b.due(tick) {
                tries += 1;
                b.failed(k);
            }
        }
        // 7 tries in the first 127 ticks (1 + 2 + ... + 64), then one every 64.
        assert_eq!(tries, 7 + 10);
    }

    #[test]
    fn a_change_brings_the_try_to_the_next_tick_but_not_sooner() {
        let mut b = Backoff::default();
        for _ in 0..6 {
            b.failed(3);
        }
        assert!(b.due(1).is_empty());
        b.hurry(3);
        b.hurry(3);
        assert!(b.due(1).is_empty(), "at most one try a tick");
        assert_eq!(b.due(2), vec![3]);
        // Unknown and already-due keys are left alone.
        b.hurry(3);
        b.hurry(99);
        assert!(b.due(3).is_empty() && b.len() == 1);
    }

    #[test]
    fn a_failure_counts_from_the_clock_not_from_the_last_due() {
        let mut b = Backoff::default();
        b.clock(40);
        b.failed(1);
        assert!(b.due(40).is_empty());
        assert_eq!(b.due(41), vec![1]);
        // The clock never runs backwards.
        b.clock(3);
        b.failed(1);
        assert!(b.due(42).is_empty());
        assert_eq!(b.due(43), vec![1]);
    }

    #[test]
    fn done_forgets_a_waiting_key() {
        let mut b = Backoff::default();
        b.failed(5);
        assert_eq!(b.done(5), Some(1));
        assert_eq!(b.done(5), None);
        assert!(b.due(100).is_empty());
    }
}

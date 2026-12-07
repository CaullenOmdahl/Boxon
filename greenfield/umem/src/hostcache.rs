//! Lock-free monotonic cache of registered `host_range` `(start, end)` intervals.

use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

/// Fixed 16-slot monotonic atomic `(start, end)` cache for `Memory::host_range`.
/// `start == 0` marks an empty slot; `end` is stored before `start` (`Release`) and `start` is
/// loaded before `end` (`Acquire`), so any reader observing `start != 0` sees a valid `[start, end)`.
pub(crate) struct HostCache([(AtomicUsize, AtomicUsize); 16]);

impl HostCache {
    pub(crate) const fn new() -> Self {
        Self([const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 16])
    }

    #[inline]
    pub(crate) fn contains(&self, at: usize, len: u64) -> bool {
        let Ok(len) = usize::try_from(len) else { return false };
        let Some(end) = at.checked_add(len) else { return false };
        for (s, e) in &self.0 {
            let cs = s.load(Acquire);
            if cs != 0 && at >= cs && e.load(Acquire) >= end {
                return true;
            }
        }
        false
    }

    /// Updates an empty or subsumed slot under the `Memory::state` lock.
    pub(crate) fn insert(&self, ms: usize, me: usize) {
        if ms == 0 {
            return;
        }
        let mut empty = None;
        let mut subsumed = None;
        for (i, (s, e)) in self.0.iter().enumerate() {
            let cs = s.load(Relaxed);
            if cs == 0 {
                empty.get_or_insert(i);
            } else {
                let ce = e.load(Relaxed);
                if cs <= ms && ce >= me {
                    return;
                }
                if ms <= cs && ce <= me {
                    subsumed.get_or_insert(i);
                }
            }
        }
        if let Some(i) = subsumed.or(empty) {
            self.0[i].1.store(me, Release);
            self.0[i].0.store(ms, Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HostCache;

    #[test]
    fn host_cache_hits_merges_wraps_and_overflows_cleanly() {
        let cache = HostCache::new();
        let mut st = crate::State::new();
        let w = 1usize << 41;
        assert!(!cache.contains(w, 0x10000));
        let (ms, me) = st.add_host(w, 0x10000);
        cache.insert(ms, me);
        assert!(cache.contains(w, 0x10000));
        assert!(cache.contains(w + 0x1000, 0x4000));
        assert!(!cache.contains(w, 0x20000));
        assert!(!cache.contains(usize::MAX - 0x1000, 0x2000));
        assert!(!cache.contains(w, u64::MAX));
        let (ms, me) = st.add_host(w + 0x10000, 0x10000);
        cache.insert(ms, me);
        assert!(cache.contains(w, 0x20000));
        assert_eq!(cache.0[1].0.load(std::sync::atomic::Ordering::Relaxed), 0, "subsumed slot 0 reused");
        for i in 1usize..20 {
            let start = w + i * 0x100_0000;
            let (ms, me) = st.add_host(start, 0x10000);
            cache.insert(ms, me);
        }
        assert!(cache.contains(w, 0x20000));
        assert!(cache.contains(w + 15 * 0x100_0000, 0x10000));
        assert!(!cache.contains(w + 19 * 0x100_0000, 0x10000), "17th+ disjoint range misses fast path");
        assert!(st.in_host(w + 19 * 0x100_0000, 0x10000), "still recorded in State::host");
    }
}

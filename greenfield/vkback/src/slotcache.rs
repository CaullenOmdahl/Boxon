//! The words each descriptor slot last resolved to a view with (live's slot cache), by address.
//!
//! A hash map of slot addresses cost a cache miss per lookup, about six million a second in the
//! world (live3-cpu p9: 29 % of the renderer thread in one load). Slots are 16 or 32 bytes apart
//! and a draw reads neighbouring ones, so the cache is paged: a 4 KiB page of title memory is one
//! array of 256 entries, and the last page used is kept at hand.

use crate::fx::FxMap;

const PAGE: u64 = 4096;
const STEP: u64 = 16;
const PER_PAGE: usize = (PAGE / STEP) as usize;

#[derive(Clone, Copy)]
pub(crate) struct FastSlot<T: Copy> {
    pub(crate) set: bool,
    pub(crate) val: T,
}

/// A value per slot address, paged (see the module). `T::default()` is "nothing".
pub struct Paged<T: Copy + Default + PartialEq> {
    pages: FxMap<u64, Box<[T; PER_PAGE]>>,
    /// Slots not on the 16-byte grid (none expected).
    odd: FxMap<u64, T>,
    last: Option<(u64, *mut [T; PER_PAGE])>,
    fast_start: u64,
    fast_bytes: u64,
    fast: Box<[FastSlot<T>]>,
}

/// Immutable `Send + Sync` snapshot of a [`Paged`] map (omits the `last` page cursor).
pub(crate) struct PagedSnap<'a, T: Copy + Default + PartialEq> {
    pages: &'a FxMap<u64, Box<[T; PER_PAGE]>>,
    odd: &'a FxMap<u64, T>,
    fast_start: u64,
    fast_bytes: u64,
    fast: &'a [FastSlot<T>],
}

#[inline(always)]
fn prefetch_fast<T: Copy>(fast_start: u64, fast_bytes: u64, fast: &[FastSlot<T>], addr: u64) {
    #[cfg(target_arch = "x86_64")]
    {
        let off = addr.wrapping_sub(fast_start);
        if off < fast_bytes {
            let i = (off >> 5) as usize;
            // SAFETY: `off < fast_bytes` and `fast.len() == fast_bytes >> 5`.
            unsafe {
                let p = fast.as_ptr().add(i).cast::<i8>();
                core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (fast_start, fast_bytes, fast, addr);
}

#[inline(always)]
fn holds_paged<T: Copy + Default + PartialEq>(
    pages: &FxMap<u64, Box<[T; PER_PAGE]>>,
    odd: &FxMap<u64, T>,
    addr: u64,
    words: T,
) -> bool {
    if addr % STEP != 0 {
        return odd.get(&addr) == Some(&words);
    }
    let i = ((addr % PAGE) / STEP) as usize;
    pages.get(&(addr / PAGE)).is_some_and(|p| p[i] == words)
}

impl<T: Copy + Default + PartialEq> PagedSnap<'_, T> {
    #[inline(always)]
    pub(crate) fn fast_holds(&self, addr: u64, words: T) -> (bool, Option<u32>) {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            let e = unsafe { *self.fast.get_unchecked(i) };
            return (e.set && e.val == words, Some(i as u32));
        }
        (holds_paged(self.pages, self.odd, addr, words), None)
    }

    #[inline(always)]
    pub(crate) fn prefetch(&self, addr: u64) {
        prefetch_fast(self.fast_start, self.fast_bytes, self.fast, addr);
    }
}

impl<T: Copy + Default + PartialEq> Default for Paged<T> {
    fn default() -> Self {
        Paged {
            pages: Default::default(),
            odd: Default::default(),
            last: None,
            fast_start: 0,
            fast_bytes: 0,
            fast: Box::default(),
        }
    }
}

// SAFETY: `last` points into a box owned by `pages`; the map is used by one thread at a time.
unsafe impl<T: Copy + Default + PartialEq + Send> Send for Paged<T> {}

/// The slot cache: the words each slot last resolved to a view with.
pub type SlotCache = Paged<[u32; 3]>;

impl<T: Copy + Default + PartialEq> Paged<T> {
    /// Installs a flat O(1) array for 32-byte view-heap slots in `[start, end)`, preserving any
    /// existing entries across transitions.
    pub fn set_fast_range(&mut self, start: u64, end: u64) {
        if start == 0 || end <= start || (start & 31) != 0 || (end & 31) != 0 {
            return;
        }
        let bytes = end - start;
        let count = (bytes >> 5) as usize;
        if count == 0 || count > 4_194_304 {
            return;
        }
        if self.fast_start == start && self.fast_bytes == bytes {
            return;
        }
        let def = T::default();
        if !self.fast.is_empty() {
            let old_start = self.fast_start;
            let old = std::mem::take(&mut self.fast);
            self.fast_start = 0;
            self.fast_bytes = 0;
            for (idx, e) in old.iter().copied().enumerate() {
                if e.set {
                    let addr = old_start + ((idx as u64) << 5);
                    self.insert_slow(addr, e.val);
                }
            }
        }
        let mut flat = vec![FastSlot { set: false, val: def }; count].into_boxed_slice();
        for (&page, arr) in &mut self.pages {
            let base = page * PAGE;
            if base + PAGE <= start || base >= end {
                continue;
            }
            for (j, slot) in arr.iter_mut().enumerate() {
                let addr = base + (j as u64) * STEP;
                if addr >= start && addr < end && (addr & 31) == 0 && *slot != def {
                    flat[((addr - start) >> 5) as usize] = FastSlot { set: true, val: *slot };
                    *slot = def;
                }
            }
        }
        self.last = None;
        self.fast_start = start;
        self.fast_bytes = bytes;
        self.fast = flat;
    }

    #[inline]
    fn page(&mut self, page: u64, make: bool) -> Option<&mut [T; PER_PAGE]> {
        if let Some((p, ptr)) = self.last {
            if p == page {
                // SAFETY: boxes in `pages` are not moved or freed while `last` names them.
                return Some(unsafe { &mut *ptr });
            }
        }
        let b = if make { self.pages.entry(page).or_insert_with(|| Box::new([T::default(); PER_PAGE])) } else { self.pages.get_mut(&page)? };
        let ptr: *mut [T; PER_PAGE] = &mut **b;
        self.last = Some((page, ptr));
        // SAFETY: as above.
        Some(unsafe { &mut *ptr })
    }

    fn insert_slow(&mut self, addr: u64, words: T) {
        if addr % STEP != 0 {
            self.odd.insert(addr, words);
            return;
        }
        let i = ((addr % PAGE) / STEP) as usize;
        if let Some(p) = self.page(addr / PAGE, true) {
            p[i] = words;
        }
    }

    /// Read-only view of the flat view-heap slot cache for parallel Stage 1 pre-scanning.
    #[inline(always)]
    pub(crate) fn fast_view(&self) -> (u64, u64, &[FastSlot<T>]) {
        (self.fast_start, self.fast_bytes, &self.fast)
    }

    /// Immutable `Send + Sync` snapshot of the whole slot cache for scoped worker threads.
    #[inline]
    pub(crate) fn snap(&self) -> PagedSnap<'_, T> {
        PagedSnap {
            pages: &self.pages,
            odd: &self.odd,
            fast_start: self.fast_start,
            fast_bytes: self.fast_bytes,
            fast: &self.fast,
        }
    }

    /// Whether `words` are what the slot at `addr` holds in the cache, and its flat slot index if
    /// `addr` lies in the active fast view-heap range.
    #[inline(always)]
    pub fn fast_holds(&mut self, addr: u64, words: T) -> (bool, Option<u32>) {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            let e = unsafe { *self.fast.get_unchecked(i) };
            return (e.set && e.val == words, Some(i as u32));
        }
        (self.holds_slow(addr, words), None)
    }

    /// Whether `words` are what the slot at `addr` holds in the cache. (Words of all zeros are
    /// never cached: a view's first word is its tag.)
    #[inline]
    pub fn holds(&mut self, addr: u64, words: T) -> bool {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            let e = unsafe { *self.fast.get_unchecked(i) };
            return e.set && e.val == words;
        }
        self.holds_slow(addr, words)
    }

    #[inline]
    fn holds_slow(&mut self, addr: u64, words: T) -> bool {
        if addr % STEP != 0 {
            return self.odd.get(&addr) == Some(&words);
        }
        let i = ((addr % PAGE) / STEP) as usize;
        self.page(addr / PAGE, false).is_some_and(|p| p[i] == words)
    }

    #[inline]
    pub fn insert(&mut self, addr: u64, words: T) {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            unsafe { *self.fast.get_unchecked_mut(i) = FastSlot { set: true, val: words } };
            return;
        }
        self.insert_slow(addr, words);
    }

    /// Prefetches the fast-slot cache line for `addr` into L1 (`x86_64` hint; no-op elsewhere).
    #[inline(always)]
    pub fn prefetch(&self, addr: u64) {
        prefetch_fast(self.fast_start, self.fast_bytes, &self.fast, addr);
    }

    /// Inserts using a `fast_idx` already computed by [`Paged::fast_holds`].
    #[inline(always)]
    pub fn insert_at(&mut self, addr: u64, fast_idx: Option<u32>, words: T) {
        if let Some(idx) = fast_idx {
            let i = idx as usize;
            if i < self.fast.len() {
                // SAFETY: `i < self.fast.len()` checked just above. Avoid dirtying clean L3 lines
                // when `view_addr` / `slot_cache` already holds `(true, words)`.
                unsafe {
                    let slot = self.fast.get_unchecked_mut(i);
                    if !slot.set || slot.val != words {
                        *slot = FastSlot { set: true, val: words };
                    }
                }
                return;
            }
        }
        self.insert_slow(addr, words);
    }

    /// Shared read-only lookup (`&self`, safe across worker threads) without mutating `last`.
    #[inline]
    pub fn get_shared(&self, addr: u64) -> T {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            let e = unsafe { *self.fast.get_unchecked(i) };
            return if e.set { e.val } else { T::default() };
        }
        if addr % STEP != 0 {
            return self.odd.get(&addr).copied().unwrap_or_default();
        }
        let i = ((addr % PAGE) / STEP) as usize;
        self.pages.get(&(addr / PAGE)).map_or(T::default(), |p| p[i])
    }

    #[inline]
    pub fn remove(&mut self, addr: u64) {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            unsafe { *self.fast.get_unchecked_mut(i) = FastSlot { set: false, val: T::default() } };
            return;
        }
        if addr % STEP != 0 {
            self.odd.remove(&addr);
            return;
        }
        let i = ((addr % PAGE) / STEP) as usize;
        if let Some(p) = self.page(addr / PAGE, false) {
            p[i] = T::default();
        }
    }

    /// The value at `addr` (`T::default()` when none).
    #[inline]
    pub fn get(&mut self, addr: u64) -> T {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            let e = unsafe { *self.fast.get_unchecked(i) };
            return if e.set { e.val } else { T::default() };
        }
        if addr % STEP != 0 {
            return self.odd.get(&addr).copied().unwrap_or_default();
        }
        let i = ((addr % PAGE) / STEP) as usize;
        self.page(addr / PAGE, false).map_or(T::default(), |p| p[i])
    }
}

/// One bit per view-heap slot index below a fixed count. A `HashSet<u32>` of up to 2^21 indices
/// was 13 % of the renderer thread in the world (perf-2 p3: `buffer_slots.remove` in every
/// `write_view`, ~53,000 a frame, a cache miss each); this is 256 KiB for 2^21 slots, paired
/// with a 4 KiB L1-resident summary bitset (`1` bit per 64-slot word) so sparse checks skip
/// the 256 KiB array on a zero word.
pub struct SlotBits {
    words: Box<[u64]>,
    summary: Box<[u64]>,
}

impl SlotBits {
    pub fn new(count: u64) -> Self {
        let word_count = count.div_ceil(64) as usize;
        let summary_count = word_count.div_ceil(64);
        SlotBits {
            words: vec![0u64; word_count].into_boxed_slice(),
            summary: vec![0u64; summary_count].into_boxed_slice(),
        }
    }

    /// Number of addressable slot bits in this bitset.
    #[inline(always)]
    pub(crate) fn bit_cap(&self) -> u64 {
        (self.words.len() as u64) * 64
    }

    /// Sets bit `index`; indices past the count are ignored (callers check against it first).
    #[inline]
    pub fn insert(&mut self, index: u32) {
        let w_idx = (index / 64) as usize;
        if let Some(w) = self.words.get_mut(w_idx) {
            let m = 1 << (index % 64);
            if *w & m == 0 {
                *w |= m;
                self.summary[w_idx / 64] |= 1 << (w_idx % 64);
            }
        }
    }

    /// Whether bit `index` is set.
    #[inline]
    pub fn contains(&self, index: u32) -> bool {
        let w_idx = (index / 64) as usize;
        let Some(&s) = self.summary.get(w_idx / 64) else {
            return false;
        };
        if s & (1 << (w_idx % 64)) == 0 {
            return false;
        }
        self.words[w_idx] & (1 << (index % 64)) != 0
    }

    /// Clears bit `index` and says whether it was set.
    #[inline]
    pub fn remove(&mut self, index: u32) -> bool {
        let w_idx = (index / 64) as usize;
        let Some(&s) = self.summary.get(w_idx / 64) else {
            return false;
        };
        if s & (1 << (w_idx % 64)) == 0 {
            return false;
        }
        let w = &mut self.words[w_idx];
        let m = 1 << (index % 64);
        if *w & m == 0 {
            return false;
        }
        *w &= !m;
        if *w == 0 {
            self.summary[w_idx / 64] &= !(1 << (w_idx % 64));
        }
        true
    }
}

#[cfg(test)]
mod bits_tests {
    use super::SlotBits;

    #[test]
    fn insert_remove() {
        let mut b = SlotBits::new(1 << 21);
        assert!(!b.remove(5));
        b.insert(5);
        assert!(b.contains(5) && !b.contains(4) && !b.contains(1 << 21));
        b.insert((1 << 21) - 1);
        b.insert(1 << 21); // past the count: ignored
        assert!(b.remove(5));
        assert!(!b.remove(5));
        assert!(b.remove((1 << 21) - 1));
        assert!(!b.remove(1 << 21));
    }

    #[test]
    fn summary_clears_across_words() {
        let mut b = SlotBits::new(8192);
        // Same summary word (summary[0]), different data words (word 0, word 1, word 63).
        b.insert(3);
        b.insert(65);
        b.insert(63 * 64 + 7);
        assert!(b.summary[0] != 0);
        assert!(b.contains(3) && b.contains(65) && b.contains(63 * 64 + 7));
        assert!(!b.contains(129));
        assert!(b.remove(65));
        assert!(!b.contains(65));
        assert!(b.contains(3) && b.contains(63 * 64 + 7));
        assert!(b.remove(3));
        assert!(b.remove(63 * 64 + 7));
        assert_eq!(b.summary[0], 0);
        assert!(!b.remove(3));
    }

    #[test]
    fn fast_range_migrates_and_serves_slots() {
        let mut c: super::SlotCache = Default::default();
        let h1 = 0x1_0000_0000u64;
        let h1_end = h1 + 64 * 32;
        let h2 = 0x2_0000_0000u64;
        let h2_end = h2 + 64 * 32;
        // Pre-populate before set_fast_range, plus an unaligned (16-byte) slot.
        c.insert(h1 + 32 * 5, [1, 2, 3]);
        c.insert(h1 + 16, [4, 5, 6]);
        c.set_fast_range(h1, h1_end);
        assert_eq!(c.fast_holds(h1 + 32 * 5, [1, 2, 3]), (true, Some(5)));
        assert_eq!(c.fast_holds(h1 + 32 * 6, [0, 0, 0]), (false, Some(6)));
        assert_eq!(c.fast_holds(h1 + 16, [4, 5, 6]), (true, None));
        c.insert(h1 + 32 * 7, [0, 0, 0]);
        assert_eq!(c.fast_holds(h1 + 32 * 7, [0, 0, 0]), (true, Some(7)));
        // Transition to h2 migrates h1 entries back to pages; switching back preserves them.
        c.set_fast_range(h2, h2_end);
        c.insert(h2 + 32 * 2, [9, 8, 7]);
        assert_eq!(c.get(h1 + 32 * 5), [1, 2, 3]);
        assert!(c.holds(h1 + 32 * 5, [1, 2, 3]));
        c.remove(h1 + 32 * 5);
        assert_eq!(c.get(h1 + 32 * 5), [0, 0, 0]);
        assert_eq!(c.fast_holds(h2 + 32 * 2, [9, 8, 7]), (true, Some(2)));
    }
}

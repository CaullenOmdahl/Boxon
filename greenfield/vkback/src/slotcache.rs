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

const MAX_FAST_SLOTS: usize = 4_194_304;
const MAX_EXTRA_FAST: usize = 8;

#[derive(Clone, Copy)]
pub(crate) struct FastSlot<T: Copy> {
    pub(crate) set: bool,
    pub(crate) val: T,
}

pub(crate) struct FastRange<T: Copy> {
    start: u64,
    bytes: u64,
    slots: Box<[FastSlot<T>]>,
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
    extra_fast: Vec<FastRange<T>>,
    last_ranges: Vec<(u64, u64, u32)>,
    last_ranges_set: bool,
}

/// Immutable `Send + Sync` snapshot of a [`Paged`] map (omits the `last` page cursor).
pub(crate) struct PagedSnap<'a, T: Copy + Default + PartialEq> {
    pages: &'a FxMap<u64, Box<[T; PER_PAGE]>>,
    odd: &'a FxMap<u64, T>,
    fast_start: u64,
    fast_bytes: u64,
    fast: &'a [FastSlot<T>],
    extra_fast: &'a [FastRange<T>],
}

#[inline(always)]
fn prefetch_flat<T: Copy>(start: u64, bytes: u64, slots: &[FastSlot<T>], addr: u64) -> bool {
    let off = addr.wrapping_sub(start);
    if off < bytes {
        #[cfg(target_arch = "x86_64")]
        {
            let i = (off >> 5) as usize;
            // SAFETY: `off < bytes` and `slots.len() == bytes >> 5`.
            unsafe {
                let p = slots.as_ptr().add(i).cast::<i8>();
                core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (slots, addr);
        return true;
    }
    false
}

#[inline(always)]
fn prefetch_fast<T: Copy>(fast_start: u64, fast_bytes: u64, fast: &[FastSlot<T>], extra: &[FastRange<T>], addr: u64) {
    if prefetch_flat(fast_start, fast_bytes, fast, addr) {
        return;
    }
    for r in extra {
        if prefetch_flat(r.start, r.bytes, &r.slots, addr) {
            return;
        }
    }
}

#[inline(always)]
fn flat_get<T: Copy>(start: u64, bytes: u64, slots: &[FastSlot<T>], addr: u64) -> Option<FastSlot<T>> {
    let off = addr.wrapping_sub(start);
    if off < bytes && (off & 31) == 0 {
        let i = (off >> 5) as usize;
        // SAFETY: `off < bytes` and `slots.len() == bytes >> 5`.
        return Some(unsafe { *slots.get_unchecked(i) });
    }
    None
}

#[inline(always)]
fn holds_paged<T: Copy + Default + PartialEq>(
    pages: &FxMap<u64, Box<[T; PER_PAGE]>>,
    odd: &FxMap<u64, T>,
    addr: u64,
    words: T,
) -> bool {
    if !addr.is_multiple_of(STEP) {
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
        for r in self.extra_fast {
            if let Some(e) = flat_get(r.start, r.bytes, &r.slots, addr) {
                return (e.set && e.val == words, None);
            }
        }
        (holds_paged(self.pages, self.odd, addr, words), None)
    }

    #[inline(always)]
    pub(crate) fn prefetch(&self, addr: u64) {
        prefetch_fast(self.fast_start, self.fast_bytes, self.fast, self.extra_fast, addr);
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
            extra_fast: Vec::new(),
            last_ranges: Vec::new(),
            last_ranges_set: false,
        }
    }
}

// SAFETY: `last` points into a box owned by `pages`; the map is used by one thread at a time.
unsafe impl<T: Copy + Default + PartialEq + Send> Send for Paged<T> {}

/// The slot cache: the words each slot last resolved to a view with.
pub type SlotCache = Paged<[u32; 3]>;

impl<T: Copy + Default + PartialEq> Paged<T> {
    /// Installs a flat O(1) array for 32-byte view-heap slots in `[start, end)` at slot base 0,
    /// preserving any existing entries across transitions.
    pub fn set_fast_range(&mut self, start: u64, end: u64) {
        self.set_fast_heaps(&[(start, end, 0)]);
    }

    /// Installs flat O(1) arrays for the largest 32-byte view-heap range (treated as base 0) plus
    /// secondary non-overlapping ranges, preserving any existing entries across transitions.
    pub fn set_fast_ranges(&mut self, ranges: &[(u64, u64)]) {
        let mut sorted: Vec<(u64, u64)> = ranges
            .iter()
            .copied()
            .filter(|&(start, end)| start != 0 && end > start && (start & 31) == 0 && (end & 31) == 0)
            .collect();
        sorted.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
        let primary = sorted.first().copied();
        let heaps: Vec<(u64, u64, u32)> = ranges
            .iter()
            .copied()
            .map(|(s, e)| (s, e, if Some((s, e)) == primary { 0 } else { 1 }))
            .collect();
        self.set_fast_heaps(&heaps);
    }

    /// Installs flat O(1) arrays for `(start, end, base)` view heaps. Only a heap with `base == 0`
    /// may occupy `self.fast` (whose relative index is returned as `Some(slot_idx)` by
    /// [`Paged::fast_holds`]); all `base != 0` heaps go into `extra_fast` (`fast_holds -> None`).
    pub fn set_fast_heaps(&mut self, heaps: &[(u64, u64, u32)]) {
        if self.last_ranges_set && self.last_ranges.as_slice() == heaps {
            return;
        }
        let mut valid: Vec<(u64, u64, u32)> = heaps
            .iter()
            .copied()
            .filter(|&(start, end, _)| {
                start != 0 && end > start && (start & 31) == 0 && (end & 31) == 0 && {
                    let count = ((end - start) >> 5) as usize;
                    count > 0 && count <= MAX_FAST_SLOTS
                }
            })
            .collect();
        valid.sort_unstable_by(|a, b| {
            (a.2 != 0)
                .cmp(&(b.2 != 0))
                .then_with(|| (b.1 - b.0).cmp(&(a.1 - a.0)))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut primary: Option<(u64, u64)> = None;
        let mut selected_extra: Vec<(u64, u64)> = Vec::with_capacity(MAX_EXTRA_FAST);
        let mut extra_slots = 0usize;
        for (start, end, base) in valid {
            let overlaps_prim = primary.is_some_and(|(ps, pe)| start < pe && end > ps);
            if overlaps_prim || selected_extra.iter().any(|&(s, e)| start < e && end > s) {
                continue;
            }
            if primary.is_none() && base == 0 {
                primary = Some((start, end));
            } else {
                let count = ((end - start) >> 5) as usize;
                if selected_extra.len() >= MAX_EXTRA_FAST || extra_slots + count > MAX_FAST_SLOTS {
                    continue;
                }
                extra_slots += count;
                selected_extra.push((start, end));
            }
        }

        let (p_start, p_end) = primary.unwrap_or((0, 0));
        let p_bytes = p_end - p_start;
        let extra_matches = self.extra_fast.len() == selected_extra.len()
            && self
                .extra_fast
                .iter()
                .zip(&selected_extra)
                .all(|(cur, &(s, e))| cur.start == s && cur.bytes == e - s);
        if self.fast_start == p_start && self.fast_bytes == p_bytes && extra_matches {
            self.last_ranges.clear();
            self.last_ranges.extend_from_slice(heaps);
            self.last_ranges_set = true;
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
                    self.insert_slow(old_start + ((idx as u64) << 5), e.val);
                }
            }
        }
        for r in std::mem::take(&mut self.extra_fast) {
            for (idx, e) in r.slots.iter().copied().enumerate() {
                if e.set {
                    self.insert_slow(r.start + ((idx as u64) << 5), e.val);
                }
            }
        }

        let mut flat = if p_bytes > 0 {
            vec![FastSlot { set: false, val: def }; (p_bytes >> 5) as usize].into_boxed_slice()
        } else {
            Box::default()
        };
        let mut extra: Vec<FastRange<T>> = selected_extra
            .iter()
            .map(|&(s, e)| {
                let bytes = e - s;
                FastRange {
                    start: s,
                    bytes,
                    slots: vec![FastSlot { set: false, val: def }; (bytes >> 5) as usize].into_boxed_slice(),
                }
            })
            .collect();

        if p_bytes > 0 || !extra.is_empty() {
            for (&page, arr) in &mut self.pages {
                let base = page * PAGE;
                let page_end = base + PAGE;
                let hits_prim = p_bytes > 0 && base < p_end && page_end > p_start;
                if !hits_prim && !selected_extra.iter().any(|&(s, e)| base < e && page_end > s) {
                    continue;
                }
                for (j, slot) in arr.iter_mut().enumerate() {
                    let addr = base + (j as u64) * STEP;
                    if (addr & 31) != 0 || *slot == def {
                        continue;
                    }
                    if p_bytes > 0 && addr >= p_start && addr < p_end {
                        flat[((addr - p_start) >> 5) as usize] = FastSlot { set: true, val: *slot };
                        *slot = def;
                    } else if let Some(r) = extra.iter_mut().find(|r| addr >= r.start && addr < r.start + r.bytes) {
                        r.slots[((addr - r.start) >> 5) as usize] = FastSlot { set: true, val: *slot };
                        *slot = def;
                    }
                }
            }
        }

        self.last = None;
        self.fast_start = p_start;
        self.fast_bytes = p_bytes;
        self.fast = flat;
        self.extra_fast = extra;
        self.last_ranges.clear();
        self.last_ranges.extend_from_slice(heaps);
        self.last_ranges_set = true;
    }

    /// Purges all cached entries in `[start, end)` when a descriptor heap is created or destroyed.
    pub fn clear_range(&mut self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let def = T::default();
        if self.fast_bytes > 0 {
            let f_end = self.fast_start + self.fast_bytes;
            let lo = start.max(self.fast_start);
            let hi = end.min(f_end);
            if lo < hi {
                let i0 = ((lo - self.fast_start) >> 5) as usize;
                let i1 = ((hi - self.fast_start).div_ceil(32)) as usize;
                let end_i = i1.min(self.fast.len());
                if i0 < end_i {
                    self.fast[i0..end_i].fill(FastSlot { set: false, val: def });
                }
            }
        }
        for r in &mut self.extra_fast {
            let r_end = r.start + r.bytes;
            let lo = start.max(r.start);
            let hi = end.min(r_end);
            if lo < hi {
                let i0 = ((lo - r.start) >> 5) as usize;
                let i1 = ((hi - r.start).div_ceil(32)) as usize;
                let end_i = i1.min(r.slots.len());
                if i0 < end_i {
                    r.slots[i0..end_i].fill(FastSlot { set: false, val: def });
                }
            }
        }
        if !self.odd.is_empty() {
            self.odd.retain(|&a, _| a < start || a >= end);
        }
        if !self.pages.is_empty() {
            self.last = None;
            let p0 = start / PAGE;
            let p1 = (end - 1) / PAGE;
            let span_pages = p1.saturating_sub(p0).saturating_add(1);
            if (self.pages.len() as u64) <= span_pages {
                self.pages.retain(|&page, arr| {
                    if page < p0 || page > p1 {
                        return true;
                    }
                    let base = page * PAGE;
                    if base >= start && base + PAGE <= end {
                        return false;
                    }
                    for (j, slot) in arr.iter_mut().enumerate() {
                        let a = base + (j as u64) * STEP;
                        if a >= start && a < end {
                            *slot = def;
                        }
                    }
                    true
                });
            } else {
                for page in p0..=p1 {
                    let base = page * PAGE;
                    if base >= start && base + PAGE <= end {
                        self.pages.remove(&page);
                    } else if let Some(arr) = self.pages.get_mut(&page) {
                        for (j, slot) in arr.iter_mut().enumerate() {
                            let a = base + (j as u64) * STEP;
                            if a >= start && a < end {
                                *slot = def;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Visits every set/non-default value stored in fast ranges, paged blocks, and odd addresses (`#194`).
    pub(crate) fn for_each_non_default(&self, mut f: impl FnMut(T)) {
        let def = T::default();
        for e in self.fast.iter() {
            if e.set && e.val != def {
                f(e.val);
            }
        }
        for r in &self.extra_fast {
            for e in r.slots.iter() {
                if e.set && e.val != def {
                    f(e.val);
                }
            }
        }
        for arr in self.pages.values() {
            for &v in arr.iter() {
                if v != def {
                    f(v);
                }
            }
        }
        for &v in self.odd.values() {
            if v != def {
                f(v);
            }
        }
    }

    #[inline]
    fn page(&mut self, page: u64, make: bool) -> Option<&mut [T; PER_PAGE]> {
        if let Some((p, ptr)) = self.last
            && p == page {
                // SAFETY: boxes in `pages` are not moved or freed while `last` names them.
                return Some(unsafe { &mut *ptr });
            }
        let b = if make { self.pages.entry(page).or_insert_with(|| Box::new([T::default(); PER_PAGE])) } else { self.pages.get_mut(&page)? };
        let ptr: *mut [T; PER_PAGE] = &mut **b;
        self.last = Some((page, ptr));
        // SAFETY: as above.
        Some(unsafe { &mut *ptr })
    }

    fn insert_slow(&mut self, addr: u64, words: T) {
        if !addr.is_multiple_of(STEP) {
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
            extra_fast: &self.extra_fast,
        }
    }

    #[inline(always)]
    fn extra_slot_mut(&mut self, addr: u64) -> Option<&mut FastSlot<T>> {
        for r in &mut self.extra_fast {
            let off = addr.wrapping_sub(r.start);
            if off < r.bytes && (off & 31) == 0 {
                let i = (off >> 5) as usize;
                // SAFETY: `off < r.bytes` and `r.slots.len() == r.bytes >> 5`.
                return Some(unsafe { r.slots.get_unchecked_mut(i) });
            }
        }
        None
    }

    /// Whether `words` are what the slot at `addr` holds in the cache, and its flat slot index if
    /// `addr` lies in the active primary fast view-heap range.
    #[inline(always)]
    pub fn fast_holds(&mut self, addr: u64, words: T) -> (bool, Option<u32>) {
        let off = addr.wrapping_sub(self.fast_start);
        if off < self.fast_bytes && (off & 31) == 0 {
            let i = (off >> 5) as usize;
            // SAFETY: `off < self.fast_bytes` and `self.fast.len() == self.fast_bytes >> 5`.
            let e = unsafe { *self.fast.get_unchecked(i) };
            return (e.set && e.val == words, Some(i as u32));
        }
        for r in &self.extra_fast {
            if let Some(e) = flat_get(r.start, r.bytes, &r.slots, addr) {
                return (e.set && e.val == words, None);
            }
        }
        (self.holds_slow(addr, words), None)
    }

    /// Whether `words` are what the slot at `addr` holds in the cache. (Words of all zeros are
    /// never cached: a view's first word is its tag.)
    #[inline]
    pub fn holds(&mut self, addr: u64, words: T) -> bool {
        self.fast_holds(addr, words).0
    }

    #[inline]
    fn holds_slow(&mut self, addr: u64, words: T) -> bool {
        if !addr.is_multiple_of(STEP) {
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
        if let Some(slot) = self.extra_slot_mut(addr) {
            if !slot.set || slot.val != words {
                *slot = FastSlot { set: true, val: words };
            }
            return;
        }
        self.insert_slow(addr, words);
    }

    /// Prefetches the fast-slot cache line for `addr` into L1 (`x86_64` hint; no-op elsewhere).
    #[inline(always)]
    pub fn prefetch(&self, addr: u64) {
        prefetch_fast(self.fast_start, self.fast_bytes, &self.fast, &self.extra_fast, addr);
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
        if let Some(slot) = self.extra_slot_mut(addr) {
            if !slot.set || slot.val != words {
                *slot = FastSlot { set: true, val: words };
            }
            return;
        }
        self.insert_slow(addr, words);
    }

    #[inline(always)]
    pub(crate) fn fast_len(&self) -> usize {
        self.fast.len()
    }

    #[inline(always)]
    pub(crate) fn fast_mut_ptr(&mut self) -> (*mut FastSlot<T>, usize) {
        (self.fast.as_mut_ptr(), self.fast.len())
    }

    #[inline(always)]
    pub(crate) unsafe fn write_fast_raw(ptr: *mut FastSlot<T>, idx: usize, val: T) {
        unsafe {
            let slot = &mut *ptr.add(idx);
            if !slot.set || slot.val != val {
                *slot = FastSlot { set: true, val };
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn clear_fast_raw(ptr: *mut FastSlot<T>, idx: usize) {
        unsafe {
            let slot = &mut *ptr.add(idx);
            if slot.set {
                *slot = FastSlot { set: false, val: T::default() };
            }
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn prefetch_fast_raw(ptr: *const FastSlot<T>, idx: usize) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let p = ptr.add(idx).cast::<i8>();
            core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (ptr, idx);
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
        for r in &self.extra_fast {
            if let Some(e) = flat_get(r.start, r.bytes, &r.slots, addr) {
                return if e.set { e.val } else { T::default() };
            }
        }
        if !addr.is_multiple_of(STEP) {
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
        if let Some(slot) = self.extra_slot_mut(addr) {
            *slot = FastSlot { set: false, val: T::default() };
            return;
        }
        if !addr.is_multiple_of(STEP) {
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
        for r in &self.extra_fast {
            if let Some(e) = flat_get(r.start, r.bytes, &r.slots, addr) {
                return if e.set { e.val } else { T::default() };
            }
        }
        if !addr.is_multiple_of(STEP) {
            return self.odd.get(&addr).copied().unwrap_or_default();
        }
        let i = ((addr % PAGE) / STEP) as usize;
        self.page(addr / PAGE, false).map_or(T::default(), |p| p[i])
    }
}

/// Allocates a non-overlapping `[base .. base + count)` slot partition inside `[0 .. cap)` for a
/// shader-visible `CBV_SRV_UAV` (`kind == 0`) descriptor heap. Placed or large primary heaps
/// prefer `base = 0`; smaller non-placed secondary heaps are placed in `[sec_floor .. cap)` so
/// they never collide with primary low slots (`0 .. sec_floor`), regardless of creation order.
pub(crate) fn alloc_view_heap_base(
    existing: impl IntoIterator<Item = (u32, u32)>,
    count: u32,
    placed: bool,
    sec_floor: u32,
    cap: u32,
) -> (u32, bool) {
    let mut spans: Vec<(u32, u32)> = existing
        .into_iter()
        .filter(|&(_, n)| n > 0)
        .map(|(b, n)| (b, b.saturating_add(n)))
        .collect();
    spans.sort_unstable_by_key(|&(b, _)| b);

    let floor = sec_floor.min(cap);
    let sec_room = cap.saturating_sub(floor);
    let prefer_zero = placed || count > sec_room;
    let first_fit = |from: u32, limit: u32| -> Option<u32> {
        let mut cand = from;
        for &(s, e) in &spans {
            if e <= cand {
                continue;
            }
            if cand.checked_add(count).is_some_and(|end| end <= s) {
                break;
            }
            cand = cand.max(e);
        }
        cand.checked_add(count).filter(|&end| end <= limit).map(|_| cand)
    };

    if prefer_zero {
        if let Some(b) = first_fit(0, cap) {
            return (b, false);
        }
    } else {
        if let Some(b) = first_fit(floor, cap) {
            return (b, false);
        }
        if let Some(b) = first_fit(0, cap) {
            return (b, false);
        }
    }
    (if prefer_zero { 0 } else { floor }, true)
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

    #[inline(always)]
    pub(crate) fn words_len(&self) -> usize {
        self.words.len()
    }

    #[inline(always)]
    pub(crate) fn raw_mut_parts(&mut self) -> (*mut u64, usize, *mut u64) {
        (self.words.as_mut_ptr(), self.words.len(), self.summary.as_mut_ptr())
    }

    /// Sets bit `index` in a caller-exclusive `(index >> 12)` summary/word shard.
    #[inline(always)]
    pub(crate) unsafe fn insert_raw_disjoint(words: *mut u64, summary: *mut u64, index: u32) {
        let w_idx = (index >> 6) as usize;
        unsafe {
            let w = &mut *words.add(w_idx);
            let m = 1u64 << (index & 63);
            if *w & m == 0 {
                *w |= m;
                *summary.add(w_idx >> 6) |= 1u64 << (w_idx & 63);
            }
        }
    }

    /// Clears bit `index` in a caller-exclusive `(index >> 12)` summary/word shard.
    #[inline(always)]
    pub(crate) unsafe fn remove_raw_disjoint(words: *mut u64, summary: *mut u64, index: u32) {
        let w_idx = (index >> 6) as usize;
        let s_idx = w_idx >> 6;
        let s_bit = 1u64 << (w_idx & 63);
        unsafe {
            let s = &mut *summary.add(s_idx);
            if *s & s_bit == 0 {
                return;
            }
            let w = &mut *words.add(w_idx);
            let m = 1u64 << (index & 63);
            if *w & m == 0 {
                return;
            }
            *w &= !m;
            if *w == 0 {
                *s &= !s_bit;
            }
        }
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

    #[test]
    fn multiple_fast_ranges_serve_primary_and_secondary_heaps() {
        let mut c: super::SlotCache = Default::default();
        let h_big = 0x1_0000_0000u64;
        let h_big_end = h_big + 128 * 32;
        let h_sec = 0x2_0000_0000u64;
        let h_sec_end = h_sec + 32 * 32;

        c.insert(h_sec + 32 * 4, [7, 7, 7]);
        c.set_fast_ranges(&[(h_sec, h_sec_end), (h_big, h_big_end)]);

        // Primary range yields `Some(slot_idx)` and secondary yields `None` while still using flat lookup.
        c.insert(h_big + 32 * 3, [1, 1, 1]);
        assert_eq!(c.fast_holds(h_big + 32 * 3, [1, 1, 1]), (true, Some(3)));
        assert_eq!(c.fast_holds(h_sec + 32 * 4, [7, 7, 7]), (true, None));
        assert_eq!(c.get_shared(h_sec + 32 * 4), [7, 7, 7]);

        c.insert_at(h_sec + 32 * 5, None, [8, 8, 8]);
        assert_eq!(c.snap().fast_holds(h_sec + 32 * 5, [8, 8, 8]), (true, None));
        c.remove(h_sec + 32 * 4);
        assert_eq!(c.get(h_sec + 32 * 4), [0, 0, 0]);

        // Reconfiguring migrates secondary entries back to `pages`.
        c.set_fast_ranges(&[(h_big, h_big_end)]);
        assert_eq!(c.get(h_sec + 32 * 5), [8, 8, 8]);
        // Repeating the identical range slice hits the fast-path without dropping entries.
        c.set_fast_ranges(&[(h_big, h_big_end)]);
        assert_eq!(c.fast_holds(h_big + 32 * 3, [1, 1, 1]), (true, Some(3)));
        assert_eq!(c.get(h_sec + 32 * 5), [8, 8, 8]);
    }
}

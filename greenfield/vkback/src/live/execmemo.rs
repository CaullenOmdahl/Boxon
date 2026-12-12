//! Stage 1 per-slot precheck of a closed list and its per-batch verdict memo (`#269`,
//! `VKB_STAGE1_MEMO`, obligation `O44`).
//!
//! Ownership & threading: runs on `vkback-live` only, inside `Live::prepare_list_spec`, over the
//! immutable flat view-heap slot cache (`FastSlot`). The memo lives in the pooled `Stage1Slabs`.
//!
//! Dataflow: the 100+ lists of an `Execute` batch bind the same few hundred descriptor slots (the
//! shared root tables), so `precheck_with` re-derives the same verdict for a slot once per list.
//! The memo remembers *pure hits* only (the slot cache holds exactly the words the list reads and
//! the slot has no read hook, twin, texback image or exact home: `Stage1Hit == Some((None, None))`).
//! Everything else (misses, hooked slots, impure slots) is never memoized and is re-evaluated each
//! time, so a memo hit can only ever stand in for the same `AllHits`-contributing check.

use super::*;

/// Direct-mapped entries (a power of two): 1024 x 20 bytes stays inside L1 next to the list's slots.
const MEMO_SLOTS: usize = 1024;

#[derive(Clone, Copy, Default)]
struct MemoEnt {
    /// `0` = never written (the live epoch is never `0`).
    epoch: u32,
    sidx: u32,
    words: [u32; 3],
}

/// Per-slot Stage 1 verdict memo of one `run_whole_lists` batch.
///
/// INVARIANT (#269): an entry is valid only while nothing wrote the slot cache, the slot hook
/// tables (`read_hooks`, `twin_slots`, `texback`, `exact`) or the descriptor heaps since it was
/// stored. Every such writer on `vkback-live` bumps the epoch through [`Stage1Memo::invalidate`]:
/// the start of a batch, a list's slot-miss reads (`slot_read_one`), every serial fallback list, and
/// any object created while preparing (`Stage1Memo::sync`, stamp = created-object count and
/// `slot_cap`). A stale hit would let a hooked or rewritten slot pass as pure, so
/// `precheck_memo_is_invalidated_by_state_change_269` pins the three entry points.
pub(super) struct Stage1Memo {
    on: bool,
    epoch: u32,
    stamp: (usize, u32),
    tab: Vec<MemoEnt>,
    /// Memo hits and stores since the batch began (diagnostic; drives the `vk.log` counters).
    pub(super) hits: u64,
    pub(super) stores: u64,
    /// Wall time spent in `precheck_with` since the batch began (`execpar: stage1 precheck`).
    pub(super) precheck: std::time::Duration,
}

impl Default for Stage1Memo {
    fn default() -> Self {
        Self { on: false, epoch: 1, stamp: (0, 0), tab: Vec::new(), hits: 0, stores: 0, precheck: std::time::Duration::ZERO }
    }
}

impl Stage1Memo {
    /// Starts a batch: `on` mirrors `VKB_STAGE1_MEMO`; the epoch moves so no earlier verdict survives.
    pub(super) fn begin(&mut self, on: bool, stamp: (usize, u32)) {
        self.on = on;
        self.stamp = stamp;
        self.hits = 0;
        self.stores = 0;
        self.precheck = std::time::Duration::ZERO;
        self.invalidate();
        if on && self.tab.is_empty() {
            self.tab = vec![MemoEnt::default(); MEMO_SLOTS];
        }
    }

    /// Forgets every verdict in O(1) (the epoch moves; a wrap clears the table once).
    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.tab.fill(MemoEnt::default());
            self.epoch = 1;
        }
    }

    /// Invalidates when the backend made an object or moved `slot_cap` since the last list.
    #[inline]
    pub(super) fn sync(&mut self, stamp: (usize, u32)) {
        if self.stamp != stamp {
            self.stamp = stamp;
            self.invalidate();
        }
    }

    #[inline(always)]
    fn ent(&self, sidx: u32) -> &MemoEnt {
        // SAFETY-free: `MEMO_SLOTS` is a power of two and `tab` holds exactly that many entries when `on`.
        &self.tab[(sidx as usize) & (MEMO_SLOTS - 1)]
    }

    #[inline(always)]
    fn holds(&self, sidx: u32, words: [u32; 3]) -> bool {
        let e = self.ent(sidx);
        e.epoch == self.epoch && e.sidx == sidx && e.words == words
    }

    #[inline(always)]
    fn store(&mut self, sidx: u32, words: [u32; 3]) {
        let epoch = self.epoch;
        self.tab[(sidx as usize) & (MEMO_SLOTS - 1)] = MemoEnt { epoch, sidx, words };
        self.stores += 1;
    }
}

/// Stage 1 verdict for one closed list's deduplicated slot reads against the flat slot cache.
///
/// `hit(idx)` is `be_idx_hit_for_stage1` on the live path (a closure so unit tests need no GPU
/// backend). Preconditions: `fast`/`fast_start`/`fast_bytes` are `SlotCache::fast_view()` of the
/// batch. Postconditions: the returned verdict, `exact_slots` and `texback_ids[tb_base..]` are
/// identical with the memo on or off (`O44`); `Impure` never comes from a memoized slot.
pub(super) fn precheck_with(
    (fstart, fbytes, fslice): (u64, u64, &[crate::slotcache::FastSlot<[u32; 3]>]),
    hit: impl Fn(u32) -> Stage1Hit,
    cl: &ClosedList,
    exact_slots: &mut Vec<(u32, u32, crate::exact::Key, u64)>,
    texback_ids: &mut Vec<u64>,
    tb_base: usize,
    memo: &mut Stage1Memo,
) -> SlotPre {
    if cl.par_fb != 0 {
        return SlotPre::Unchecked;
    }
    if cl.has_deduped_slot {
        return SlotPre::HasMissOrSlow;
    }
    let slots = cl.dedup_slots.as_slice();
    if slots.is_empty() {
        return SlotPre::AllHits;
    }
    let sn = slots.len();
    let mut has_exact = false;
    for i in 0..sn {
        if i + 12 < sn {
            let na = unsafe { slots.get_unchecked(i + 12).addr };
            let noff = na.wrapping_sub(fstart);
            // A memoized slot never touches the (large) flat cache: prefetch it only on a memo miss.
            if noff < fbytes && !(memo.on && (noff & 31) == 0 && memo.holds((noff >> 5) as u32, super::slots::cache_words_for(unsafe { slots.get_unchecked(i + 12).words }))) {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        fslice.as_ptr().add((noff >> 5) as usize).cast(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
        let r = unsafe { slots.get_unchecked(i) };
        let off = r.addr.wrapping_sub(fstart);
        if off < fbytes && (off & 31) == 0 {
            let sidx = (off >> 5) as u32;
            let words = super::slots::cache_words_for(r.words);
            if memo.on && memo.holds(sidx, words) {
                memo.hits += 1;
                continue;
            }
            let e = unsafe { *fslice.get_unchecked(sidx as usize) };
            if e.set && e.val == words {
                match hit(sidx) {
                    Some((ex, tb)) => {
                        if ex.is_some() { has_exact = true; }
                        if let Some(id) = tb && !texback_ids[tb_base..].contains(&id) { texback_ids.push(id); }
                        if memo.on && ex.is_none() && tb.is_none() {
                            memo.store(sidx, words);
                        }
                    }
                    None => return SlotPre::Impure,
                }
                continue;
            }
        }
        exact_slots.clear();
        texback_ids.truncate(tb_base);
        return SlotPre::HasMissOrSlow;
    }
    if !has_exact {
        return SlotPre::AllHits;
    }
    let calls = cl.calls.as_slice();
    for &cidx in &cl.slot_calls {
        for r in cl.slots(&calls[cidx as usize]) {
            let sidx = ((r.addr - fstart) >> 5) as u32;
            if let Some((Some((key, koff)), _)) = hit(sidx) {
                exact_slots.push((cidx, sidx, key, koff));
            }
        }
    }
    SlotPre::AllHits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slotcache::FastSlot;
    use frame::scan::SlotRead;

    const START: u64 = 0x1000_0000;
    const W: [u32; 3] = [frame::views::VIEW_TAG, 7, 9];

    fn cache(n: usize, words: [u32; 3]) -> Vec<FastSlot<[u32; 3]>> {
        vec![FastSlot { set: true, val: words }; n]
    }

    fn list(slots: &[u32]) -> ClosedList {
        ClosedList {
            dedup_slots: slots.iter().map(|&s| SlotRead { addr: START + u64::from(s) * 32, words: W }).collect(),
            ..Default::default()
        }
    }

    fn run(fast: &[FastSlot<[u32; 3]>], hit: &impl Fn(u32) -> Stage1Hit, cl: &ClosedList, memo: &mut Stage1Memo) -> (SlotPre, Vec<u64>) {
        let (mut ex, mut tb) = (Vec::new(), Vec::new());
        let v = precheck_with((START, fast.len() as u64 * 32, fast), hit, cl, &mut ex, &mut tb, 0, memo);
        (v, tb)
    }

    fn memo_on() -> Stage1Memo {
        let mut m = Stage1Memo::default();
        m.begin(true, (0, 0));
        m
    }

    /// INVARIANT (#269) / O44, Rule 7: memo on and off give the same verdict and texback ids for a
    /// whole batch (pure, texback-hooked, missing and impure slots), the memo hits the shared slots,
    /// and the lists that were `AllHits` stay `AllHits` (no serial fallback is introduced).
    #[test]
    fn precheck_memo_verdicts_equal_unmemoized_and_add_no_serial_fallback_269() {
        let mut fast = cache(64, W);
        fast[40].set = false; // a miss
        let hit = |idx: u32| -> Stage1Hit {
            match idx {
                30 => None,           // impure
                20 => Some((None, Some(555))), // texback twin: never memoized
                _ => Some((None, None)),
            }
        };
        let batch: Vec<ClosedList> = vec![
            list(&[1, 2, 3, 4, 5]),
            list(&[1, 2, 3, 20]),
            list(&[2, 3, 4, 5, 6]),
            list(&[1, 40]),
            list(&[3, 30]),
            list(&[1, 2, 3, 4, 5, 20]),
        ];
        let mut off = Stage1Memo::default();
        off.begin(false, (0, 0));
        let mut on = memo_on();
        let mut all_hits_off = 0;
        let mut all_hits_on = 0;
        for cl in &batch {
            let a = run(&fast, &hit, cl, &mut off);
            let b = run(&fast, &hit, cl, &mut on);
            assert_eq!(a, b, "verdict and texback ids must not depend on the memo");
            all_hits_off += usize::from(a.0 == SlotPre::AllHits);
            all_hits_on += usize::from(b.0 == SlotPre::AllHits);
        }
        assert_eq!(all_hits_off, all_hits_on, "the memo must not turn a parallel list serial");
        assert_eq!(all_hits_on, 4);
        assert!(on.hits > 0, "shared slots of later lists come from the memo");
        assert_eq!(off.hits + off.stores, 0, "VKB_STAGE1_MEMO=0 touches no memo state");
    }

    /// A memoized slot skips the verdict call; a hooked or missing slot never does.
    #[test]
    fn precheck_memo_skips_the_backend_verdict_only_for_pure_hits_269() {
        let fast = cache(16, W);
        let calls = std::cell::Cell::new(0u32);
        let hit = |idx: u32| -> Stage1Hit {
            calls.set(calls.get() + 1);
            if idx == 9 { Some((None, Some(1))) } else { Some((None, None)) }
        };
        let mut memo = memo_on();
        let cl = list(&[1, 2, 9]);
        assert_eq!(run(&fast, &hit, &cl, &mut memo).0, SlotPre::AllHits);
        assert_eq!(calls.get(), 3);
        assert_eq!(run(&fast, &hit, &cl, &mut memo).0, SlotPre::AllHits);
        assert_eq!(calls.get(), 4, "only the texback-hooked slot is asked again");
    }

    /// INVARIANT (#269): `begin`, `invalidate` and a changed stamp each drop every verdict, so a slot
    /// that became hooked is no longer waved through.
    #[test]
    fn precheck_memo_is_invalidated_by_state_change_269() {
        let fast = cache(16, W);
        let hooked = std::cell::Cell::new(false);
        let hit = |idx: u32| -> Stage1Hit { if idx == 3 && hooked.get() { None } else { Some((None, None)) } };
        let cl = list(&[2, 3]);
        for how in 0..3 {
            let mut memo = memo_on();
            hooked.set(false);
            assert_eq!(run(&fast, &hit, &cl, &mut memo).0, SlotPre::AllHits);
            hooked.set(true);
            // Without an invalidation the verdict stands (that is why every writer bumps the epoch).
            assert_eq!(run(&fast, &hit, &cl, &mut memo).0, SlotPre::AllHits);
            match how {
                0 => memo.invalidate(),
                1 => memo.sync((1, 0)),
                _ => memo.begin(true, (0, 0)),
            }
            assert_eq!(run(&fast, &hit, &cl, &mut memo).0, SlotPre::Impure, "entry point {how}");
        }
    }

    /// The list's words are part of the key: another read of the same slot is not served by the memo.
    #[test]
    fn precheck_memo_key_includes_the_cached_words_269() {
        let fast = cache(8, W);
        let hit = |_| -> Stage1Hit { Some((None, None)) };
        let mut memo = memo_on();
        assert_eq!(run(&fast, &hit, &list(&[2]), &mut memo).0, SlotPre::AllHits);
        let other = ClosedList {
            dedup_slots: vec![SlotRead { addr: START + 2 * 32, words: [frame::views::VIEW_TAG, 1, 1] }],
            ..Default::default()
        };
        assert_eq!(run(&fast, &hit, &other, &mut memo).0, SlotPre::HasMissOrSlow);
    }
}

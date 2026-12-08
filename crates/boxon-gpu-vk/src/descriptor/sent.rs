//! What of a shader-visible heap went to vkback.
//!
//! The D3D12 path tells vkback a slot the title wrote from its host heap: `descriptor::mirror`
//! (descriptor.rs, for `Create*View`, `CopyDescriptors*`) and `sync_heaps` (bytes the title copied
//! into a placed heap) hand the slot to `HostHeap::mirror` (host.rs), which sends its words with
//! `record::slot` when they hold a view, and once more when a slot it had made no longer does
//! (so vkback nulls it). Standalone there is no host heap: it is made by the first draw that binds
//! the heap (`Heap::host`), and the standalone binding never asks for it (`draw.rs` `bind`). So
//! until 2026-11-27 every slot only a heap index names stayed unwritten in vkback (the world's
//! culling read its instance buffer, slot 17, as 0: vk44, vk46), creations queued in
//! `Heap::pending` without end, and `sync_heaps` skipped every heap. This is that bookkeeping
//! without a host heap: the words of each slot as `sync_heaps` last saw them (`copied::Copied`),
//! and which slots last went out holding a view. A heap has it from its creation on
//! (`create_heap`).
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Since the last frame line: slots sent holding a view; slots sent once more because the view
/// they held went (vkback nulls them); slots past the heap's end, not sent.
pub(crate) static SENT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const VIEWS: usize = 0;
const NULLED: usize = 1;
const PAST_END: usize = 2;

/// Stripes of slot locks ([`SentSlots::send`]).
const STRIPES: usize = 256;

/// Cache-line-aligned stripe lock to prevent false sharing between neighboring slot stripes.
#[repr(align(64))]
struct Stripe(Mutex<()>);

pub(crate) struct SentSlots {
    count: u32,
    /// The records as `sync_heaps` last saw them ([`super::copied::Copied`]).
    copied: Mutex<Vec<u8>>,
    /// A bit per slot: the words last sent for it held a view.
    sent: Vec<AtomicU64>,
    /// A bit per slot: set under stripe lock when `send()` (`mirror`) emits outside `sync_heaps` so
    /// A-B-A overwrites before the next `Execute` always force `sync_heaps` to emit the live value.
    mirrored: Vec<AtomicU64>,
    /// Held while a slot's words are read and sent: the title's thread (`mirror`) and the sync
    /// may send one slot at once, and the words read last must be the ones sent last (vkback
    /// keeps the latest it is sent of each slot, `record::slot`'s loose map).
    locks: [Stripe; STRIPES],
    /// Whether `sync_heaps` has read the whole heap once ([`SentSlots::first_look`]).
    looked: AtomicBool,
}

impl SentSlots {
    pub(crate) fn new(count: u32) -> Self {
        let words = count.div_ceil(64) as usize;
        SentSlots {
            count,
            copied: Mutex::new(Vec::new()),
            sent: (0..words).map(|_| AtomicU64::new(0)).collect(),
            mirrored: (0..words).map(|_| AtomicU64::new(0)).collect(),
            locks: std::array::from_fn(|_| Stripe(Mutex::new(()))),
            looked: AtomicBool::new(false),
        }
    }

    #[inline]
    fn stripe(index: u32) -> usize {
        ((index >> 7) as usize) % STRIPES
    }

    /// The heap's slots.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The records last seen, held ([`super::sync_heaps`]).
    pub(crate) fn copied_begin(&self, step: usize) -> super::copied::Copied<'_> {
        super::copied::Copied::of(&self.copied, self.count, step)
    }

    /// True once: the first `sync_heaps` of a placed heap reads all of it, not only what the
    /// write watch says was written since the heap was made. The title may have put records
    /// into that memory before it made the heap there, and the console's GPU reads what is in
    /// memory. (The D3D12 path has the same gap: its host heap replays only the creations
    /// queued before it was made.) One pass over the heap: 14 ms for 1.2M slots (vkback's own
    /// whole-heap read, vk47).
    pub(crate) fn first_look(&self) -> bool {
        !self.looked.swap(true, Relaxed)
    }

    /// Slot `index`, at `handle`, to vkback as `HostHeap::mirror` sends it (host.rs, the
    /// `crate::vklive::on() && tag == VIEW_TAG` send, and the one for a made slot that no longer
    /// shows a view): its words when they hold a view; once more when the last words sent held
    /// one and these do not. Empty slots never sent stay out (most of a written page).
    pub(crate) fn send(&self, index: u32, handle: u64) {
        if index >= self.count {
            if SENT[PAST_END].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(index, count = self.count, "standalone: a slot past its heap's end is not sent to vkback (counted)");
            }
            return;
        }
        let _held = self.locks[Self::stripe(index)].0.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the handle is a descriptor slot in title memory, at least 16 bytes.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if let Some(nulled) = self.note(index, super::plausible_view_words(words)) {
            self.mirrored[index as usize / 64].fetch_or(1u64 << (index % 64), std::sync::atomic::Ordering::Release);
            SENT[if nulled { NULLED } else { VIEWS }].fetch_add(1, Relaxed);
            crate::record::slot(handle, words);
        }
    }

    /// Consumes `mirrored` flags in `[first, first + count)` so any A-B-A overwrite since `mirror()`
    /// is merged into `changed[prev_changed..]` in ascending slot order.
    pub(crate) fn take_mirrored_in_range(
        &self,
        first: u32,
        count: usize,
        changed: &mut Vec<u32>,
        prev_changed: usize,
    ) {
        if count == 0 || self.mirrored.is_empty() {
            return;
        }
        let start = first as usize;
        let end = start.saturating_add(count).min(self.count as usize);
        if start >= end {
            return;
        }
        let w0 = start / 64;
        let w1 = (end - 1) / 64;
        let mut added = false;
        for w in w0..=w1 {
            if self.mirrored[w].load(Relaxed) == 0 {
                continue;
            }
            let lo = if w == w0 { start % 64 } else { 0 };
            let hi = if w == w1 { ((end - 1) % 64) + 1 } else { 64 };
            let span_mask = if lo == 0 && hi == 64 {
                u64::MAX
            } else {
                (!0u64 << lo) & (u64::MAX >> (64 - hi))
            };
            let mut bits = self.mirrored[w].fetch_and(!span_mask, std::sync::atomic::Ordering::AcqRel) & span_mask;
            while bits != 0 {
                let tz = bits.trailing_zeros();
                let idx = (w * 64) as u32 + tz;
                if !changed[prev_changed..].contains(&idx) {
                    changed.push(idx);
                    added = true;
                }
                bits &= bits - 1;
            }
        }
        if added {
            changed[prev_changed..].sort_unstable();
        }
    }

    /// Fast lock-free check whether `index` was last sent as holding a view.
    #[inline]
    pub(crate) fn was_sent(&self, index: u32) -> bool {
        (index as usize / 64) < self.sent.len()
            && (self.sent[index as usize / 64].load(Relaxed) & (1u64 << (index % 64))) != 0
    }

    /// Batched `send` for `sync_heaps`: groups contiguous slots per stripe lock, reserves loose
    /// sequence numbers under the stripe lock (preserving per-slot ordering against `mirror`),
    /// and appends the chunk into `out` for a single ordered push to `record::LOOSE`.
    pub(crate) fn send_batch(&self, start: u64, step: u64, indices: &[u32], out: &mut Vec<(u64, u64, [u32; 3])>) {
        if indices.is_empty() {
            return;
        }
        out.reserve(indices.len());
        let (mut views, mut nulled, mut past) = (0u64, 0u64, 0u64);
        let mut i = 0;
        while i < indices.len() {
            let stripe = Self::stripe(indices[i]);
            let run_end = indices[i..]
                .iter()
                .position(|&idx| Self::stripe(idx) != stripe)
                .map_or(indices.len(), |p| i + p);
            let run_start = out.len();
            {
                let _held = self.locks[stripe].0.lock().unwrap_or_else(|e| e.into_inner());
                let mut cur_word_idx: Option<usize> = None;
                let mut cur_word: u64 = 0;
                let mut dirty = false;
                for &index in &indices[i..run_end] {
                    if index >= self.count {
                        if past == 0 && SENT[PAST_END].load(Relaxed) == 0 {
                            tracing::warn!(index, count = self.count, "standalone: a slot past its heap's end is not sent to vkback (counted)");
                        }
                        past += 1;
                        continue;
                    }
                    let word_idx = index as usize / 64;
                    if cur_word_idx != Some(word_idx) {
                        if dirty && let Some(prev) = cur_word_idx {
                            self.sent[prev].store(cur_word, Relaxed);
                        }
                        cur_word = self.sent[word_idx].load(Relaxed);
                        cur_word_idx = Some(word_idx);
                        dirty = false;
                    }
                    let handle = start + u64::from(index) * step;
                    // SAFETY: the handle is a descriptor slot in title memory, at least 16 bytes.
                    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    let bit = 1u64 << (index % 64);
                    let is_view = super::plausible_view_words(words);
                    if is_view {
                        if cur_word & bit == 0 {
                            cur_word |= bit;
                            dirty = true;
                        }
                        views += 1;
                        out.push((handle, 0, words));
                    } else if cur_word & bit != 0 {
                        cur_word &= !bit;
                        dirty = true;
                        nulled += 1;
                        out.push((handle, 0, words));
                    }
                }
                if dirty && let Some(prev) = cur_word_idx {
                    self.sent[prev].store(cur_word, Relaxed);
                }
                if out.len() > run_start {
                    let base = crate::record::reserve_loose_seqs((out.len() - run_start) as u64);
                    for (k, entry) in out[run_start..].iter_mut().enumerate() {
                        entry.1 = base + k as u64;
                    }
                }
            }
            i = run_end;
        }
        if views > 0 { SENT[VIEWS].fetch_add(views, Relaxed); }
        if nulled > 0 { SENT[NULLED].fetch_add(nulled, Relaxed); }
        if past > 0 { SENT[PAST_END].fetch_add(past, Relaxed); }
    }

    /// Notes what slot `index` holds now (a view or not): whether to send it, and if so whether
    /// it is sent to null a view sent before.
    fn note(&self, index: u32, view: bool) -> Option<bool> {
        let bit = 1u64 << (index % 64);
        let word = &self.sent[index as usize / 64];
        let cur = word.load(Relaxed);
        if view {
            if cur & bit == 0 {
                word.fetch_or(bit, Relaxed);
            }
            Some(false)
        } else {
            if cur & bit == 0 {
                return None;
            }
            word.fetch_and(!bit, Relaxed);
            Some(true)
        }
    }
}

/// With the frame line: what went to vkback per frame over `frames`.
pub(crate) fn line(frames: f64) {
    let [views, nulled, past] = [0, 1, 2].map(|i| SENT[i].swap(0, Relaxed));
    if views + nulled + past == 0 {
        return;
    }
    tracing::info!(
        "standalone: heap slots sent to vkback per frame: {:.0} holding a view, {:.1} nulled (their view went); {} past a heap's end not sent",
        views as f64 / frames,
        nulled as f64 / frames,
        past
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_are_sent_and_a_slot_that_lost_its_view_once_more() {
        let s = SentSlots::new(130);
        // Never sent and empty: stays out.
        assert_eq!(s.note(129, false), None);
        // A view: sent, every time it is written.
        assert_eq!(s.note(129, true), Some(false));
        assert_eq!(s.note(129, true), Some(false));
        // Its view went: sent once to null it, then left out.
        assert_eq!(s.note(129, false), Some(true));
        assert_eq!(s.note(129, false), None);
        // Neighbours in the same word are their own.
        assert_eq!(s.note(128, false), None);
    }

    #[test]
    fn the_first_look_is_whole_once() {
        let s = SentSlots::new(4);
        assert!(s.first_look());
        assert!(!s.first_look());
    }

    #[test]
    fn send_batch_updates_sent_bits_across_words_and_stripes() {
        let step = 32usize;
        let count = 200u32;
        let mut heap = vec![0u8; count as usize * step];
        let start = heap.as_ptr() as u64;
        let write_slot = |heap: &mut [u8], idx: u32, w0: u32, w1: u32| {
            let off = idx as usize * step;
            heap[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            heap[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
        };
        // Pre-mark slot 63 (word 0), slot 64 (word 1), and slot 129 (stripe 1, word 2).
        for idx in [2u32, 63, 64, 129] {
            write_slot(&mut heap, idx, super::super::VIEW_TAG, idx);
        }
        let s = SentSlots::new(count);
        let mut out = Vec::new();
        s.send_batch(start, step as u64, &[2, 63, 64, 129], &mut out);
        assert_eq!(out.len(), 4);
        for idx in [2u32, 63, 64, 129] {
            assert!(s.was_sent(idx));
        }

        // Overwrite slot 63 & 129 with non-views, keep slot 64 as view, add new view 130,
        // and include never-sent non-view 5 (should not be emitted).
        write_slot(&mut heap, 63, 0x1111_2222, 63);
        write_slot(&mut heap, 129, 0x3333_4444, 129);
        write_slot(&mut heap, 130, super::super::VIEW_TAG, 130);
        out.clear();
        s.send_batch(start, step as u64, &[5, 63, 64, 129, 130], &mut out);
        let emitted: Vec<u64> = out.iter().map(|&(h, _, _)| (h - start) / step as u64).collect();
        assert_eq!(emitted, vec![63, 64, 129, 130]);
        assert!(out[0].1 < out[1].1);
        assert!(!s.was_sent(5));
        assert!(!s.was_sent(63));
        assert!(s.was_sent(64));
        assert!(!s.was_sent(129));
        assert!(s.was_sent(130));
        assert!(s.was_sent(2));

        // Second pass on cleared non-views 63 and 129 emits nothing.
        out.clear();
        s.send_batch(start, step as u64, &[63, 129], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn mirrored_flags_force_resync_after_aba_overwrite() {
        let s = SentSlots::new(130);
        let mut heap = vec![0u8; 130 * 32];
        let start = heap.as_ptr() as u64;
        heap[5 * 32..5 * 32 + 4].copy_from_slice(&super::super::VIEW_TAG.to_le_bytes());
        s.send(5, start + 5 * 32);
        let mut changed = Vec::new();
        s.take_mirrored_in_range(0, 10, &mut changed, 0);
        assert_eq!(changed, vec![5]);
        changed.clear();
        s.take_mirrored_in_range(0, 10, &mut changed, 0);
        assert!(changed.is_empty());
    }
}

//! The records of a heap as the heaps' sync last saw them (`descriptor::sync`, `sent`): which
//! slots the title changed since.

use std::sync::Mutex;

/// The records last seen of a heap, held ([`super::sent::SentSlots::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl<'a> Copied<'a> {
    /// The records last seen of `count` slots of `step` bytes each, kept in `records`
    /// (made on first use), held until dropped.
    pub(crate) fn of(records: &'a Mutex<Vec<u8>>, count: u32, step: usize) -> Self {
        let mut copied = records.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                let same_view_key = step >= 12
                    && old[..4] == crate::descriptor::VIEW_TAG.to_le_bytes()
                    && old[..12] == new[..12];
                old.copy_from_slice(new);
                if !same_view_key {
                    out.push(first + (b * AT_A_TIME + n) as u32);
                }
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }

    #[test]
    fn unchanged_view_key_updates_seen_without_reporting_slot_change() {
        let mut last = vec![0u8; 64];
        let tag = crate::descriptor::VIEW_TAG.to_le_bytes();
        // Slot 0 has VIEW_TAG + i=7 + gen=3.
        last[0..4].copy_from_slice(&tag);
        last[4..8].copy_from_slice(&7u32.to_le_bytes());
        last[8..12].copy_from_slice(&3u32.to_le_bytes());

        // Tail bytes (12..32) change on slot 0: seen must update, `out` stays empty.
        let mut now = last.clone();
        now[16] = 0xAB;
        let mut out = Vec::new();
        changed_records(&mut last, &now, 32, 10, &mut out);
        assert!(out.is_empty());
        assert_eq!(last, now);

        // Changing generation (bytes 8..12) on slot 0 OR writing VIEW_TAG on slot 1 emits the slot.
        now[8..12].copy_from_slice(&4u32.to_le_bytes());
        now[32..36].copy_from_slice(&tag);
        changed_records(&mut last, &now, 32, 10, &mut out);
        assert_eq!(out, vec![10, 11]);
    }

    #[test]
    fn disjoint_seen_ranges_read_exact_w0_without_aliasing() {
        let records = std::sync::Mutex::new(Vec::new());
        let copied = super::Copied::of(&records, 16, 32);
        let tag = crate::descriptor::VIEW_TAG.to_le_bytes();
        let mut part_a = vec![0u8; 4 * 32];
        let mut part_b = vec![0u8; 4 * 32];
        part_a[32..36].copy_from_slice(&tag); // slot 2 + 1 = 3
        part_b[2 * 32..2 * 32 + 4].copy_from_slice(&0x1234_5678u32.to_le_bytes()); // slot 8 + 2 = 10

        std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                let mut changed = Vec::new();
                // SAFETY: the two threads touch disjoint slot ranges of `copied` (2.. and 8..), as `changes`/`seen` require.
                unsafe { copied.changes(2, &part_a, &mut changed) };
                // SAFETY: as above: this thread's own range only.
                let seen = unsafe { copied.seen(2, 4) };
                (changed, seen[32..36].to_vec())
            });
            let h2 = s.spawn(|| {
                let mut changed = Vec::new();
                // SAFETY: as above: slots 8.. belong to this thread only.
                unsafe { copied.changes(8, &part_b, &mut changed) };
                // SAFETY: as above: this thread's own range only.
                let seen = unsafe { copied.seen(8, 4) };
                (changed, seen[2 * 32..2 * 32 + 4].to_vec())
            });
            let (c1, w1) = h1.join().unwrap();
            let (c2, w2) = h2.join().unwrap();
            assert_eq!(c1, vec![3]);
            assert_eq!(w1, tag);
            assert_eq!(c2, vec![10]);
            assert_eq!(w2, 0x1234_5678u32.to_le_bytes());
        });
    }
}

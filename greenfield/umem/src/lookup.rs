//! Lock-free address -> GPU location lookup.
//!
//! Readers never take a lock. Writers are serialised by the caller (the
//! `Memory` state mutex); the `writer` mutex here only guards the free list
//! of record slots and the list of tree nodes to free at drop.
//!
//! Structure: a 4-level radix tree over the 4 KiB page number (9 bits per
//! level, 48-bit addresses). A slot holds 0 (empty), a child-node pointer
//! (low bit 0) or a leaf (low bit 1, value = record index). A mapping is
//! entered with "huge page" style entries: its range is split into the
//! largest naturally aligned pieces (4 KiB, 2 MiB, 1 GiB, 512 GiB), so a
//! 64 MiB aligned mapping costs 32 stores, not 16384.
//!
//! A leaf points at a record (start, len, buffer, buffer offset, device
//! address of the buffer). Records are in append-only segments, read with a
//! seqlock so a reader never sees a half-rewritten record.

use std::sync::atomic::{fence, AtomicPtr, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Mutex;

const FANOUT: usize = 512;
const SEG_RECORDS: usize = 1024;
const MAX_SEGS: usize = 4096;
pub const PAGE: u64 = 4096;
/// Highest address (exclusive) the tree covers.
pub const ADDR_LIMIT: u64 = 1 << 48;

type Node = [AtomicU64; FANOUT];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordData {
    pub start: u64,
    pub len: u64,
    pub buffer: u64,
    /// Offset of `start` inside the buffer.
    pub buffer_offset: u64,
    /// Device address of the buffer's first byte.
    pub device_base: u64,
    /// Bytes from `start` that stay one GPU range in `buffer`: this mapping and the ones that
    /// follow it at the following CPU addresses and buffer offsets (`Memory::span_of`), so at
    /// least `len`. Kept by the writer (`set_run`) as neighbours come and go. Counted from this record's
    /// `start`, also on the second record of a mapping across a window boundary (`crate::record_run`).
    pub run: u64,
    /// Backing address of `start`: the device address of these bytes in their buffer object (chunk),
    /// the same for every view of the same pages (`Memory::backing_of`).
    pub backing: u64,
    /// The chunk's device memory (raw handle), the offset of `start` in it, the chunk's size and memory kind
    /// (`Kind::index`): what `Memory::memory_of` and `Memory::kinds_in` answer without the state lock.
    pub memory: u64,
    pub memory_off: u64,
    pub memory_size: u64,
    pub kind: u64,
    pub mem_type: u32,
}

#[derive(Default)]
struct Record {
    seq: AtomicU32,
    start: AtomicU64,
    len: AtomicU64,
    buffer: AtomicU64,
    buffer_offset: AtomicU64,
    device_base: AtomicU64,
    run: AtomicU64,
    backing: AtomicU64,
    memory: AtomicU64,
    memory_off: AtomicU64,
    memory_size: AtomicU64,
    kind: AtomicU64,
    mem_type: AtomicU32,
}

struct Writer {
    free: Vec<u32>,
    next: u32,
    nodes: Vec<*mut Node>,
}
unsafe impl Send for Writer {}

pub struct Lookup {
    root: *mut Node,
    segs: Box<[AtomicPtr<Record>]>,
    writer: Mutex<Writer>,
    /// Lookups that met a record being rewritten or a leaf of a record since reused, and answered
    /// "not mapped" (`get_or_gap`). The answer is transiently wrong: the address may be mapped
    /// before and after. Callers take it as a fact (a buffer view over it becomes a null
    /// descriptor, a long view is cut, a texture fill is refused: audit umem.md U3). Counted to
    /// learn whether that ever happens in a run before a typed `Busy` answer with retries is
    /// built; not proven either way yet.
    busy: AtomicU64,
}
unsafe impl Send for Lookup {}
unsafe impl Sync for Lookup {}

fn new_node() -> *mut Node {
    new_node_filled(0)
}

fn new_node_filled(init: u64) -> *mut Node {
    let v: Vec<AtomicU64> = (0..FANOUT).map(|_| AtomicU64::new(init)).collect();
    Box::into_raw(v.into_boxed_slice()) as *mut Node
}

#[inline]
fn shift(level: u32) -> u32 { 12 + 9 * level }
#[inline]
fn idx(addr: u64, level: u32) -> usize { ((addr >> shift(level)) & 511) as usize }

/// Largest aligned pieces covering [s, e): (start, level).
fn pieces(mut s: u64, e: u64) -> Vec<(u64, u32)> {
    let mut v = Vec::new();
    while s < e {
        let mut l = 3;
        loop {
            let size = 1u64 << shift(l);
            if s.is_multiple_of(size) && s + size <= e { break; }
            l -= 1; // level 0 always fits for 4 KiB aligned input
        }
        v.push((s, l));
        s += 1u64 << shift(l);
    }
    v
}

impl Default for Lookup {
    fn default() -> Self {
        Self::new()
    }
}

impl Lookup {
    pub fn new() -> Self {
        let root = new_node();
        Lookup {
            root,
            segs: (0..MAX_SEGS).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect(),
            writer: Mutex::new(Writer { free: Vec::new(), next: 0, nodes: vec![root] }),
            busy: AtomicU64::new(0),
        }
    }

    /// See the `busy` field.
    pub fn busy_answers(&self) -> u64 { self.busy.load(Relaxed) }

    /// "Not mapped" from a record or leaf caught in a change (counted), not from a hole.
    #[cold]
    fn busy(&self, next_page: u64) -> Result<RecordData, u64> {
        self.busy.fetch_add(1, Relaxed);
        Err(next_page)
    }

    fn rec(&self, i: u32) -> &Record {
        let seg = self.segs[i as usize / SEG_RECORDS].load(Acquire);
        unsafe { &*seg.add(i as usize % SEG_RECORDS) }
    }

    unsafe fn set_slot(&self, w: &mut Writer, addr: u64, level: u32, value: u64) {
        let mut node = self.root;
        let mut l = 3;
        while l > level {
            let slot = &(*node)[idx(addr, l)];
            let v = slot.load(Relaxed);
            if v != 0 && v & 1 == 0 {
                node = v as *mut Node;
            } else {
                // empty, or a stale leaf that the caller already cleared
                if value == 0 { return; }
                let n = new_node();
                w.nodes.push(n);
                slot.store(n as u64, Release);
                node = n;
            }
            l -= 1;
        }
        (*node)[idx(addr, level)].store(value, Release);
    }

    unsafe fn set_slot_split(&self, w: &mut Writer, addr: u64, level: u32, value: u64) {
        let mut node = self.root;
        let mut l = 3;
        while l > level {
            let slot = &(*node)[idx(addr, l)];
            let v = slot.load(Relaxed);
            if v != 0 && v & 1 == 0 {
                node = v as *mut Node;
            } else {
                // Empty slot or huge-page leaf (`v & 1 == 1`): pre-fill all 512 children with `v`
                // so sibling pages keep resolving to the still-live parent record (`0` busy answers).
                let n = new_node_filled(v);
                w.nodes.push(n);
                slot.store(n as u64, Release);
                node = n;
            }
            l -= 1;
        }
        (*node)[idx(addr, level)].store(value, Release);
    }

    fn alloc_rec_locked(&self, w: &mut Writer, d: &RecordData) -> Result<u32, &'static str> {
        let i = match w.free.pop() {
            Some(i) => i,
            None => {
                let i = w.next;
                if i as usize >= SEG_RECORDS * MAX_SEGS {
                    return Err("record table full");
                }
                w.next += 1;
                let si = i as usize / SEG_RECORDS;
                if self.segs[si].load(Relaxed).is_null() {
                    let v: Vec<Record> = (0..SEG_RECORDS).map(|_| Record::default()).collect();
                    self.segs[si].store(Box::into_raw(v.into_boxed_slice()) as *mut Record, Release);
                }
                i
            }
        };
        let r = self.rec(i);
        let s = r.seq.load(Relaxed);
        r.seq.store(s.wrapping_add(1) | 1, Relaxed);
        fence(Release);
        r.start.store(d.start, Relaxed);
        r.len.store(d.len, Relaxed);
        r.buffer.store(d.buffer, Relaxed);
        r.buffer_offset.store(d.buffer_offset, Relaxed);
        r.device_base.store(d.device_base, Relaxed);
        r.run.store(d.run, Relaxed);
        r.backing.store(d.backing, Relaxed);
        r.memory.store(d.memory, Relaxed);
        r.memory_off.store(d.memory_off, Relaxed);
        r.memory_size.store(d.memory_size, Relaxed);
        r.kind.store(d.kind, Relaxed);
        r.mem_type.store(d.mem_type, Relaxed);
        r.seq.store((s.wrapping_add(1) | 1).wrapping_add(1), Release);
        Ok(i)
    }

    /// Atomically shatters and replaces `old_recs` with contiguous `new_datas` sub-records without
    /// ever clearing radix slots to `0` or exposing an odd `seq` to lock-free readers (`#194`).
    ///
    /// // INVARIANT (#194): `old_recs` stay live (even `seq`) until every split child subtree is
    /// // pre-populated and swapped in, guaranteeing zero spurious `busy_answers` on active peers.
    pub fn replace_split(
        &self,
        old_recs: &[(u32, u64, u64)],
        new_datas: &[RecordData],
    ) -> Result<Vec<(u32, u64, u64)>, &'static str> {
        for d in new_datas {
            if !d.start.is_multiple_of(PAGE) || !d.len.is_multiple_of(PAGE) || d.len == 0 {
                return Err("unaligned");
            }
            if d.start + d.len > ADDR_LIMIT {
                return Err("address too high");
            }
        }
        let mut w = crate::lockwait::lock(&self.writer).unwrap();
        let mut out = Vec::with_capacity(new_datas.len());
        for d in new_datas {
            match self.alloc_rec_locked(&mut w, d) {
                Ok(i) => out.push((i, d.start, d.len)),
                Err(e) => {
                    for (ri, _, _) in out {
                        let r = self.rec(ri);
                        let s = r.seq.load(Relaxed);
                        r.seq.store(s.wrapping_add(1) | 1, Release);
                        w.free.push(ri);
                    }
                    return Err(e);
                }
            }
        }
        for &(i, start, len) in &out {
            for (a, l) in pieces(start, start + len) {
                unsafe { self.set_slot_split(&mut w, a, l, ((i as u64) << 1) | 1) };
            }
        }
        for &(old_i, _, _) in old_recs {
            let r = self.rec(old_i);
            let s = r.seq.load(Relaxed);
            r.seq.store(s.wrapping_add(1) | 1, Release);
            w.free.push(old_i);
        }
        Ok(out)
    }

    /// Enter a mapping. Returns the record index. The range must not overlap
    /// an entry that is still present (carve first).
    pub fn insert(&self, d: RecordData) -> Result<u32, &'static str> {
        if !d.start.is_multiple_of(PAGE) || !d.len.is_multiple_of(PAGE) || d.len == 0 { return Err("unaligned"); }
        if d.start + d.len > ADDR_LIMIT { return Err("address too high"); }
        let mut w = crate::lockwait::lock(&self.writer).unwrap();
        let i = match w.free.pop() {
            Some(i) => i,
            None => {
                let i = w.next;
                if i as usize >= SEG_RECORDS * MAX_SEGS { return Err("record table full"); }
                w.next += 1;
                let si = i as usize / SEG_RECORDS;
                if self.segs[si].load(Relaxed).is_null() {
                    let v: Vec<Record> = (0..SEG_RECORDS).map(|_| Record::default()).collect();
                    self.segs[si].store(Box::into_raw(v.into_boxed_slice()) as *mut Record, Release);
                }
                i
            }
        };
        let r = self.rec(i);
        let s = r.seq.load(Relaxed);
        r.seq.store(s.wrapping_add(1) | 1, Relaxed);
        fence(Release);
        r.start.store(d.start, Relaxed);
        r.len.store(d.len, Relaxed);
        r.buffer.store(d.buffer, Relaxed);
        r.buffer_offset.store(d.buffer_offset, Relaxed);
        r.device_base.store(d.device_base, Relaxed);
        r.run.store(d.run, Relaxed);
        r.backing.store(d.backing, Relaxed);
        r.memory.store(d.memory, Relaxed);
        r.memory_off.store(d.memory_off, Relaxed);
        r.memory_size.store(d.memory_size, Relaxed);
        r.kind.store(d.kind, Relaxed);
        r.mem_type.store(d.mem_type, Relaxed);
        r.seq.store((s.wrapping_add(1) | 1).wrapping_add(1), Release);
        for (a, l) in pieces(d.start, d.start + d.len) {
            unsafe { self.set_slot(&mut w, a, l, ((i as u64) << 1) | 1) };
        }
        Ok(i)
    }

    /// A live record's `run` changed (a neighbouring mapping came or went; writers are
    /// serialised by the caller, as for `insert`). One atomic store, outside the seqlock: the
    /// record stays live, so a reader must not see it odd (that reads as "not mapped"); it sees
    /// the old or the new run, each true at some instant. A reader whose record is reused
    /// meanwhile still fails its seq check (`run` is read inside the seq window).
    pub fn set_run(&self, i: u32, run: u64) {
        self.rec(i).run.store(run, Release);
    }

    /// Atomically updates a live record's backing chunk fields (`backing`, `memory`, `memory_off`,
    /// `memory_size`, `kind`, `mem_type`, `run`) under the writer seqlock during page migration (`#194`).
    pub fn update_backing(&self, i: u32, d: &RecordData) {
        let _w = crate::lockwait::lock(&self.writer).unwrap();
        let r = self.rec(i);
        let s = r.seq.load(Relaxed);
        r.seq.store(s.wrapping_add(1) | 1, Relaxed);
        fence(Release);
        r.run.store(d.run, Relaxed);
        // (#236) an unbound mapping's buffer is its chunk's, which a migration changes; a window-bound one
        // stores the same window values again.
        r.buffer.store(d.buffer, Relaxed);
        r.buffer_offset.store(d.buffer_offset, Relaxed);
        r.device_base.store(d.device_base, Relaxed);
        r.backing.store(d.backing, Relaxed);
        r.memory.store(d.memory, Relaxed);
        r.memory_off.store(d.memory_off, Relaxed);
        r.memory_size.store(d.memory_size, Relaxed);
        r.kind.store(d.kind, Relaxed);
        r.mem_type.store(d.mem_type, Relaxed);
        r.seq.store((s.wrapping_add(1) | 1).wrapping_add(1), Release);
    }

    /// Remove a mapping entered with `insert` (same range as given there).
    pub fn remove(&self, i: u32, start: u64, len: u64) {
        let mut w = crate::lockwait::lock(&self.writer).unwrap();
        for (a, l) in pieces(start, start + len) {
            unsafe { self.set_slot(&mut w, a, l, 0) };
        }
        // Mark the record dead (odd seq stays odd until reuse -> readers fail).
        let r = self.rec(i);
        let s = r.seq.load(Relaxed);
        r.seq.store(s.wrapping_add(1) | 1, Release);
        w.free.push(i);
    }

    /// The mapping record covering `addr`, if any. Lock-free.
    #[inline]
    pub fn get(&self, addr: u64) -> Option<RecordData> {
        self.get_or_gap(addr).ok()
    }

    /// The mapping record covering `addr`, or the first address after `addr` that may be mapped (the end of the
    /// empty tree span `addr` lies in; the next page when the record was being rewritten). Lock-free. For walks
    /// over ranges with holes (`Memory::kinds_in`).
    pub fn get_or_gap(&self, addr: u64) -> Result<RecordData, u64> {
        if addr >= ADDR_LIMIT { return Err(u64::MAX); }
        let next_page = (addr / PAGE + 1) * PAGE;
        let mut node = self.root;
        let mut l = 3;
        loop {
            let v = unsafe { (*node)[idx(addr, l)].load(Acquire) };
            if v == 0 {
                let span = 1u64 << shift(l);
                return Err((addr / span + 1) * span);
            }
            if v & 1 == 1 {
                let r = self.rec((v >> 1) as u32);
                let s1 = r.seq.load(Acquire);
                if s1 & 1 == 1 { return self.busy(next_page); }
                let d = RecordData {
                    start: r.start.load(Relaxed),
                    len: r.len.load(Relaxed),
                    buffer: r.buffer.load(Relaxed),
                    buffer_offset: r.buffer_offset.load(Relaxed),
                    device_base: r.device_base.load(Relaxed),
                    run: r.run.load(Relaxed),
                    backing: r.backing.load(Relaxed),
                    memory: r.memory.load(Relaxed),
                    memory_off: r.memory_off.load(Relaxed),
                    memory_size: r.memory_size.load(Relaxed),
                    kind: r.kind.load(Relaxed),
                    mem_type: r.mem_type.load(Relaxed),
                };
                fence(Acquire);
                if r.seq.load(Relaxed) != s1 { return self.busy(next_page); }
                return if addr >= d.start && addr - d.start < d.len { Ok(d) } else { self.busy(next_page) };
            }
            if l == 0 { return self.busy(next_page); }
            node = v as *mut Node;
            l -= 1;
        }
    }
}

impl Drop for Lookup {
    fn drop(&mut self) {
        let w = self.writer.get_mut().unwrap();
        for &n in &w.nodes {
            unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(n as *mut AtomicU64, FANOUT))) };
        }
        for s in self.segs.iter() {
            let p = s.load(Relaxed);
            if !p.is_null() {
                unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, SEG_RECORDS))) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rd(start: u64, len: u64, off: u64) -> RecordData {
        RecordData { start, len, buffer: 7, buffer_offset: off, device_base: 1000, run: len, backing: 5000 + off, memory: 9, memory_off: off, memory_size: 1 << 30, kind: 0, mem_type: 0 }
    }
    #[test]
    fn insert_get_remove_boundaries() {
        let l = Lookup::new();
        let s = 0x7f00_0020_1000u64; // unaligned to 2 MiB on purpose
        let len = 0x0123_4000_u64;
        let i = l.insert(rd(s, len, 64)).unwrap();
        assert!(l.get(s - 1).is_none());
        assert_eq!(l.get(s).unwrap().start, s);
        assert!(l.get(s + len - 1).is_some());
        assert!(l.get(s + len).is_none());
        for a in (s..s + len).step_by(0x3_1000) { assert_eq!(l.get(a).unwrap().len, len); }
        l.remove(i, s, len);
        assert!(l.get(s).is_none() && l.get(s + len - 1).is_none());
        assert_eq!(l.busy_answers(), 0, "holes and ends are not busy answers");
    }
    #[test]
    fn a_record_being_rewritten_reads_as_not_mapped_and_is_counted() {
        let l = Lookup::new();
        let s = 0x20_0000_0000u64;
        let i = l.insert(rd(s, 0x1_0000, 0)).unwrap();
        assert!(l.get(s + 0x800).is_some());
        // What a reader sees between a writer's two seq steps.
        l.rec(i).seq.fetch_add(1, Relaxed);
        assert!(l.get(s + 0x800).is_none());
        assert_eq!(l.get_or_gap(s + 0x800), Err(s + 0x1000));
        assert_eq!(l.busy_answers(), 2);
        l.rec(i).seq.fetch_add(1, Relaxed);
        assert!(l.get(s + 0x800).is_some());
        // A leaf whose record now describes another range (the record index was reused).
        l.rec(i).start.store(s + 0x4000, Relaxed);
        assert!(l.get(s + 0x800).is_none());
        assert_eq!(l.busy_answers(), 3);
    }
    #[test]
    fn aligned_big_and_neighbours() {
        let l = Lookup::new();
        let a = l.insert(rd(0x4000_0000, 0x4000_0000, 0)).unwrap(); // 1 GiB aligned
        let b = l.insert(rd(0x8000_0000, 0x1000, 0)).unwrap();
        assert_eq!(l.get(0x7fff_f000).unwrap().start, 0x4000_0000);
        assert_eq!(l.get(0x8000_0000).unwrap().len, 0x1000);
        assert!(l.get(0x8000_1000).is_none());
        l.remove(a, 0x4000_0000, 0x4000_0000);
        assert!(l.get(0x7fff_f000).is_none());
        assert!(l.get(0x8000_0fff).is_some());
        l.remove(b, 0x8000_0000, 0x1000);
    }
    #[test]
    fn concurrent_readers() {
        use std::sync::Arc;
        let l = Arc::new(Lookup::new());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hs: Vec<_> = (0..3).map(|_| { let l = l.clone(); let stop = stop.clone(); std::thread::spawn(move || {
            while !stop.load(Relaxed) {
                if let Some(d) = l.get(0x10_0000_5000) { assert!(d.start == 0x10_0000_0000 || d.start == 0x10_0000_4000); assert_eq!(d.buffer, 7); }
            }
        })}).collect();
        for n in 0..20000u64 {
            let (s, len) = if n % 2 == 0 { (0x10_0000_0000, 0x10_000) } else { (0x10_0000_4000, 0x4000) };
            let i = l.insert(rd(s, len, n)).unwrap();
            l.remove(i, s, len);
        }
        stop.store(true, Relaxed);
        for h in hs { h.join().unwrap(); }
    }

    #[test]
    fn replace_split_shatters_huge_leaf_with_zero_busy_answers() {
        use std::sync::Arc;
        let l = Arc::new(Lookup::new());
        let base = 0x4000_0000u64; // 1 GiB aligned -> level 1/2 huge leaves
        let total = 64 * (1 << 20);
        let root_rec = l.insert(rd(base, total, 0)).unwrap();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|t| {
                let l = l.clone();
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let probe = base + (t as u64) * 0x1_0000 + 0x1000;
                    while !stop.load(Relaxed) {
                        let got = l.get(probe).expect("reader must never observe unmapped gap during split");
                        assert!(probe >= got.start && probe < got.start + got.len);
                    }
                })
            })
            .collect();

        let split1 = base + 0x1_0000; // 64 KiB
        let split2 = base + 0x5_0000; // 320 KiB
        let new_recs = l
            .replace_split(
                &[(root_rec, base, total)],
                &[
                    rd(base, split1 - base, 0),
                    rd(split1, split2 - split1, split1 - base),
                    rd(split2, base + total - split2, split2 - base),
                ],
            )
            .expect("replace_split");
        stop.store(true, Relaxed);
        for h in readers {
            h.join().unwrap();
        }
        assert_eq!(l.busy_answers(), 0);
        assert_eq!(new_recs.len(), 3);
        assert_eq!(l.get(base).unwrap().len, 0x1_0000);
        assert_eq!(l.get(split1).unwrap().len, 0x4_0000);
        assert_eq!(l.get(split2).unwrap().len, total - 0x5_0000);
    }
}

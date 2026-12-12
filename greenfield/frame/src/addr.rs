//! Is a GPU address one the capture can back? Classifies an address against
//! the object table's resources, the restored memory (snapshot blocks and
//! MEMORY/SAME events up to the present) and the title's reserved regions.

use crate::objects::{Kind, ObjectTable};
use crate::scan::Scan;
use boxrec::restore::RangeSet;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AddrClass {
    /// Inside a resource's range (id of the resource).
    Resource(u64),
    /// Inside an `AllocateUpload` allocation (the arena).
    Upload,
    /// Inside a texture's estimated range (the estimate may be short).
    ResourceEstimate(u64),
    /// In memory.bin or a MEMORY/SAME block of a present up to this one.
    RestoredMemory,
    /// In a reserved title region that nothing restored (zero-filled).
    RegionOnly,
    Outside,
}

/// A resource address run: `(end, id, estimate, created, gone)`.
type ResRun = (u64, u64, bool, u64, u64);

pub struct AddrIndex {
    /// start -> (end, id, estimate, created, gone)
    resources: BTreeMap<u64, Vec<ResRun>>,
    pub snapshot: RangeSet,
    pub events: RangeSet,
    regions: Vec<(u64, u64)>,
    /// (start, end, seq) of upload allocations of the window.
    uploads: BTreeMap<u64, Vec<(u64, u64)>>,
}

impl AddrIndex {
    pub fn new(scan: &Scan, snapshot: RangeSet, upto_present: u32) -> AddrIndex {
        let mut events = RangeSet::default();
        for m in scan.memory.iter().take(upto_present as usize + 1) {
            for (s, e) in m.iter() {
                events.insert(s, e);
            }
        }
        let mut uploads: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
        for c in scan.log.calls.iter().filter(|c| c.entry == boxrec::event::Entry::AllocateUpload as u16) {
            let a = scan.log.args(c);
            let (size, at) = (crate::rd::u64_at(a, 0), crate::rd::u64_at(a, 16));
            uploads.entry(at).or_default().push((at + size, c.seq));
        }
        AddrIndex {
            uploads,
            resources: Self::resources_of(&scan.objects),
            snapshot,
            events,
            regions: scan.regions.merged(),
        }
    }

    fn resources_of(t: &ObjectTable) -> BTreeMap<u64, Vec<ResRun>> {
        let mut all: Vec<(u64, ResRun)> = Vec::new();
        for o in t.iter() {
            if let Kind::Resource(r) = &o.kind {
                for &a in r.address.iter().chain(o.addresses.iter().skip(1)) {
                    if a != 0 && r.size > 0 {
                        all.push((a, (a + r.size, o.id, r.size_is_estimate, o.created, o.gone.unwrap_or(u64::MAX))));
                    }
                }
            }
        }
        // Deterministic: the object table is a hash map.
        all.sort();
        let mut m: BTreeMap<u64, Vec<_>> = BTreeMap::new();
        for (a, e) in all {
            m.entry(a).or_default().push(e);
        }
        m
    }

    /// Whether any byte of `[addr, addr+len)` is in the snapshot or in the
    /// MEMORY/SAME blocks up to the present.
    pub fn is_restored(&self, addr: u64, len: u64) -> bool {
        let end = addr + len.max(1);
        [&self.snapshot, &self.events].iter().any(|s| {
            s.0.range(..end).next_back().is_some_and(|(_, &e)| e > addr)
        })
    }

    fn in_set(s: &RangeSet, addr: u64, len: u64) -> bool {
        match s.0.range(..=addr).next_back() {
            Some((_, &end)) => addr + len.max(1) <= end,
            None => false,
        }
    }

    /// Classifies `[addr, addr+len)` as seen at event sequence `seq`.
    pub fn classify(&self, addr: u64, len: u64, seq: u64) -> AddrClass {
        let len = len.max(1);
        for (_, v) in self.resources.range(..=addr).rev().take(32) {
            for &(end, id, est, created, gone) in v {
                if created <= seq && seq < gone && addr + len <= end {
                    return if est { AddrClass::ResourceEstimate(id) } else { AddrClass::Resource(id) };
                }
            }
        }
        for (_, v) in self.uploads.range(..=addr).rev().take(8) {
            if v.iter().any(|&(end, _)| addr + len <= end) {
                return AddrClass::Upload;
            }
        }
        if Self::in_set(&self.snapshot, addr, len) || Self::in_set(&self.events, addr, len) {
            return AddrClass::RestoredMemory;
        }
        if self.regions.iter().any(|&(s, e)| addr >= s && addr + len <= e) {
            return AddrClass::RegionOnly;
        }
        AddrClass::Outside
    }
}

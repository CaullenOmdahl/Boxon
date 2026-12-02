//! Rebuilding the title memory of a capture at the recorded addresses.
//!
//! The state as of "after `upto_frames` presents of the window" is
//! `memory.bin` (the snapshot at the window's start) plus every `MEMORY`
//! and `SAME` event up to that present. `upto_frames = 0` is the window's
//! start; `frames - 1` is the start of the last present's window.
//!
//! Where the bytes go is a [`MemoryBackend`]: today [`AnonMmap`] (plain
//! anonymous mappings, `MAP_FIXED_NOREPLACE`); the memory layer's dma-buf
//! BOs can replace it later.

use crate::event::{self, Parsed, Reader};
use crate::memfile::MemReader;
use crate::regions::{self, Regions};
use std::collections::{BTreeMap, HashSet};
use std::io;
use std::path::Path;

#[allow(unused_mut)]
fn read_exact_at(f: &std::fs::File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = f.seek_read(buf, offset)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "unexpected EOF"));
            }
            offset += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

/// Where title memory lives. Addresses are the title's own.
pub trait MemoryBackend {
    /// Reserves `[base, base + len)` (no backing yet); fails when the range
    /// is already taken.
    fn reserve(&mut self, base: u64, len: u64) -> io::Result<()>;
    /// Writes bytes at a title address (inside a reserved range); commits
    /// the pages as needed.
    fn write(&mut self, addr: u64, data: &[u8]) -> io::Result<()>;
    /// Resident bytes committed so far.
    fn committed(&self) -> u64;
    /// Reads back held memory (`false`: this backend cannot).
    fn read(&self, _addr: u64, _out: &mut [u8]) -> bool {
        false
    }
    /// Granules written outside every reserved region (created on demand).
    fn auto_reserved(&self) -> u64 {
        0
    }
}

/// Counts and keeps nothing (a dry run: how much, where, no RAM).
#[derive(Default)]
pub struct Counting {
    granules: HashSet<u64>,
}

impl MemoryBackend for Counting {
    fn reserve(&mut self, _base: u64, _len: u64) -> io::Result<()> {
        Ok(())
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> io::Result<()> {
        let mut g = addr & !(GRANULE - 1);
        while g < addr + data.len() as u64 {
            self.granules.insert(g);
            g += GRANULE;
        }
        Ok(())
    }
    fn committed(&self) -> u64 {
        self.granules.len() as u64 * GRANULE
    }
}

/// Restricts another backend to one address window `[start, end)`: reserves
/// and writes are clipped to it (to restore a slice of a 14 GiB state).
pub struct Clip<B> {
    pub inner: B,
    pub start: u64,
    pub end: u64,
}

impl<B: MemoryBackend> MemoryBackend for Clip<B> {
    fn reserve(&mut self, base: u64, len: u64) -> io::Result<()> {
        let (s, e) = (base.max(self.start), (base + len).min(self.end));
        if s < e { self.inner.reserve(s, e - s) } else { Ok(()) }
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> io::Result<()> {
        let (s, e) = (addr.max(self.start), (addr + data.len() as u64).min(self.end));
        if s < e { self.inner.write(s, &data[(s - addr) as usize..(e - addr) as usize]) } else { Ok(()) }
    }
    fn committed(&self) -> u64 {
        self.inner.committed()
    }
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        addr >= self.start && addr + out.len() as u64 <= self.end && self.inner.read(addr, out)
    }
    fn auto_reserved(&self) -> u64 {
        self.inner.auto_reserved()
    }
}

const GRANULE: u64 = 0x1_0000;

/// Anonymous private mappings at the exact addresses. Reserved as
/// `PROT_NONE` + `MAP_NORESERVE`; 64 KiB granules become read-write on the
/// first write.
#[derive(Default)]
pub struct AnonMmap {
    reserved: BTreeMap<u64, u64>,
    committed: HashSet<u64>,
    auto: u64,
}

impl AnonMmap {
    pub fn new() -> Self {
        Self::default()
    }
    fn region_of(&self, addr: u64) -> Option<(u64, u64)> {
        self.reserved.range(..=addr).next_back().filter(|(b, l)| addr < **b + **l).map(|(b, l)| (*b, *l))
    }
}

impl MemoryBackend for AnonMmap {
    fn reserve(&mut self, base: u64, len: u64) -> io::Result<()> {
        #[cfg(unix)]
        {
            // SAFETY: MAP_FIXED_NOREPLACE never replaces an existing mapping.
            let p = unsafe {
                libc::mmap(
                    base as *mut libc::c_void,
                    len as usize,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            if p as u64 != base {
                // Old kernels ignore the flag and treat it as a hint.
                unsafe { libc::munmap(p, len as usize) };
                return Err(io::Error::other(format!("mapped at {:#x}, not {base:#x}", p as u64)));
            }
        }
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
            let p = unsafe { VirtualAlloc(base as *const std::ffi::c_void, len as usize, MEM_RESERVE, PAGE_NOACCESS) };
            if p.is_null() {
                return Err(io::Error::last_os_error());
            }
            if p as u64 != base {
                unsafe { VirtualFree(p, 0, MEM_RELEASE) };
                return Err(io::Error::other(format!("mapped at {:#x}, not {base:#x}", p as u64)));
            }
        }
        self.reserved.insert(base, len);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let end = addr + data.len() as u64;
        // Memory the recorder held outside the listed regions (its upload
        // arena): mapped on demand, granule by granule.
        let mut g = addr & !(GRANULE - 1);
        while g < end {
            if self.region_of(g).is_none() {
                #[cfg(unix)]
                {
                    // SAFETY: MAP_FIXED_NOREPLACE never replaces a mapping.
                    let p = unsafe {
                        libc::mmap(
                            g as *mut libc::c_void,
                            GRANULE as usize,
                            libc::PROT_READ | libc::PROT_WRITE,
                            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                            -1,
                            0,
                        )
                    };
                    if p == libc::MAP_FAILED || p as u64 != g {
                        return Err(io::Error::other(format!("{g:#x} is outside the reserved regions and cannot be mapped")));
                    }
                }
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
                    let p = unsafe { VirtualAlloc(g as *const std::ffi::c_void, GRANULE as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
                    if p.is_null() || p as u64 != g {
                        if !p.is_null() {
                            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
                        }
                        return Err(io::Error::other(format!("{g:#x} is outside the reserved regions and cannot be mapped")));
                    }
                }
                self.reserved.insert(g, GRANULE);
                self.committed.insert(g);
                self.auto += 1;
            }
            g += GRANULE;
        }
        let mut g = addr & !(GRANULE - 1);
        while g < end {
            if self.committed.insert(g) {
                #[cfg(unix)]
                {
                    // SAFETY: the granule lies inside a range we reserved.
                    let r = unsafe {
                        libc::mprotect(g as *mut libc::c_void, GRANULE as usize, libc::PROT_READ | libc::PROT_WRITE)
                    };
                    if r != 0 {
                        self.committed.remove(&g);
                        return Err(io::Error::last_os_error());
                    }
                }
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
                    let p = unsafe { VirtualAlloc(g as *const std::ffi::c_void, GRANULE as usize, MEM_COMMIT, PAGE_READWRITE) };
                    if p.is_null() {
                        self.committed.remove(&g);
                        return Err(io::Error::last_os_error());
                    }
                }
            }
            g += GRANULE;
        }
        // SAFETY: committed above, inside our reservation.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) };
        Ok(())
    }

    fn committed(&self) -> u64 {
        self.committed.len() as u64 * GRANULE
    }

    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        let end = addr + out.len() as u64;
        let mut g = addr & !(GRANULE - 1);
        while g < end {
            if self.region_of(g).is_none() {
                return false;
            }
            g += GRANULE;
        }
        let mut at = addr;
        while at < end {
            let g = at & !(GRANULE - 1);
            let n = ((g + GRANULE).min(end) - at) as usize;
            let dst = &mut out[(at - addr) as usize..][..n];
            if self.committed.contains(&g) {
                // SAFETY: a committed granule of ours.
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, dst.as_mut_ptr(), n) };
            } else {
                dst.fill(0); // reserved, never written: zero, as in the snapshot
            }
            at += n as u64;
        }
        true
    }

    fn auto_reserved(&self) -> u64 {
        self.auto
    }
}

/// A mapping of this process (from `/proc/self/maps`).
#[derive(Clone, Debug)]
pub struct HostMapping {
    pub start: u64,
    pub end: u64,
    pub name: String,
}

pub fn self_maps() -> Vec<HostMapping> {
    #[cfg(unix)]
    {
        let text = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        text.lines()
            .filter_map(|l| {
                let mut f = l.split_whitespace();
                let (s, e) = f.next()?.split_once('-')?;
                let name = f.nth(4).unwrap_or("").to_owned();
                Some(HostMapping { start: u64::from_str_radix(s, 16).ok()?, end: u64::from_str_radix(e, 16).ok()?, name })
            })
            .collect()
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};
        let mut out = Vec::new();
        let mut cur = 0usize;
        let limit = 0x7fff_ffff_ffffusize;
        while cur < limit {
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe {
                VirtualQuery(cur as *const std::ffi::c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>())
            };
            if got == 0 || mbi.RegionSize == 0 {
                break;
            }
            let start = mbi.BaseAddress as u64;
            let end = start.saturating_add(mbi.RegionSize as u64);
            if mbi.State != MEM_FREE {
                out.push(HostMapping { start, end, name: String::new() });
            }
            cur = match (mbi.BaseAddress as usize).checked_add(mbi.RegionSize) {
                Some(n) if n > cur => n,
                _ => break,
            };
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct Collision {
    pub span: (u64, u64),
    pub with: HostMapping,
}

/// The title spans that overlap what this process already has mapped.
pub fn collisions(spans: &[(u64, u64)], maps: &[HostMapping]) -> Vec<Collision> {
    let mut out = Vec::new();
    for &(s, e) in spans {
        for m in maps {
            if m.start < e && s < m.end {
                out.push(Collision { span: (s, e), with: m.clone() });
            }
        }
    }
    out
}

/// A set of disjoint half-open ranges, merged on insert.
#[derive(Default, Clone, Debug)]
pub struct RangeSet(pub BTreeMap<u64, u64>);

impl RangeSet {
    pub fn insert(&mut self, mut s: u64, mut e: u64) {
        if s >= e {
            return;
        }
        if let Some((&ps, &pe)) = self.0.range(..=s).next_back()
            && pe >= s
        {
            s = ps;
            e = e.max(pe);
        }
        let following: Vec<u64> = self.0.range(s..=e).map(|(&k, _)| k).collect();
        for k in following {
            let ke = self.0.remove(&k).unwrap();
            e = e.max(ke);
        }
        self.0.insert(s, e);
    }
    pub fn total(&self) -> u64 {
        self.0.iter().map(|(s, e)| e - s).sum()
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.0.iter().map(|(&s, &e)| (s, e))
    }
}

#[derive(Default, Debug)]
pub struct Report {
    pub regions_requested: usize,
    pub regions_reserved: usize,
    pub reserve_failures: Vec<(u64, u64, String)>,
    pub collisions: Vec<Collision>,
    pub snapshot_blocks: u64,
    pub snapshot_bytes: u64,
    pub event_memory: u64,
    pub event_memory_bytes: u64,
    pub event_same: u64,
    pub event_same_bytes: u64,
    pub frames_applied: u32,
    pub frames_in_capture: u32,
    pub write_failures: u64,
    pub first_write_failures: Vec<(u64, u64, String)>,
    /// Union of every written byte.
    pub written: RangeSet,
    pub committed_bytes: u64,
    pub auto_reserved_granules: u64,
    /// `SAME` events whose recorded hash was checked against the restored bytes.
    pub same_matched: u64,
    pub same_mismatched: u64,
    pub same_unverifiable: u64,
    /// `SAME` events whose bytes in `same.bin` do not hash to the recorded hash.
    pub same_file_bad: u64,
    /// The first mismatching `SAME` events: (addr, len, presents seen so far).
    pub first_same_mismatches: Vec<(u64, u32, u32)>,
}

/// Restores the capture in `folder` into `backend`, applying events up to
/// the `upto_frames`-th present (`None`: all but the last present).
pub fn restore(folder: &Path, backend: &mut dyn MemoryBackend, upto_frames: Option<u32>) -> io::Result<Report> {
    let mut rep = Report::default();
    let regs: Regions = regions::load(&folder.join("regions.txt"))?;
    let spans = regs.merged();
    rep.regions_requested = spans.len();
    rep.collisions = collisions(&spans, &self_maps());
    for &(s, e) in &spans {
        match backend.reserve(s, e - s) {
            Ok(()) => rep.regions_reserved += 1,
            Err(err) => rep.reserve_failures.push((s, e, err.to_string())),
        }
    }

    // Frame count of the capture, to resolve the default.
    let mut frames_total = 0u32;
    Reader::open(&folder.join("events.bin"))?.for_each(|e| {
        if e.kind == event::FRAME {
            frames_total += 1;
        }
        true
    })?;
    rep.frames_in_capture = frames_total;
    let upto = upto_frames.unwrap_or(frames_total.saturating_sub(1)).min(frames_total);

    let note = |rep: &mut Report, addr: u64, len: u64, r: io::Result<()>| match r {
        Ok(()) => rep.written.insert(addr, addr + len),
        Err(e) => {
            rep.write_failures += 1;
            if rep.first_write_failures.len() < 8 {
                rep.first_write_failures.push((addr, len, e.to_string()));
            }
        }
    };

    // The snapshot (the window's start), then the events.
    let mut mem = MemReader::open(&folder.join("memory.bin"))?;
    let mut block = Vec::new();
    while let Some(at) = mem.next_block(&mut block)? {
        rep.snapshot_blocks += 1;
        rep.snapshot_bytes += block.len() as u64;
        let r = backend.write(at, &block);
        note(&mut rep, at, block.len() as u64, r);
    }

    let same_file = std::fs::File::open(folder.join("same.bin")).ok();
    let mut buf = Vec::new();
    let mut frames = 0u32;
    if upto > 0 {
        let mut reader = Reader::open(&folder.join("events.bin"))?;
        let mut err = None;
        reader.for_each(|e| {
            match e.parse() {
                Parsed::Memory { addr, data } => {
                    rep.event_memory += 1;
                    rep.event_memory_bytes += data.len() as u64;
                    let r = backend.write(addr, data);
                    note(&mut rep, addr, data.len() as u64, r);
                }
                Parsed::Same { addr, len, hash, offset } => {
                    rep.event_same += 1;
                    rep.event_same_bytes += len as u64;
                    let Some(f) = &same_file else {
                        err = Some(io::Error::other("a SAME event but no same.bin"));
                        return false;
                    };
                    buf.resize(len as usize, 0);
                    if let Err(e) = read_exact_at(f, &mut buf, offset) {
                        err = Some(e);
                        return false;
                    }
                    // The hash says what the bytes were when recorded; check
                    // what the restore holds there before them (they must
                    // be those bytes).
                    if blake3::hash(&buf).as_bytes()[..16] != *hash {
                        rep.same_file_bad += 1;
                    }
                    let mut held = vec![0u8; len as usize];
                    if backend.read(addr, &mut held) {
                        if blake3::hash(&held).as_bytes()[..16] == *hash {
                            rep.same_matched += 1;
                        } else {
                            rep.same_mismatched += 1;
                            if rep.first_same_mismatches.len() < 12 {
                                rep.first_same_mismatches.push((addr, len, frames));
                            }
                        }
                    } else {
                        rep.same_unverifiable += 1;
                    }
                    let r = backend.write(addr, &buf);
                    note(&mut rep, addr, len as u64, r);
                }
                Parsed::Frame(_) => {
                    frames += 1;
                    if frames >= upto {
                        return false;
                    }
                }
                _ => {}
            }
            true
        })?;
        if let Some(e) = err {
            return Err(e);
        }
    }
    rep.frames_applied = frames;
    rep.committed_bytes = backend.committed();
    rep.auto_reserved_granules = backend.auto_reserved();
    Ok(rep)
}

impl MemoryBackend for Box<dyn MemoryBackend> {
    fn reserve(&mut self, base: u64, len: u64) -> io::Result<()> {
        (**self).reserve(base, len)
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> io::Result<()> {
        (**self).write(addr, data)
    }
    fn committed(&self) -> u64 {
        (**self).committed()
    }
    fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        (**self).read(addr, out)
    }
    fn auto_reserved(&self) -> u64 {
        (**self).auto_reserved()
    }
}

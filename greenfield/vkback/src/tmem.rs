//! Title memory on the GPU through umem: ranges are committed at the title's
//! own addresses (so the CPU address is the title address), filled from the
//! capture (sparse restore) and reached by buffer device address.
use frame::scan::Scan;
use std::collections::BTreeMap;
use std::sync::Arc;
use umem::{Block, Kind, Memory};

const PAGE: u64 = 64 << 10;

pub struct TitleMemory {
    pub m: Arc<Memory>,
    blocks: Vec<Block>,
    /// Committed ranges (start -> end).
    committed: BTreeMap<u64, u64>,
    /// CPU writes (MEMORY/SAME events) after the restore, applied as the replay reaches their sequence number.
    pending: Vec<(u64, u64, Vec<u8>)>,
    next: usize,
    pub applied_bytes: u64,
}

/// Merges ranges, aligned out to 64 KiB.
pub fn merge(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = ranges.iter().filter(|r| r.1 > 0).map(|&(a, n)| (a & !(PAGE - 1), (a + n + PAGE - 1) & !(PAGE - 1))).collect();
    v.sort();
    let mut out: Vec<(u64, u64)> = vec![];
    for (s, e) in v {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

impl TitleMemory {
    pub fn new(m: Arc<Memory>) -> TitleMemory {
        TitleMemory { m, blocks: vec![], committed: BTreeMap::new(), pending: vec![], next: 0, applied_bytes: 0 }
    }

    pub fn is_committed(&self, addr: u64, len: u64) -> bool {
        match self.committed.range(..=addr).next_back() {
            Some((_, &e)) => addr + len.max(1) <= e,
            None => false,
        }
    }

    /// Commits and fills `ranges` (merged, 64 KiB aligned) as of `upto_seq`; returns bytes committed.
    pub fn restore(&mut self, scan: &Scan, ranges: &[(u64, u64)], upto_seq: u64, batch: u64) -> Result<u64, String> {
        let todo: Vec<(u64, u64)> = merge(ranges).into_iter().filter(|&(s, e)| !self.is_committed(s, e - s)).collect();
        let mut total = 0;
        let mut i = 0;
        while i < todo.len() {
            let mut group = vec![];
            let mut bytes = 0;
            while i < todo.len() && (bytes == 0 || bytes + (todo[i].1 - todo[i].0) <= batch) {
                bytes += todo[i].1 - todo[i].0;
                group.push(todo[i]);
                i += 1;
            }
            let g: Vec<(u64, u64)> = group.iter().map(|&(s, e)| (s, e - s)).collect();
            let sparse = frame::memrestore::restore_ranges(scan, &g, upto_seq).map_err(|e| e.to_string())?;
            for &(s, e) in &group {
                let kind = match std::env::var("VKB_TITLE_KIND").as_deref() { Ok("gttwc") => Kind::GttWriteCombined, Ok("gttc") => Kind::GttCached, _ => Kind::Vram };
                let b = self.m.commit(kind, s as usize, e - s).map_err(|er| format!("commit {s:#x}+{:#x}: {er:?}", e - s))?;
                // Vram is write-combined: write forward in 1 MiB chunks.
                let mut buf = vec![0u8; 1 << 20];
                let mut a = s;
                while a < e {
                    let n = ((e - a) as usize).min(buf.len());
                    if !sparse.read(a, &mut buf[..n]) {
                        buf[..n].fill(0);
                        // pages not held read as zero
                    }
                    unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), a as *mut u8, n) };
                    a += n as u64;
                }
                self.blocks.push(b);
                self.committed.insert(s, e);
                total += e - s;
            }
        }
        Ok(total)
    }

    /// Collects the CPU writes of (from_seq, to_seq] that hit committed memory.
    pub fn collect_writes(&mut self, scan: &Scan, from_seq: u64, to_seq: u64) -> Result<(u64, usize), String> {
        use vicrec::event::{Parsed, Reader};
        let same = std::fs::File::open(scan.folder.join("same.bin")).ok();
        let mut r = Reader::open(&scan.folder.join("events.bin")).map_err(|e| e.to_string())?;
        let committed = self.committed.clone();
        let mut out: Vec<(u64, u64, Vec<u8>)> = vec![];
        let mut bytes = 0u64;
        let mut buf = Vec::new();
        let clip = |addr: u64, data: &[u8], seq: u64, out: &mut Vec<(u64, u64, Vec<u8>)>, bytes: &mut u64| {
            let end = addr + data.len() as u64;
            // committed ranges overlapping [addr, end)
            for (&s, &e) in committed.range(..end).rev().take(64) {
                if e <= addr {
                    break;
                }
                let (a, b) = (addr.max(s), end.min(e));
                if a < b {
                    out.push((seq, a, data[(a - addr) as usize..(b - addr) as usize].to_vec()));
                    *bytes += b - a;
                }
            }
        };
        r.for_each(|e| {
            if e.seq > to_seq {
                return false;
            }
            if e.seq <= from_seq {
                return true;
            }
            match e.parse() {
                Parsed::Memory { addr, data } => clip(addr, data, e.seq, &mut out, &mut bytes),
                Parsed::Same { addr, len, offset, .. } => {
                    if let Some(f) = &same {
                        buf.resize(len as usize, 0);
                        if read_exact_at(f, &mut buf, offset).is_ok() {
                            clip(addr, &buf, e.seq, &mut out, &mut bytes);
                        }
                    }
                }
                _ => {}
            }
            true
        })
        .map_err(|e| e.to_string())?;
        out.sort_by_key(|x| x.0);
        let n = out.len();
        self.pending = out;
        self.next = 0;
        Ok((bytes, n))
    }

    /// Whether CPU writes up to `seq` are still waiting to be applied.
    pub fn pending_until(&self, seq: u64) -> bool {
        self.pending.get(self.next).is_some_and(|w| w.0 <= seq)
    }

    /// Applies the collected CPU writes up to `seq` (called before a submit).
    pub fn apply_until(&mut self, seq: u64) -> u64 {
        let mut n = 0;
        while let Some((s, a, d)) = self.pending.get(self.next) {
            if *s > seq {
                break;
            }
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), *a as *mut u8, d.len()) };
            n += d.len() as u64;
            self.next += 1;
        }
        self.applied_bytes += n;
        n
    }

    /// (buffer, offset in it, device address) of a title address.
    pub fn locate(&self, addr: u64) -> Option<umem::GpuLocation> {
        self.m.locate(addr as usize)
    }

    /// `locate` for a range of `len` bytes: `remaining` reaches as far as the range stays one GPU range
    /// (`Memory::span_of`: the sparse window, or the mappings that follow in the same buffer object). Pool views are
    /// mapped 64 KiB at a time, so `locate`'s mapping ends long before the bytes behind it stop being the title's next bytes; a buffer view bound with that length
    /// read 0 past the first 64 KiB (vk36: 3.58M views cut, the culling's instance table among them).
    pub fn map_gen(&self) -> u64 {
        self.m.map_gen()
    }

    pub fn locate_span(&self, addr: u64, len: u64) -> Option<umem::GpuLocation> {
        // Every caller sets up a read (or write) of these bytes for the work being recorded (map-order counter).
        crate::maporder::check(addr, len);
        self.m.locate_span(addr as usize, len)
    }

    pub fn device_address(&self, addr: u64) -> Option<u64> {
        self.locate(addr).map(|l| l.device_address)
    }

    /// (backing address, bytes left in the mapping) of a title address (`Memory::backing_of`): the same value for
    /// every view of the same pages, in sparse-window mode too. The identity `texwatch` matches writes by.
    pub fn backing(&self, addr: u64) -> Option<(u64, u64)> {
        self.m.backing_of(addr as usize)
    }

    /// The backing ranges (address, length) of title memory [addr, addr + len), joined where they continue;
    /// None when part of it is not umem memory.
    pub fn backing_ranges(&self, addr: u64, len: u64) -> Option<Vec<(u64, u64)>> {
        let mut out: Vec<(u64, u64)> = vec![];
        let mut at = 0u64;
        while at < len {
            let (b, remaining) = self.backing(addr + at)?;
            let n = remaining.max(1).min(len - at);
            match out.last_mut() {
                Some((s, l)) if *s + *l == b => *l += n,
                _ => out.push((b, n)),
            }
            at += n;
        }
        Some(out)
    }

    /// `backing_ranges` of the parts of [addr, addr + len) that are umem memory now, the rest left out (looked for
    /// page by page, 64 KiB): what the write matching can know of a texture whose refill was refused because part
    /// of it is missing (`texwatch`).
    pub fn backing_held(&self, addr: u64, len: u64) -> Vec<(u64, u64)> {
        const PAGE: u64 = crate::texwatch::PAGE;
        let mut out: Vec<(u64, u64)> = vec![];
        let mut at = 0u64;
        while at < len {
            let Some((b, remaining)) = self.backing(addr + at) else {
                at = ((addr + at) / PAGE + 1) * PAGE - addr;
                continue;
            };
            let n = remaining.max(1).min(len - at);
            match out.last_mut() {
                Some((s, l)) if *s + *l == b => *l += n,
                _ => out.push((b, n)),
            }
            at += n;
        }
        out
    }
}

impl Drop for TitleMemory {
    fn drop(&mut self) {
        for b in self.blocks.drain(..) {
            let _ = self.m.decommit(&b);
        }
    }
}

#[allow(unused_mut)]
fn read_exact_at(f: &std::fs::File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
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
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "unexpected EOF"));
            }
            offset += n as u64;
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

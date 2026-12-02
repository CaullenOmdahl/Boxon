//! Sparse restore of chosen address ranges of title memory at an event
//! sequence number: `memory.bin` (window start), then every MEMORY and SAME
//! event up to `upto_seq`. Only the asked pages are held.

use crate::scan::Scan;
use crate::snapshot::{self, SparseMemory};
use std::fs::File;
use std::io;
use vicrec::event::{Parsed, Reader};

#[allow(unused_mut)]
fn read_exact_at(f: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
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

/// Restores `ranges` (start, length). Pages nothing wrote read as zeros.
pub fn restore_ranges(scan: &Scan, ranges: &[(u64, u64)], upto_seq: u64) -> io::Result<SparseMemory> {
    let mut mem = SparseMemory::default();
    for &(a, n) in ranges {
        mem.want(a, n);
    }
    snapshot::walk(&scan.folder.join("memory.bin"), &mut mem)?;
    let same = File::open(scan.folder.join("same.bin")).ok();
    let mut buf = Vec::new();
    let mut r = Reader::open(&scan.folder.join("events.bin"))?;
    r.for_each(|e| {
        if e.seq > upto_seq {
            return false;
        }
        match e.parse() {
            Parsed::Memory { addr, data } => {
                if mem.wants(addr, data.len() as u64) {
                    mem.write(addr, data);
                }
            }
            Parsed::Same { addr, len, offset, .. } => {
                if mem.wants(addr, u64::from(len)) {
                    if let Some(f) = &same {
                        buf.resize(len as usize, 0);
                        if read_exact_at(f, &mut buf, offset).is_ok() {
                            mem.write(addr, &buf);
                        }
                    }
                }
            }
            _ => {}
        }
        true
    })?;
    Ok(mem)
}

/// Memory to read at a point in the event stream.
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    /// The bytes as they are just before the event with this sequence number.
    pub seq: u64,
    pub addr: u64,
    pub len: u64,
}

/// Reads each probe's bytes as of its sequence number (`memory.bin`, then
/// MEMORY and SAME events before it), in one pass over the events. Only the
/// probed pages are held. `None` for a probe whose pages are unavailable.
pub fn restore_probes(scan: &Scan, probes: &[Probe]) -> io::Result<Vec<Option<Vec<u8>>>> {
    let mut mem = SparseMemory::default();
    for p in probes {
        mem.want(p.addr, p.len);
    }
    snapshot::walk(&scan.folder.join("memory.bin"), &mut mem)?;
    let same = File::open(scan.folder.join("same.bin")).ok();
    let mut order: Vec<usize> = (0..probes.len()).collect();
    order.sort_by_key(|&i| probes[i].seq);
    let mut out: Vec<Option<Vec<u8>>> = vec![None; probes.len()];
    let mut next = 0usize;
    let take = |mem: &SparseMemory, p: &Probe| {
        let mut b = vec![0u8; p.len as usize];
        mem.read(p.addr, &mut b).then_some(b)
    };
    let mut buf = Vec::new();
    let mut r = Reader::open(&scan.folder.join("events.bin"))?;
    r.for_each(|e| {
        while next < order.len() && probes[order[next]].seq <= e.seq {
            out[order[next]] = take(&mem, &probes[order[next]]);
            next += 1;
        }
        if next >= order.len() {
            return false;
        }
        match e.parse() {
            Parsed::Memory { addr, data } => {
                if mem.wants(addr, data.len() as u64) {
                    mem.write(addr, data);
                }
            }
            Parsed::Same { addr, len, offset, .. } => {
                if mem.wants(addr, u64::from(len)) {
                    if let Some(f) = &same {
                        buf.resize(len as usize, 0);
                        if read_exact_at(f, &mut buf, offset).is_ok() {
                            mem.write(addr, &buf);
                        }
                    }
                }
            }
            _ => {}
        }
        true
    })?;
    while next < order.len() {
        out[order[next]] = take(&mem, &probes[order[next]]);
        next += 1;
    }
    Ok(out)
}

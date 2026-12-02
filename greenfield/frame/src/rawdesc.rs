//! Full 32-byte descriptor slots for 12-byte slot reads: a sparse restore of
//! the view heap (`memory.bin` snapshot, then the window's MEMORY and SAME
//! events in order), so that at each 12-byte read the slot's other 20 bytes
//! are what the title had written by then.

use crate::scan::Scan;
use crate::snapshot::{self, SparseMemory};
use std::collections::HashMap;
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

/// A slot's 32 bytes at the time of a read.
pub type Slot32 = [u8; 32];

/// For every slot read (index into `scan.log.slots`) accepted by `want`, the
/// whole 32-byte slot after the read. Holds `heap` (start, bytes) sparsely:
/// ~40 MB for the main view heap.
pub fn collect(scan: &Scan, heap: (u64, u64), want: impl Fn(usize) -> bool) -> io::Result<HashMap<usize, Slot32>> {
    let mut mem = SparseMemory::default();
    mem.want(heap.0, heap.1);
    snapshot::walk(&scan.folder.join("memory.bin"), &mut mem)?;
    let same = File::open(scan.folder.join("same.bin")).ok();
    let (lo, hi) = (heap.0, heap.0 + heap.1);
    let mut out = HashMap::new();
    let mut k = 0usize; // index of the next 12-byte read
    let mut buf = Vec::new();
    let mut r = Reader::open(&scan.folder.join("events.bin"))?;
    r.for_each(|e| {
        match e.parse() {
            Parsed::Memory { addr, data } if data.len() == 12 => {
                if addr >= lo && addr + 12 <= hi {
                    mem.write(addr, data);
                    if want(k) {
                        let a = addr & !31;
                        let mut s = [0u8; 32];
                        if mem.read(a, &mut s) {
                            out.insert(k, s);
                        }
                    }
                }
                k += 1;
            }
            Parsed::Memory { addr, data } => {
                if addr < hi && addr + data.len() as u64 > lo {
                    mem.write(addr, data);
                }
            }
            Parsed::Same { addr, len, offset, .. } => {
                if addr < hi && addr + u64::from(len) > lo {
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
    Ok(out)
}

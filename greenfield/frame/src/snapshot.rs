//! Sparse reads of `memory.bin` (magics `BOXMEM03`, and the older `02` and `01`, all decided by
//! `boxrec::memfile::records_body`; format see `boxrec::memfile`): the headers are walked (and the
//! stored bytes skipped by seeking) to collect the snapshot's ranges, and only blocks that overlap
//! a wanted address are decompressed. Never a full restore.

use boxrec::restore::RangeSet;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Title memory held sparsely: only the 4 KiB pages asked for.
#[derive(Default)]
pub struct SparseMemory {
    pages: HashMap<u64, Box<[u8; 4096]>>,
}

impl SparseMemory {
    pub fn want(&mut self, addr: u64, len: u64) {
        let (mut p, end) = (addr & !4095, addr + len);
        while p < end {
            self.pages.entry(p).or_insert_with(|| Box::new([0u8; 4096]));
            p += 4096;
        }
    }
    pub fn wants(&self, addr: u64, len: u64) -> bool {
        let (mut p, end) = (addr & !4095, addr + len);
        while p < end {
            if self.pages.contains_key(&p) {
                return true;
            }
            p += 4096;
        }
        false
    }
    /// Writes the part of `data` (at `addr`) that lands on wanted pages.
    pub fn write(&mut self, addr: u64, data: &[u8]) {
        let end = addr + data.len() as u64;
        let mut p = addr & !4095;
        while p < end {
            if let Some(page) = self.pages.get_mut(&p) {
                let (s, e) = (addr.max(p), end.min(p + 4096));
                page[(s - p) as usize..(e - p) as usize].copy_from_slice(&data[(s - addr) as usize..(e - addr) as usize]);
            }
            p += 4096;
        }
    }
    /// Reads `out.len()` bytes; false when a page was not asked for.
    pub fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        let end = addr + out.len() as u64;
        let mut p = addr & !4095;
        while p < end {
            let Some(page) = self.pages.get(&p) else { return false };
            let (s, e) = (addr.max(p), end.min(p + 4096));
            out[(s - addr) as usize..(e - addr) as usize].copy_from_slice(&page[(s - p) as usize..(e - p) as usize]);
            p += 4096;
        }
        true
    }
    pub fn resident_bytes(&self) -> usize {
        self.pages.len() * 4096
    }
}

/// What a walk of `memory.bin` found.
#[derive(Default)]
pub struct SnapshotInfo {
    /// Every block of the snapshot.
    pub ranges: RangeSet,
    pub blocks: u64,
    pub bytes: u64,
    /// Blocks decompressed (they overlapped a wanted page).
    pub read_blocks: u64,
}

fn unpack(stored: &[u8], len: usize, out: &mut Vec<u8>) -> io::Result<()> {
    out.clear();
    if stored.len() == len {
        out.extend_from_slice(stored);
        return Ok(());
    }
    out.resize(len, 0);
    let n = lz4_flex::block::decompress_into(stored, out).map_err(io::Error::other)?;
    if n != len {
        return Err(io::Error::other("LZ4 block of the wrong length"));
    }
    Ok(())
}

/// Walks `memory.bin`; blocks overlapping pages `mem` wants are written into it.
pub fn walk(path: &Path, mem: &mut SparseMemory) -> io::Result<SnapshotInfo> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut side = File::open(path)?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    // INVARIANT (#267): the magics are `boxrec::memfile`'s (`03` read and written, `02` read, `01`
    // read); one decision for both readers of `memory.bin`.
    let v2 = boxrec::memfile::records_body(&magic)
        .ok_or_else(|| io::Error::other("not a Boxon memory snapshot"))?;
    let mut info = SnapshotInfo::default();
    let mut index: HashMap<u64, (u64, u32, u32)> = HashMap::new();
    let mut pos = 8u64;
    let (mut stored, mut plain) = (Vec::new(), Vec::new());
    let get = |f: &mut BufReader<File>, n: usize| -> io::Result<Option<Vec<u8>>> {
        let mut b = vec![0u8; n];
        let mut got = 0;
        while got < n {
            match f.read(&mut b[got..])? {
                0 if got == 0 => return Ok(None),
                0 => return Err(io::Error::other("memory.bin cut off")),
                k => got += k,
            }
        }
        Ok(Some(b))
    };
    loop {
        if !v2 {
            let Some(h) = get(&mut f, 12)? else { break };
            let at = u64::from_le_bytes(h[..8].try_into().unwrap());
            let len = u32::from_le_bytes(h[8..].try_into().unwrap()) as u64;
            info.ranges.insert(at, at + len);
            (info.blocks, info.bytes) = (info.blocks + 1, info.bytes + len);
            if mem.wants(at, len) {
                stored.resize(len as usize, 0);
                f.read_exact(&mut stored)?;
                mem.write(at, &stored);
                info.read_blocks += 1;
            } else {
                f.seek_relative(len as i64)?;
            }
            continue;
        }
        let Some(k) = get(&mut f, 1)? else { break };
        match k[0] {
            1 => {
                let h = get(&mut f, 16)?.ok_or_else(|| io::Error::other("cut off"))?;
                let at = u64::from_le_bytes(h[..8].try_into().unwrap());
                let len = u32::from_le_bytes(h[8..12].try_into().unwrap());
                let slen = u32::from_le_bytes(h[12..].try_into().unwrap());
                index.insert(at, (pos + 17, slen, len));
                info.ranges.insert(at, at + u64::from(len));
                (info.blocks, info.bytes) = (info.blocks + 1, info.bytes + u64::from(len));
                if mem.wants(at, u64::from(len)) {
                    stored.resize(slen as usize, 0);
                    f.read_exact(&mut stored)?;
                    unpack(&stored, len as usize, &mut plain)?;
                    mem.write(at, &plain);
                    info.read_blocks += 1;
                } else {
                    f.seek_relative(i64::from(slen))?;
                }
                pos += 17 + u64::from(slen);
            }
            2 => {
                let h = get(&mut f, 20)?.ok_or_else(|| io::Error::other("cut off"))?;
                pos += 21;
                let at = u64::from_le_bytes(h[..8].try_into().unwrap());
                let len = u32::from_le_bytes(h[8..12].try_into().unwrap());
                let from = u64::from_le_bytes(h[12..].try_into().unwrap());
                info.ranges.insert(at, at + u64::from(len));
                (info.blocks, info.bytes) = (info.blocks + 1, info.bytes + u64::from(len));
                if mem.wants(at, u64::from(len)) {
                    let &(off, slen, dlen) = index.get(&from).ok_or_else(|| io::Error::other("copy names unseen record"))?;
                    if dlen != len {
                        return Err(io::Error::other("a copy of another length"));
                    }
                    side.seek(SeekFrom::Start(off))?;
                    stored.resize(slen as usize, 0);
                    side.read_exact(&mut stored)?;
                    unpack(&stored, len as usize, &mut plain)?;
                    mem.write(at, &plain);
                    info.read_blocks += 1;
                }
            }
            k => return Err(io::Error::other(format!("unknown memory.bin record {k}"))),
        }
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A temp file removed on drop.
    struct Tmp(std::path::PathBuf);
    impl Tmp {
        fn with(name: &str, bytes: &[u8]) -> Tmp {
            let p = std::env::temp_dir()
                .join(format!("frame-snapshot-test-{}-{name}", std::process::id()));
            std::fs::write(&p, bytes).unwrap();
            Tmp(p)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The pre-rename magics as bytes, with the given version digits.
    fn old_magic(version: &[u8; 2]) -> [u8; 8] {
        let mut m = [0x56, 0x49, 0x43, 0x4D, 0x45, 0x4D, 0, 0];
        m[6..].copy_from_slice(version);
        m
    }

    /// Records body of `03` / `02`: one plain data record at `0x1000`.
    fn records() -> Vec<u8> {
        let mut b = vec![1u8];
        b.extend_from_slice(&0x1000u64.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(b"ABCD");
        b
    }

    /// Body of `01`: addr, len, plain bytes.
    fn plain() -> Vec<u8> {
        let mut b = 0x1000u64.to_le_bytes().to_vec();
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(b"ABCD");
        b
    }

    /// Walks a file of `magic` + `body` wanting the page at `0x1000`: the bytes read back, and the
    /// walk's block count.
    fn walk_file(name: &str, magic: &[u8; 8], body: &[u8]) -> io::Result<([u8; 4], u64)> {
        let mut bytes = magic.to_vec();
        bytes.extend_from_slice(body);
        let tmp = Tmp::with(name, &bytes);
        let mut mem = SparseMemory::default();
        mem.want(0x1000, 4);
        let info = walk(&tmp.0, &mut mem)?;
        let mut out = [0u8; 4];
        assert!(mem.read(0x1000, &mut out));
        Ok((out, info.blocks))
    }

    #[test]
    fn walk_reads_v03_v02_and_v01_the_same() {
        let v3 = walk_file("v3", boxrec::memfile::MAGIC, &records()).unwrap();
        let v2 = walk_file("v2", &old_magic(b"02"), &records()).unwrap();
        let v1 = walk_file("v1", &old_magic(b"01"), &plain()).unwrap();
        assert_eq!(v3, (*b"ABCD", 1));
        assert_eq!(v2, v3);
        assert_eq!(v1, v3);
    }

    #[test]
    fn walk_refuses_unknown_magics() {
        for (name, magic) in [
            ("x4", *b"BOXMEM04"),
            ("x0", [0u8; 8]),
            ("xnew2", *b"BOXMEM02"),
        ] {
            let err = walk_file(name, &magic, &records()).unwrap_err();
            assert_eq!(err.to_string(), "not a Boxon memory snapshot", "{name}");
        }
    }
}

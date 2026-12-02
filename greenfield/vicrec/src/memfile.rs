//! `memory.bin` (from `snapshot.rs`): the committed, non-zero title memory
//! at the window's start in 64 KiB blocks, in no particular order.
//!
//! `VICMEM02`: records `1` data (addr u64, len u32, stored len u32, bytes:
//! an LZ4 block, or plain when stored len == len) and `2` copy (addr u64,
//! len u32, source addr u64 of an earlier data record with the same bytes).
//! `VICMEM01`: addr u64, len u32, plain bytes.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const V2: &[u8; 8] = b"VICMEM02";
const V1: &[u8; 8] = b"VICMEM01";

pub struct MemReader {
    file: BufReader<File>,
    /// A second handle to re-read the data record a copy names.
    side: File,
    v2: bool,
    pos: u64,
    /// Data records by address: (offset of the stored bytes, stored len, len).
    index: std::collections::HashMap<u64, (u64, u32, u32)>,
    stored: Vec<u8>,
}

fn rd<const N: usize>(r: &mut impl Read) -> io::Result<Option<[u8; N]>> {
    let mut b = [0u8; N];
    let mut got = 0;
    while got < N {
        match r.read(&mut b[got..])? {
            0 if got == 0 => return Ok(None),
            0 => return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "memory.bin cut off")),
            n => got += n,
        }
    }
    Ok(Some(b))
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

impl MemReader {
    pub fn open(path: &Path) -> io::Result<MemReader> {
        let mut file = BufReader::with_capacity(8 << 20, File::open(path)?);
        let magic = rd::<8>(&mut file)?.ok_or_else(|| io::Error::other("empty memory.bin"))?;
        let v2 = match &magic {
            m if m == V2 => true,
            m if m == V1 => false,
            _ => return Err(io::Error::other("not a Boxon memory snapshot")),
        };
        Ok(MemReader {
            file,
            side: File::open(path)?,
            v2,
            pos: 8,
            index: Default::default(),
            stored: Vec::new(),
        })
    }

    /// The next block: fills `out` with its bytes and returns its address.
    pub fn next_block(&mut self, out: &mut Vec<u8>) -> io::Result<Option<u64>> {
        if !self.v2 {
            let Some(h) = rd::<12>(&mut self.file)? else { return Ok(None) };
            let at = u64::from_le_bytes(h[..8].try_into().unwrap());
            let len = u32::from_le_bytes(h[8..].try_into().unwrap()) as usize;
            out.resize(len, 0);
            self.file.read_exact(out)?;
            return Ok(Some(at));
        }
        let Some([kind]) = rd::<1>(&mut self.file)? else { return Ok(None) };
        match kind {
            1 => {
                let h = rd::<16>(&mut self.file)?.ok_or_else(|| io::Error::other("cut off"))?;
                let at = u64::from_le_bytes(h[..8].try_into().unwrap());
                let len = u32::from_le_bytes(h[8..12].try_into().unwrap());
                let slen = u32::from_le_bytes(h[12..].try_into().unwrap());
                self.index.insert(at, (self.pos + 17, slen, len));
                self.stored.resize(slen as usize, 0);
                self.file.read_exact(&mut self.stored)?;
                self.pos += 17 + slen as u64;
                unpack(&self.stored, len as usize, out)?;
                Ok(Some(at))
            }
            2 => {
                let h = rd::<20>(&mut self.file)?.ok_or_else(|| io::Error::other("cut off"))?;
                self.pos += 21;
                let at = u64::from_le_bytes(h[..8].try_into().unwrap());
                let len = u32::from_le_bytes(h[8..12].try_into().unwrap());
                let from = u64::from_le_bytes(h[12..].try_into().unwrap());
                let &(off, slen, dlen) =
                    self.index.get(&from).ok_or_else(|| io::Error::other("a copy names a data record not seen"))?;
                if dlen != len {
                    return Err(io::Error::other("a copy of another length"));
                }
                self.side.seek(SeekFrom::Start(off))?;
                self.stored.resize(slen as usize, 0);
                self.side.read_exact(&mut self.stored)?;
                unpack(&self.stored, len as usize, out)?;
                Ok(Some(at))
            }
            k => Err(io::Error::other(format!("unknown memory.bin record {k}"))),
        }
    }
}

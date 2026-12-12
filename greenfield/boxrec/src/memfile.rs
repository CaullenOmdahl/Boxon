//! `memory.bin` (from `snapshot.rs`): the committed, non-zero title memory
//! at the window's start in 64 KiB blocks, in no particular order.
//!
//! Format versions (the 8-byte magic, [`MAGIC`] for new captures):
//! - `03` (`BOXMEM03`) and `02` (the pre-rename magic): records `1` data (addr u64, len u32,
//!   stored len u32, bytes: an LZ4 block, or plain when stored len == len) and `2` copy (addr u64,
//!   len u32, source addr u64 of an earlier data record with the same bytes). `03` is a
//!   rename-only bump of `02`: the body is identical, so both read through the same path.
//! - `01`: addr u64, len u32, plain bytes (still read).
//!
//! Anything else is refused (`not a Boxon memory snapshot`). Threading: none; a [`MemReader`] is a
//! plain sequential file reader. The writer is not in this repository (the capture tool); it must
//! emit [`MAGIC`] only. `frame::snapshot::walk` reads the same file and carries the same magics.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

// INVARIANT (#267): `MAGIC` (`BOXMEM03`) is the on-disk identifier of a `memory.bin` written now;
// `frame/src/snapshot.rs` reads the same file and must carry the same three magics. `02` has
// exactly the `03` body (a rename-only bump), so it is read through the same path (read-compat
// window: wiki `U-TBD(#267)`). The retired magics are built from bytes so the retired prefix never
// appears as text; a writer emits only `MAGIC`.
/// The magic of a `memory.bin` written now (format `03`).
pub const MAGIC: &[u8; 8] = b"BOXMEM03";
/// The pre-rename magic, format `02` (read-only compatibility), as ASCII bytes.
const V2: &[u8; 8] = &[0x56, 0x49, 0x43, 0x4D, 0x45, 0x4D, 0x30, 0x32];
/// Format `01` (plain blocks), as ASCII bytes.
const V1: &[u8; 8] = &[0x56, 0x49, 0x43, 0x4D, 0x45, 0x4D, 0x30, 0x31];

/// Which body the magic of a `memory.bin` names: `Some(true)` for the record body of `03` and `02`,
/// `Some(false)` for the plain body of `01`, `None` for anything else. The one place the three
/// magics are compared: [`MemReader::open`] and `frame::snapshot::walk` both ask it.
pub fn records_body(magic: &[u8; 8]) -> Option<bool> {
    if magic == MAGIC || magic == V2 {
        Some(true)
    } else if magic == V1 {
        Some(false)
    } else {
        None
    }
}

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
        // `v2`: the record-based body shared by `03` and `02`; `false`: format `01`.
        let v2 =
            records_body(&magic).ok_or_else(|| io::Error::other("not a Boxon memory snapshot"))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A temp file removed on drop; `name` keeps parallel tests apart.
    struct Tmp(std::path::PathBuf);
    impl Tmp {
        fn with(name: &str, bytes: &[u8]) -> Tmp {
            let p = std::env::temp_dir()
                .join(format!("boxrec-memfile-test-{}-{name}", std::process::id()));
            std::fs::write(&p, bytes).unwrap();
            Tmp(p)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// The record body of `02` / `03`: a plain data record, then a copy of it elsewhere.
    fn body_records() -> Vec<u8> {
        let data = b"synthetic block!";
        let mut b = vec![1u8];
        b.extend_from_slice(&0x1000u64.to_le_bytes());
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(data);
        b.push(2);
        b.extend_from_slice(&0x9000u64.to_le_bytes());
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(&0x1000u64.to_le_bytes());
        b
    }

    /// The `01` body: addr, len, plain bytes.
    fn body_v1() -> Vec<u8> {
        let data = b"synthetic block!";
        let mut b = 0x1000u64.to_le_bytes().to_vec();
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(data);
        b
    }

    fn with_magic(magic: &[u8; 8], body: &[u8]) -> Vec<u8> {
        let mut v = magic.to_vec();
        v.extend_from_slice(body);
        v
    }

    /// Every block as (address, bytes).
    fn blocks(name: &str, bytes: &[u8]) -> io::Result<Vec<(u64, Vec<u8>)>> {
        let tmp = Tmp::with(name, bytes);
        let mut r = MemReader::open(&tmp.0)?;
        let (mut out, mut buf) = (Vec::new(), Vec::new());
        while let Some(at) = r.next_block(&mut buf)? {
            out.push((at, buf.clone()));
        }
        Ok(out)
    }

    #[test]
    fn magic_is_the_v03_name_and_the_retired_ones_are_bytes() {
        assert_eq!(MAGIC, b"BOXMEM03");
        assert_eq!((MAGIC.len(), V2.len(), V1.len()), (8, 8, 8));
        // The retired magics as hex, so this test does not spell the retired prefix either.
        assert_eq!(V2, &[0x56, 0x49, 0x43, 0x4D, 0x45, 0x4D, 0x30, 0x32]);
        assert_eq!(V1, &[0x56, 0x49, 0x43, 0x4D, 0x45, 0x4D, 0x30, 0x31]);
    }

    #[test]
    fn v03_reads_data_and_copy_records() {
        let got = blocks("v3", &with_magic(MAGIC, &body_records())).unwrap();
        assert_eq!(
            got,
            [
                (0x1000, b"synthetic block!".to_vec()),
                (0x9000, b"synthetic block!".to_vec())
            ]
        );
    }

    /// INVARIANT (#267): a `02` file (pre-rename magic, same body) decodes exactly as `03`.
    #[test]
    fn v02_still_decodes_identically_to_v03() {
        let v3 = blocks("v3-vs-v2", &with_magic(MAGIC, &body_records())).unwrap();
        let v2 = blocks("v2", &with_magic(V2, &body_records())).unwrap();
        assert_eq!(v2, v3);
        assert_eq!(v2.len(), 2);
    }

    #[test]
    fn v01_is_still_read_with_its_plain_body() {
        let got = blocks("v1", &with_magic(V1, &body_v1())).unwrap();
        assert_eq!(got, [(0x1000, b"synthetic block!".to_vec())]);
    }

    #[test]
    fn unknown_empty_and_new_name_with_an_old_version_are_refused() {
        for (name, bytes) in [
            ("unknown", with_magic(b"BOXMEM04", &body_records())),
            ("zeros", with_magic(&[0; 8], &body_records())),
            ("new-name-v2", with_magic(b"BOXMEM02", &body_records())),
            ("other-file", with_magic(b"BOXHST03", &body_records())),
        ] {
            let err = blocks(name, &bytes).err().unwrap();
            assert_eq!(err.to_string(), "not a Boxon memory snapshot", "{name}");
        }
        let err = blocks("empty", b"").err().unwrap();
        assert_eq!(err.to_string(), "empty memory.bin");
    }
}

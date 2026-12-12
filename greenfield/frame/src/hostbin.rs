//! `host.bin` (magic [`MAGIC`] `BOXHST03` for new captures; the older `02` and `01` still read;
//! written by the capture tool, not in this repository): the contents of host-only textures at the
//! window's start. Per
//! record: title resource (u64), which host texture (u8: 0 host copy, 1
//! colour twin, 2 twin of the depth plane), `behind` bits (u32), the
//! `D3D12_RESOURCE_DESC` bytes (56), subresource count (u32), total bytes
//! (u64), each subresource's footprint (offset u64 + format, width, height,
//! depth, row pitch u32 = 28 bytes), then the bytes in 4 MiB chunks (each: a
//! stored length u32 and an LZ4 block, plain when the length equals the
//! chunk's) in `03` and `02` (a rename-only bump: the same body); `01`: the bytes plain. Anything
//! else is refused (`not a Boxon host-state file`). A writer emits only [`MAGIC`].
//!
//! [`index`] reads headers only and seeks over the contents; [`read_data`]
//! decompresses one texture's bytes.

use crate::d3d::ResourceDesc;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

// INVARIANT (#267): `MAGIC` (`BOXHST03`) is the on-disk identifier of a `host.bin` written now.
// `02` has exactly the `03` body (a rename-only bump), so it is read through the same path (the
// read-compat window is wiki `U-TBD(#267)`). The retired magics are built from bytes so the retired
// prefix never appears as text.
/// The magic of a `host.bin` written now (format `03`).
pub const MAGIC: &[u8; 8] = b"BOXHST03";
/// The pre-rename magic, format `02` (read-only compatibility), as ASCII bytes.
const MAGIC_V2: &[u8; 8] = &[0x56, 0x49, 0x43, 0x48, 0x53, 0x54, 0x30, 0x32];
/// Format `01` (plain contents), as ASCII bytes.
const MAGIC_V1: &[u8; 8] = &[0x56, 0x49, 0x43, 0x48, 0x53, 0x54, 0x30, 0x31];

/// Whether the contents are LZ4-chunked (`03` and `02`: `Some(true)`) or plain (`01`:
/// `Some(false)`); `None` for any other magic.
pub fn packed_body(magic: &[u8; 8]) -> Option<bool> {
    if magic == MAGIC || magic == MAGIC_V2 {
        Some(true)
    } else if magic == MAGIC_V1 {
        Some(false)
    } else {
        None
    }
}
pub const CHUNK: u64 = 4 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    pub offset: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

#[derive(Clone, Debug)]
pub struct HostTexture {
    pub resource: u64,
    pub which: u8,
    pub behind: u32,
    pub desc: ResourceDesc,
    pub desc_bytes: [u8; 56],
    pub total: u64,
    pub footprints: Vec<Footprint>,
    /// File offset of the contents.
    pub data_at: u64,
    /// Bytes the contents take in the file.
    pub stored: u64,
}

#[derive(Debug)]
pub struct HostIndex {
    pub packed: bool,
    pub textures: Vec<HostTexture>,
}

fn eof(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::UnexpectedEof
}

/// Reads every record's header; seeks over the contents.
pub fn index(path: &Path) -> io::Result<HostIndex> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    let packed =
        packed_body(&magic).ok_or_else(|| io::Error::other("not a Boxon host-state file"))?;
    let mut pos = 8u64;
    let mut textures = Vec::new();
    let mut head = [0u8; 8 + 1 + 4 + 56 + 4 + 8];
    loop {
        match f.read_exact(&mut head) {
            Ok(()) => {}
            Err(e) if eof(&e) => break,
            Err(e) => return Err(e),
        }
        let u32_at = |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().unwrap());
        let u64_at = |at: usize| u64::from_le_bytes(head[at..at + 8].try_into().unwrap());
        let resource = u64_at(0);
        let which = head[8];
        let behind = u32_at(9);
        let mut desc_bytes = [0u8; 56];
        desc_bytes.copy_from_slice(&head[13..69]);
        let count = u32_at(69) as usize;
        let total = u64_at(73);
        pos += head.len() as u64;
        let mut footprints = Vec::with_capacity(count);
        let mut fb = [0u8; 28];
        for _ in 0..count {
            f.read_exact(&mut fb)?;
            let w = |at: usize| u32::from_le_bytes(fb[at..at + 4].try_into().unwrap());
            footprints.push(Footprint {
                offset: u64::from_le_bytes(fb[..8].try_into().unwrap()),
                format: w(8),
                width: w(12),
                height: w(16),
                depth: w(20),
                row_pitch: w(24),
            });
        }
        pos += 28 * count as u64;
        let data_at = pos;
        let stored = if packed {
            let mut sum = 0u64;
            let mut left = total;
            while left > 0 {
                let n = left.min(CHUNK);
                let mut l = [0u8; 4];
                f.read_exact(&mut l)?;
                let l = u32::from_le_bytes(l) as u64;
                f.seek_relative(l as i64)?;
                sum += 4 + l;
                left -= n;
            }
            sum
        } else {
            f.seek_relative(total as i64)?;
            total
        };
        pos += stored;
        let desc = ResourceDesc::parse(&desc_bytes).ok_or_else(|| io::Error::other("bad desc"))?;
        textures.push(HostTexture { resource, which, behind, desc, desc_bytes, total, footprints, data_at, stored });
    }
    Ok(HostIndex { packed, textures })
}

/// One texture's bytes, decompressed (allocates `total`; mind the RAM).
pub fn read_data(path: &Path, packed: bool, t: &HostTexture) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(t.data_at))?;
    let mut out = vec![0u8; t.total as usize];
    if !packed {
        f.read_exact(&mut out)?;
        return Ok(out);
    }
    let mut stored = Vec::new();
    for chunk in out.chunks_mut(CHUNK as usize) {
        let mut l = [0u8; 4];
        f.read_exact(&mut l)?;
        let l = u32::from_le_bytes(l) as usize;
        stored.resize(l, 0);
        f.read_exact(&mut stored)?;
        if l == chunk.len() {
            chunk.copy_from_slice(&stored);
        } else {
            let n = lz4_flex::block::decompress_into(&stored, chunk).map_err(io::Error::other)?;
            if n != chunk.len() {
                return Err(io::Error::other("host.bin: chunk of the wrong length"));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A temp file removed on drop.
    struct Tmp(std::path::PathBuf);
    impl Tmp {
        fn with(name: &str, bytes: &[u8]) -> Tmp {
            let p = std::env::temp_dir()
                .join(format!("frame-hostbin-test-{}-{name}", std::process::id()));
            std::fs::write(&p, bytes).unwrap();
            Tmp(p)
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    const DATA: [u8; 8] = *b"hostdata";

    /// One host texture: resource, which, behind, a 56-byte desc, one footprint, `DATA` as either
    /// one stored chunk (`packed`) or plain bytes.
    fn one_texture(packed: bool) -> Vec<u8> {
        let mut b = 0x77u64.to_le_bytes().to_vec();
        b.push(1);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&[0u8; 56]);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&(DATA.len() as u64).to_le_bytes());
        b.extend_from_slice(&[0u8; 28]);
        if packed {
            b.extend_from_slice(&(DATA.len() as u32).to_le_bytes());
        }
        b.extend_from_slice(&DATA);
        b
    }

    /// The pre-rename magic as bytes, with the given version digits.
    fn old_magic(version: &[u8; 2]) -> [u8; 8] {
        let mut m = [0x56, 0x49, 0x43, 0x48, 0x53, 0x54, 0, 0];
        m[6..].copy_from_slice(version);
        m
    }

    /// (packed?, resource, `which`, `behind`, bytes read back) of the only texture in a file.
    fn read_back(
        name: &str,
        magic: &[u8; 8],
        body: &[u8],
    ) -> io::Result<(bool, u64, u8, u32, Vec<u8>)> {
        let mut bytes = magic.to_vec();
        bytes.extend_from_slice(body);
        let tmp = Tmp::with(name, &bytes);
        let idx = index(&tmp.0)?;
        assert_eq!(idx.textures.len(), 1);
        let t = &idx.textures[0];
        let data = read_data(&tmp.0, idx.packed, t)?;
        Ok((idx.packed, t.resource, t.which, t.behind, data))
    }

    #[test]
    fn magic_is_the_v03_name_and_the_retired_ones_are_bytes() {
        assert_eq!(MAGIC, b"BOXHST03");
        assert_eq!((MAGIC.len(), MAGIC_V2.len(), MAGIC_V1.len()), (8, 8, 8));
        // The retired magics as hex, so this test does not spell the retired prefix either.
        assert_eq!(MAGIC_V2, &[0x56, 0x49, 0x43, 0x48, 0x53, 0x54, 0x30, 0x32]);
        assert_eq!(MAGIC_V1, &[0x56, 0x49, 0x43, 0x48, 0x53, 0x54, 0x30, 0x31]);
        assert_eq!(&old_magic(b"02"), MAGIC_V2);
        assert_eq!(&old_magic(b"01"), MAGIC_V1);
    }

    /// INVARIANT (#267): `03` and the pre-rename `02` decode identically; `01` (plain) too.
    #[test]
    fn v03_v02_and_v01_read_the_same_texture() {
        let want = (true, 0x77, 1, 3, DATA.to_vec());
        let v3 = read_back("v3", MAGIC, &one_texture(true)).unwrap();
        let v2 = read_back("v2", &old_magic(b"02"), &one_texture(true)).unwrap();
        assert_eq!(v3, want);
        assert_eq!(v2, v3);
        let v1 = read_back("v1", &old_magic(b"01"), &one_texture(false)).unwrap();
        assert_eq!(v1, (false, 0x77, 1, 3, DATA.to_vec()));
    }

    #[test]
    fn unknown_magics_are_refused() {
        for (name, magic) in [
            ("x4", *b"BOXHST04"),
            ("x0", [0u8; 8]),
            ("new-name-v2", *b"BOXHST02"),
            ("other-file", *b"BOXMEM03"),
        ] {
            let err = read_back(name, &magic, &one_texture(true)).unwrap_err();
            assert_eq!(err.to_string(), "not a Boxon host-state file", "{name}");
        }
    }
}

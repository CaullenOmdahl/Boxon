//! `host.bin` (`VICHST02` / `VICHST01`, from `hoststate.rs` on the capture
//! branch): the contents of host-only textures at the window's start. Per
//! record: title resource (u64), which host texture (u8: 0 host copy, 1
//! colour twin, 2 twin of the depth plane), `behind` bits (u32), the
//! `D3D12_RESOURCE_DESC` bytes (56), subresource count (u32), total bytes
//! (u64), each subresource's footprint (offset u64 + format, width, height,
//! depth, row pitch u32 = 28 bytes), then the bytes in 4 MiB chunks (each: a
//! stored length u32 and an LZ4 block, plain when the length equals the
//! chunk's); `VICHST01`: the bytes plain.
//!
//! [`index`] reads headers only and seeks over the contents; [`read_data`]
//! decompresses one texture's bytes.

use crate::d3d::ResourceDesc;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const MAGIC: &[u8; 8] = b"VICHST02";
const MAGIC_V1: &[u8; 8] = b"VICHST01";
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
    let packed = match &magic {
        m if m == MAGIC => true,
        m if m == MAGIC_V1 => false,
        _ => return Err(io::Error::other("not a Boxon host-state file")),
    };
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

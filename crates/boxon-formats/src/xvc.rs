//! Read-only virtual package containers (`XVC1` format) for host VFS
//! content mapping without redundant file duplication.
//!
//! Layout:
//! - Header (`12` bytes): magic `"XVC1"`, `file_count: u32 LE`, `toc_len: u32 LE`.
//! - Table of contents (`toc_len` bytes): repeated `(name_len: u16 LE, blob_off: u32 LE,
//!   blob_len: u32 LE)` followed by `name_len` UTF-8 relative path bytes.
//! - Blob region (remaining bytes starting at `12 + toc_len`).

use std::collections::BTreeMap;
use std::path::Path;

pub const MAGIC: &[u8; 4] = b"XVC1";
const HEADER_LEN: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XvcError {
    Io(String),
    Truncated(&'static str),
    InvalidMagic([u8; 4]),
    InvalidPath(String),
    DuplicatePath(String),
    OutOfBounds(&'static str),
    ReadOnly,
}

impl std::fmt::Display for XvcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "xvc I/O error: {msg}"),
            Self::Truncated(what) => write!(f, "xvc container truncated: {what}"),
            Self::InvalidMagic(m) => write!(f, "xvc invalid container magic: {m:02x?}"),
            Self::InvalidPath(p) => write!(f, "xvc invalid virtual path: {p}"),
            Self::DuplicatePath(p) => write!(f, "xvc duplicate virtual path: {p}"),
            Self::OutOfBounds(what) => write!(f, "xvc offset/length out of bounds: {what}"),
            Self::ReadOnly => write!(f, "virtual package container is strictly read-only"),
        }
    }
}

impl std::error::Error for XvcError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XvcEntry {
    pub path: String,
    pub offset: usize,
    pub len: usize,
}

/// Normalizes a virtual package path (`a\b` -> `a/b`) and rejects traversal or
/// host-absolute prefixes.
pub fn normalize_virtual_path(raw: &str) -> Result<String, XvcError> {
    let trimmed = raw.trim().replace('\\', "/");
    let stripped = trimmed.trim_start_matches("./");
    if stripped.is_empty()
        || stripped.starts_with('/')
        || (stripped.len() >= 2 && stripped.as_bytes()[1] == b':')
        || stripped.contains('\0')
    {
        return Err(XvcError::InvalidPath(raw.to_owned()));
    }
    let parts: Vec<&str> = stripped.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() || parts.iter().any(|&p| p == "." || p == "..") {
        return Err(XvcError::InvalidPath(raw.to_owned()));
    }
    Ok(parts.join("/"))
}

/// Mounted read-only virtual package container (`XVC1`).
#[derive(Debug, Clone)]
pub struct XvcPackage {
    data: Vec<u8>,
    blob_base: usize,
    entries: Vec<XvcEntry>,
    index: BTreeMap<String, usize>,
}

impl XvcPackage {
    /// Parses and bounds-checks an `XVC1` virtual package buffer.
    pub fn open_bytes(data: Vec<u8>) -> Result<Self, XvcError> {
        if data.len() < HEADER_LEN {
            return Err(XvcError::Truncated("header < 12 bytes"));
        }
        let magic: [u8; 4] = data[0..4].try_into().unwrap();
        if &magic != MAGIC {
            return Err(XvcError::InvalidMagic(magic));
        }
        let file_count = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let toc_len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let blob_base = HEADER_LEN
            .checked_add(toc_len)
            .ok_or(XvcError::OutOfBounds("toc_len overflow"))?;
        if blob_base > data.len() {
            return Err(XvcError::Truncated("table of contents exceeds file size"));
        }
        let blobs_len = data.len() - blob_base;
        let toc = &data[HEADER_LEN..blob_base];

        let mut pos = 0usize;
        let mut entries = Vec::with_capacity(file_count.min(4096));
        let mut index = BTreeMap::new();
        for _ in 0..file_count {
            if pos.checked_add(10).is_none_or(|end| end > toc.len()) {
                return Err(XvcError::Truncated("truncated TOC record header"));
            }
            let name_len = u16::from_le_bytes([toc[pos], toc[pos + 1]]) as usize;
            let blob_off = u32::from_le_bytes(toc[pos + 2..pos + 6].try_into().unwrap()) as usize;
            let blob_len = u32::from_le_bytes(toc[pos + 6..pos + 10].try_into().unwrap()) as usize;
            pos += 10;
            let name_end = pos
                .checked_add(name_len)
                .ok_or(XvcError::OutOfBounds("name_len overflow"))?;
            if name_end > toc.len() {
                return Err(XvcError::Truncated("truncated TOC entry path"));
            }
            let raw_name = std::str::from_utf8(&toc[pos..name_end])
                .map_err(|_| XvcError::InvalidPath("<non-utf8>".to_owned()))?;
            pos = name_end;

            let path = normalize_virtual_path(raw_name)?;
            let blob_end = blob_off
                .checked_add(blob_len)
                .ok_or(XvcError::OutOfBounds("blob range overflow"))?;
            if blob_end > blobs_len {
                return Err(XvcError::OutOfBounds("blob range past end of package"));
            }
            let key = path.to_ascii_lowercase();
            let idx = entries.len();
            if index.insert(key, idx).is_some() {
                return Err(XvcError::DuplicatePath(path));
            }
            entries.push(XvcEntry {
                path,
                offset: blob_base + blob_off,
                len: blob_len,
            });
        }
        if pos != toc.len() {
            return Err(XvcError::Truncated("trailing unparsed TOC bytes"));
        }

        Ok(Self {
            data,
            blob_base,
            entries,
            index,
        })
    }

    pub fn open_file(path: &Path) -> Result<Self, XvcError> {
        let bytes = std::fs::read(path).map_err(|e| XvcError::Io(e.to_string()))?;
        Self::open_bytes(bytes)
    }

    pub fn entries(&self) -> &[XvcEntry] {
        &self.entries
    }

    pub fn blob_base(&self) -> usize {
        self.blob_base
    }

    /// Reads an asset slice by case-insensitive normalized virtual path.
    pub fn read(&self, rel_path: &str) -> Option<&[u8]> {
        let norm = normalize_virtual_path(rel_path).ok()?;
        let &idx = self.index.get(&norm.to_ascii_lowercase())?;
        let entry = &self.entries[idx];
        self.data.get(entry.offset..entry.offset + entry.len)
    }

    /// Virtual packages are strictly immutable read-only archives.
    pub fn write_file(&self, _rel_path: &str, _bytes: &[u8]) -> Result<(), XvcError> {
        Err(XvcError::ReadOnly)
    }
}

/// Builds a valid `XVC1` virtual package buffer in memory (for tests and tooling).
pub fn build(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut sorted: Vec<(&str, &[u8])> = files.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut toc = Vec::new();
    let mut blobs = Vec::new();
    for (name, data) in &sorted {
        let nb = name.as_bytes();
        toc.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        toc.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
        toc.extend_from_slice(&(data.len() as u32).to_le_bytes());
        toc.extend_from_slice(nb);
        blobs.extend_from_slice(data);
    }
    let mut out = Vec::with_capacity(HEADER_LEN + toc.len() + blobs.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    out.extend_from_slice(&(toc.len() as u32).to_le_bytes());
    out.extend_from_slice(&toc);
    out.extend_from_slice(&blobs);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xvc_corrupt_and_readonly_write_refusal() {
        // Optional external fixture validation passed by the E2E suite.
        if let Some(path) = crate::env_var_os("BOXON_TEST_XVC") {
            let err = XvcPackage::open_file(Path::new(&path)).unwrap_err();
            assert!(
                matches!(err, XvcError::InvalidMagic(_) | XvcError::Truncated(_)),
                "unexpected error for corrupt BOXON_TEST_XVC: {err}"
            );
        }

        // Valid container roundtrip + strict read-only write refusal.
        let valid = build(&[("hello.txt", b"payload"), ("sub/cfg.txt", b"ok")]);
        let pkg = XvcPackage::open_bytes(valid).unwrap();
        assert_eq!(pkg.read("HELLO.TXT"), Some(&b"payload"[..]));
        assert_eq!(pkg.read("sub\\cfg.txt"), Some(&b"ok"[..]));
        assert_eq!(pkg.write_file("hello.txt", b"mutated"), Err(XvcError::ReadOnly));

        // Corrupt magic ("BAD!").
        let mut bad_magic = build(&[("a.txt", b"123")]);
        bad_magic[..4].copy_from_slice(b"BAD!");
        assert!(matches!(
            XvcPackage::open_bytes(bad_magic),
            Err(XvcError::InvalidMagic(_))
        ));

        // Truncated header & truncated payload & traversal rejection.
        assert!(matches!(
            XvcPackage::open_bytes(vec![0u8; 4]),
            Err(XvcError::Truncated(_))
        ));
        let trunc = build(&[("a.txt", b"12345")]);
        assert!(matches!(
            XvcPackage::open_bytes(trunc[..trunc.len() - 2].to_vec()),
            Err(XvcError::OutOfBounds(_))
        ));
        let trav = build(&[("../escape.txt", b"x")]);
        assert!(matches!(
            XvcPackage::open_bytes(trav),
            Err(XvcError::InvalidPath(_))
        ));
    }
}

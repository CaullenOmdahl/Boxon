//! Self-contained `.xmp` ZIP archive reader, writer, path sanitizer, and SHA-256 verifier.
//!
//! # Ownership & Threading
//! [`XmpArchive`] owns an immutable byte buffer (`Vec<u8>`) and parsed central-directory index;
//! it is `Send + Sync` and supports concurrent read access across threads without locking.
//! [`XmpWriter`] owns an in-progress output buffer on a single builder thread before producing
//! a `Vec<u8>` or atomically persisting to disk.
//!
//! # Dataflow
//! Package directories or in-memory files flow through [`pack_dir_to_xmp`] / [`XmpWriter`] into
//! standard ZIP (Store / Deflate) `.xmp` archives. On ingestion, [`XmpArchive`] validates every
//! central-directory path via [`validate_archive_path`], checks CRC-32 on decompression, parses
//! `manifest.toml`, and verifies all `[[entrypoints]]` SHA-256 digests via
//! [`XmpArchive::verify_entrypoints`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::Path;

use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::decompress_to_vec_with_limit;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use thiserror::Error;
use walkdir::WalkDir;

use crate::manifest::{Manifest, ManifestError};

const SIG_LOCAL_HEADER: u32 = 0x0403_4b50;
const SIG_CENTRAL_HEADER: u32 = 0x0201_4b50;
const SIG_EOCD: u32 = 0x0605_4b50;
const UTF8_FLAG: u16 = 0x0800;
const DOS_DEFAULT_DATE: u16 = 0x0021;

/// ZIP compression method permitted inside `.xmp` packages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionMethod {
    /// Uncompressed (`method = 0`).
    Store,
    /// Raw DEFLATE (`method = 8`).
    Deflate,
}

impl CompressionMethod {
    fn to_u16(self) -> u16 {
        match self {
            Self::Store => 0,
            Self::Deflate => 8,
        }
    }

    fn from_u16(code: u16) -> Result<Self, ArchiveError> {
        match code {
            0 => Ok(Self::Store),
            8 => Ok(Self::Deflate),
            other => Err(ArchiveError::UnsupportedMethod(other)),
        }
    }
}

/// Errors encountered while reading, writing, packing, or verifying an `.xmp` archive.
#[derive(Debug, Error)]
pub enum ArchiveError {
    /// Filesystem I/O failure.
    #[error("archive I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Malformed or truncated ZIP container structure.
    #[error("malformed .xmp ZIP container: {0}")]
    InvalidZip(&'static str),
    /// Unsupported ZIP compression method code.
    #[error("unsupported ZIP compression method {0} (only Store=0 and Deflate=8 are allowed)")]
    UnsupportedMethod(u16),
    /// Unsafe or non-canonical archive entry path (`(path, reason)`).
    #[error("unsafe archive entry path '{0}': {1}")]
    UnsafePath(String, &'static str),
    /// Duplicate entry path inside the same archive.
    #[error("duplicate archive entry '{0}'")]
    DuplicateEntry(String),
    /// Requested file was not present in the archive.
    #[error("missing required file '{0}' in .xmp archive")]
    MissingEntry(String),
    /// Decompression failed or exceeded declared uncompressed size.
    #[error("DEFLATE decompression failed for '{0}'")]
    DecompressFailed(String),
    /// Decompressed byte count or CRC-32 disagreed with the central directory.
    #[error(
        "CRC-32 or length mismatch for '{path}' (expected {expected:#010x}, actual {actual:#010x})"
    )]
    CrcMismatch {
        /// Archive entry path, expected CRC-32, and computed CRC-32.
        path: String,
        /// Expected CRC-32.
        expected: u32,
        /// Actual CRC-32.
        actual: u32,
    },
    /// Entrypoint SHA-256 digest did not match `manifest.toml`.
    #[error("SHA-256 mismatch for entrypoint '{path}': expected {expected}, actual {actual}")]
    Sha256Mismatch {
        /// Archive entry path.
        path: String,
        /// Expected 64-hex SHA-256.
        expected: String,
        /// Actual 64-hex SHA-256.
        actual: String,
    },
    /// Invalid `manifest.toml` inside archive or source directory.
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    /// Archive exceeds 32-bit ZIP limits.
    #[error("archive exceeds 32-bit ZIP limits: {0}")]
    LimitExceeded(&'static str),
}

/// Computes the lowercase 64-character hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Strictly validates an archive-relative POSIX path, rejecting traversal (`..`), root slashes,
/// backslashes, empty segments, NUL bytes, and Windows drive prefixes (`C:...`).
pub fn validate_archive_path(raw: &str) -> Result<&str, ArchiveError> {
    let fail = |reason: &'static str| ArchiveError::UnsafePath(raw.to_string(), reason);
    for (bad, msg) in [
        (raw.is_empty(), "path must not be empty"),
        (
            raw.bytes().any(|b| b == 0),
            "path must not contain NUL bytes",
        ),
        (raw.starts_with('/'), "leading '/' is forbidden"),
        (
            raw.ends_with('/'),
            "trailing '/' is forbidden on file entries",
        ),
        (
            raw.contains('\\'),
            "backslash '\\' path separators are forbidden",
        ),
        (raw.contains(':'), "drive or scheme prefix ':' is forbidden"),
    ] {
        if bad {
            return Err(fail(msg));
        }
    }
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(fail("empty or relative traversal segment is forbidden"));
        }
    }
    Ok(raw)
}

#[derive(Debug, Clone)]
struct EntryMeta {
    method: CompressionMethod,
    crc32: u32,
    compressed_size: usize,
    uncompressed_size: usize,
    data_offset: usize,
}

/// Immutable, random-access reader for `.xmp` ZIP archives.
#[derive(Debug, Clone)]
pub struct XmpArchive {
    bytes: Vec<u8>,
    archive_sha256: String,
    entries: BTreeMap<String, EntryMeta>,
}

impl XmpArchive {
    /// Reads an `.xmp` file from disk and parses its central directory.
    pub fn open(path: &Path) -> Result<Self, ArchiveError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(bytes)
    }

    /// Parses an in-memory `.xmp` ZIP byte buffer, validating all entry paths up front.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, ArchiveError> {
        if bytes.len() < 22 {
            return Err(ArchiveError::InvalidZip("buffer shorter than 22-byte EOCD"));
        }
        let min_eocd = bytes.len().saturating_sub(22 + u16::MAX as usize);
        let mut eocd_offset = None;
        for pos in (min_eocd..=bytes.len() - 22).rev() {
            if read_u32_le(&bytes, pos)? == SIG_EOCD {
                let comment_len = read_u16_le(&bytes, pos + 20)? as usize;
                if pos + 22 + comment_len == bytes.len() {
                    eocd_offset = Some(pos);
                    break;
                }
            }
        }
        let eocd =
            eocd_offset.ok_or(ArchiveError::InvalidZip("missing End of Central Directory"))?;
        let total_entries = read_u16_le(&bytes, eocd + 10)? as usize;
        let cd_size = read_u32_le(&bytes, eocd + 12)? as usize;
        let cd_offset = read_u32_le(&bytes, eocd + 16)? as usize;
        let cd_end = cd_offset
            .checked_add(cd_size)
            .filter(|&end| end <= eocd)
            .ok_or(ArchiveError::InvalidZip(
                "central directory bounds out of range",
            ))?;

        let mut entries = BTreeMap::new();
        let mut cursor = cd_offset;
        for _ in 0..total_entries {
            if cursor + 46 > cd_end || read_u32_le(&bytes, cursor)? != SIG_CENTRAL_HEADER {
                return Err(ArchiveError::InvalidZip(
                    "invalid central directory file header",
                ));
            }
            let method = CompressionMethod::from_u16(read_u16_le(&bytes, cursor + 10)?)?;
            let crc32 = read_u32_le(&bytes, cursor + 16)?;
            let compressed_size = read_u32_le(&bytes, cursor + 20)? as usize;
            let uncompressed_size = read_u32_le(&bytes, cursor + 24)? as usize;
            let name_len = read_u16_le(&bytes, cursor + 28)? as usize;
            let extra_len = read_u16_le(&bytes, cursor + 30)? as usize;
            let comment_len = read_u16_le(&bytes, cursor + 32)? as usize;
            let local_offset = read_u32_le(&bytes, cursor + 42)? as usize;

            let name_end = cursor + 46 + name_len;
            let next_cursor = name_end + extra_len + comment_len;
            if next_cursor > cd_end {
                return Err(ArchiveError::InvalidZip(
                    "truncated central directory entry",
                ));
            }
            let raw_name = std::str::from_utf8(&bytes[cursor + 46..name_end])
                .map_err(|_| ArchiveError::InvalidZip("entry filename is not valid UTF-8"))?;

            cursor = next_cursor;

            // Allow empty directory records from standard `zip -r` tools only if their trimmed path is safe.
            if let Some(dir_trimmed) = raw_name.strip_suffix('/')
                && uncompressed_size == 0
                && compressed_size == 0
            {
                validate_archive_path(dir_trimmed)?;
                continue;
            }
            validate_archive_path(raw_name)?;

            if local_offset + 30 > cd_offset
                || read_u32_le(&bytes, local_offset)? != SIG_LOCAL_HEADER
            {
                return Err(ArchiveError::InvalidZip("invalid local file header"));
            }
            let local_name_len = read_u16_le(&bytes, local_offset + 26)? as usize;
            let local_extra_len = read_u16_le(&bytes, local_offset + 28)? as usize;
            let data_offset = local_offset
                .checked_add(30 + local_name_len + local_extra_len)
                .ok_or(ArchiveError::InvalidZip("local header offset overflow"))?;
            let data_end = data_offset
                .checked_add(compressed_size)
                .ok_or(ArchiveError::InvalidZip("compressed data size overflow"))?;
            if data_end > cd_offset {
                return Err(ArchiveError::InvalidZip(
                    "entry payload overlaps central directory",
                ));
            }

            let prev = entries.insert(
                raw_name.to_string(),
                EntryMeta {
                    method,
                    crc32,
                    compressed_size,
                    uncompressed_size,
                    data_offset,
                },
            );
            if prev.is_some() {
                return Err(ArchiveError::DuplicateEntry(raw_name.to_string()));
            }
        }

        let archive_sha256 = sha256_hex(&bytes);
        Ok(Self {
            bytes,
            archive_sha256,
            entries,
        })
    }

    /// Lowercase 64-hex SHA-256 digest of the entire `.xmp` file.
    pub fn archive_sha256(&self) -> &str {
        &self.archive_sha256
    }

    /// Iterates over all validated file entry paths in deterministic lexical order.
    pub fn entry_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Returns the full set of validated archive file paths.
    pub fn entry_set(&self) -> BTreeSet<String> {
        self.entries.keys().cloned().collect()
    }

    /// Returns `true` if `path` exists in the archive.
    pub fn contains(&self, path: &str) -> bool {
        self.entries.contains_key(path)
    }

    /// Decompresses `path` into memory and verifies its uncompressed length and CRC-32 checksum.
    pub fn read_entry(&self, path: &str) -> Result<Vec<u8>, ArchiveError> {
        let meta = self
            .entries
            .get(path)
            .ok_or_else(|| ArchiveError::MissingEntry(path.to_string()))?;
        let slice = &self.bytes[meta.data_offset..meta.data_offset + meta.compressed_size];
        let out = match meta.method {
            CompressionMethod::Store => slice.to_vec(),
            CompressionMethod::Deflate => {
                let limit = meta.uncompressed_size.max(1);
                let decompressed = decompress_to_vec_with_limit(slice, limit)
                    .map_err(|_| ArchiveError::DecompressFailed(path.to_string()))?;
                if meta.uncompressed_size == 0 && !decompressed.is_empty() {
                    return Err(ArchiveError::DecompressFailed(path.to_string()));
                }
                decompressed
            }
        };
        let actual_crc = crc32fast::hash(&out);
        if out.len() != meta.uncompressed_size || actual_crc != meta.crc32 {
            return Err(ArchiveError::CrcMismatch {
                path: path.to_string(),
                expected: meta.crc32,
                actual: actual_crc,
            });
        }
        Ok(out)
    }

    /// Reads and validates the root `manifest.toml` from the archive.
    pub fn read_manifest(&self) -> Result<Manifest, ArchiveError> {
        let raw_bytes = self.read_entry("manifest.toml")?;
        let text = std::str::from_utf8(&raw_bytes)
            .map_err(|_| ArchiveError::InvalidZip("manifest.toml is not valid UTF-8"))?;
        Ok(Manifest::from_toml_str(text)?)
    }

    /// Verifies that every `[[entrypoints]]` file exists in the archive and matches its declared SHA-256.
    pub fn verify_entrypoints(&self, manifest: &Manifest) -> Result<(), ArchiveError> {
        for ep in &manifest.entrypoints {
            let data = self.read_entry(&ep.path)?;
            let actual = sha256_hex(&data);
            if !actual.eq_ignore_ascii_case(&ep.sha256) {
                return Err(ArchiveError::Sha256Mismatch {
                    path: ep.path.clone(),
                    expected: ep.sha256.to_ascii_lowercase(),
                    actual,
                });
            }
        }
        Ok(())
    }

    /// Extracts all validated entries into `dest_dir`, creating parent directories as needed.
    pub fn extract_to(&self, dest_dir: &Path) -> Result<(), ArchiveError> {
        fs::create_dir_all(dest_dir)?;
        for name in self.entries.keys() {
            validate_archive_path(name)?;
            let data = self.read_entry(name)?;
            let mut out_path = dest_dir.to_path_buf();
            for seg in name.split('/') {
                out_path.push(seg);
            }
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&out_path, &data)?;
        }
        Ok(())
    }
}

struct WrittenEntry {
    name: String,
    method: CompressionMethod,
    crc32: u32,
    compressed_size: u32,
    uncompressed_size: u32,
    local_offset: u32,
}

/// Deterministic ZIP builder for `.xmp` packages.
#[derive(Default)]
pub struct XmpWriter {
    buf: Vec<u8>,
    records: Vec<WrittenEntry>,
    seen: BTreeSet<String>,
}

impl XmpWriter {
    /// Creates an empty `.xmp` archive builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a file entry compressed with [`CompressionMethod::Deflate`] (level 6).
    pub fn add_deflated(&mut self, path: &str, data: &[u8]) -> Result<(), ArchiveError> {
        let method = if data.is_empty() {
            CompressionMethod::Store
        } else {
            CompressionMethod::Deflate
        };
        self.add_file(path, data, method)
    }

    /// Appends a file entry stored uncompressed ([`CompressionMethod::Store`]).
    pub fn add_stored(&mut self, path: &str, data: &[u8]) -> Result<(), ArchiveError> {
        self.add_file(path, data, CompressionMethod::Store)
    }

    /// Appends a file entry using `method`, rejecting traversal paths or duplicate filenames.
    pub fn add_file(
        &mut self,
        path: &str,
        data: &[u8],
        method: CompressionMethod,
    ) -> Result<(), ArchiveError> {
        validate_archive_path(path)?;
        if !self.seen.insert(path.to_string()) {
            return Err(ArchiveError::DuplicateEntry(path.to_string()));
        }
        if self.records.len() >= usize::from(u16::MAX) {
            return Err(ArchiveError::LimitExceeded("too many files (> 65535)"));
        }
        let name_len = u16::try_from(path.len())
            .map_err(|_| ArchiveError::LimitExceeded("entry path exceeds 65535 bytes"))?;
        let uncompressed_size = u32::try_from(data.len())
            .map_err(|_| ArchiveError::LimitExceeded("file exceeds 4 GiB"))?;
        let crc32 = crc32fast::hash(data);
        let compressed_cow: Vec<u8>;
        let payload: &[u8] = match method {
            CompressionMethod::Store => data,
            CompressionMethod::Deflate => {
                compressed_cow = compress_to_vec(data, 6);
                &compressed_cow
            }
        };
        let compressed_size = u32::try_from(payload.len())
            .map_err(|_| ArchiveError::LimitExceeded("compressed payload exceeds 4 GiB"))?;
        let local_offset = u32::try_from(self.buf.len())
            .map_err(|_| ArchiveError::LimitExceeded("archive size exceeds 4 GiB"))?;

        put_u32s(&mut self.buf, &[SIG_LOCAL_HEADER]);
        put_u16s(
            &mut self.buf,
            &[20, UTF8_FLAG, method.to_u16(), 0, DOS_DEFAULT_DATE],
        );
        put_u32s(&mut self.buf, &[crc32, compressed_size, uncompressed_size]);
        put_u16s(&mut self.buf, &[name_len, 0]);
        self.buf.extend_from_slice(path.as_bytes());
        self.buf.extend_from_slice(payload);

        self.records.push(WrittenEntry {
            name: path.to_string(),
            method,
            crc32,
            compressed_size,
            uncompressed_size,
            local_offset,
        });
        Ok(())
    }

    /// Emits the central directory and EOCD footer, returning the finalized `.xmp` bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, ArchiveError> {
        let cd_offset = u32::try_from(self.buf.len())
            .map_err(|_| ArchiveError::LimitExceeded("central directory offset exceeds 4 GiB"))?;
        let count = u16::try_from(self.records.len())
            .map_err(|_| ArchiveError::LimitExceeded("too many entries"))?;

        for rec in &self.records {
            put_u32s(&mut self.buf, &[SIG_CENTRAL_HEADER]);
            put_u16s(
                &mut self.buf,
                &[20, 20, UTF8_FLAG, rec.method.to_u16(), 0, DOS_DEFAULT_DATE],
            );
            put_u32s(
                &mut self.buf,
                &[rec.crc32, rec.compressed_size, rec.uncompressed_size],
            );
            put_u16s(&mut self.buf, &[rec.name.len() as u16, 0, 0, 0, 0]);
            put_u32s(&mut self.buf, &[0, rec.local_offset]);
            self.buf.extend_from_slice(rec.name.as_bytes());
        }

        let cd_end = u32::try_from(self.buf.len())
            .map_err(|_| ArchiveError::LimitExceeded("central directory end exceeds 4 GiB"))?;
        put_u32s(&mut self.buf, &[SIG_EOCD]);
        put_u16s(&mut self.buf, &[0, 0, count, count]);
        put_u32s(&mut self.buf, &[cd_end - cd_offset, cd_offset]);
        put_u16s(&mut self.buf, &[0]);
        Ok(self.buf)
    }

    /// Finalizes the archive and writes it atomically to `out_path`.
    pub fn write_to_path(self, out_path: &Path) -> Result<(), ArchiveError> {
        let bytes = self.finish()?;
        atomic_write_bytes(out_path, &bytes)?;
        Ok(())
    }
}

/// Packs a directory rooted at `src_dir` into a deterministic `.xmp` archive at `out_xmp`,
/// validating `manifest.toml` and verifying all entrypoint SHA-256 hashes before writing.
pub fn pack_dir_to_xmp(src_dir: &Path, out_xmp: &Path) -> Result<Manifest, ArchiveError> {
    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for entry in WalkDir::new(src_dir).follow_links(false) {
        let entry = entry.map_err(std::io::Error::from)?;
        if entry.file_type().is_dir() {
            continue;
        }
        if !entry.file_type().is_file() {
            return Err(ArchiveError::InvalidZip(
                "symlinks or special files are not allowed in .xmp",
            ));
        }
        let rel = entry
            .path()
            .strip_prefix(src_dir)
            .map_err(|_| ArchiveError::InvalidZip("failed to strip source directory prefix"))?;
        let mut parts = Vec::new();
        for comp in rel.components() {
            let std::path::Component::Normal(os) = comp else {
                return Err(ArchiveError::UnsafePath(
                    rel.display().to_string(),
                    "non-normal path component in source tree",
                ));
            };
            parts.push(os.to_str().ok_or(ArchiveError::InvalidZip(
                "non-UTF-8 filename in source tree",
            ))?);
        }
        let norm = parts.join("/");
        validate_archive_path(&norm)?;
        files.insert(norm, fs::read(entry.path())?);
    }

    let mut writer = XmpWriter::new();
    for (rel_path, content) in &files {
        writer.add_deflated(rel_path, content)?;
    }
    let archive_bytes = writer.finish()?;
    let check_archive = XmpArchive::from_bytes(archive_bytes.clone())?;
    let manifest = check_archive.read_manifest()?;
    check_archive.verify_entrypoints(&manifest)?;

    atomic_write_bytes(out_xmp, &archive_bytes)?;
    Ok(manifest)
}

fn atomic_write_bytes(out_path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let parent = out_path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.flush()?;
    tmp.persist(out_path).map_err(|e| e.error)?;
    Ok(())
}

fn put_u16s(buf: &mut Vec<u8>, vals: &[u16]) {
    for v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn put_u32s(buf: &mut Vec<u8>, vals: &[u32]) {
    for v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, ArchiveError> {
    let slice = buf
        .get(offset..offset + 2)
        .ok_or(ArchiveError::InvalidZip("unexpected EOF reading u16"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, ArchiveError> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or(ArchiveError::InvalidZip("unexpected EOF reading u32"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_all_path_traversal_variants() {
        for bad in [
            "",
            "../manifest.toml",
            "bin/../../evil.dll",
            "/etc/passwd",
            "\\windows\\system32\\cmd.exe",
            "bin\\mod.dll",
            "C:evil.dll",
            "C:/evil.dll",
            "./manifest.toml",
            "bin//mod.dll",
            "bin/",
            "bin/\0mod.dll",
        ] {
            assert!(
                validate_archive_path(bad).is_err(),
                "expected '{bad}' to be rejected"
            );
        }
        assert!(validate_archive_path("manifest.toml").is_ok());
        assert!(validate_archive_path("bin/pe64/camera_mod.dll").is_ok());
    }

    #[test]
    fn round_trips_store_and_deflate_and_verifies_entrypoint_sha256() {
        let payload = b"patch-payload-repeated-bytes-1234567890-1234567890";
        let payload_sha = sha256_hex(payload);
        let manifest_toml = format!(
            r#"
schema_version = "1.0"
[package]
id = "acme.sample-patch"
name = "Sample Patch"
version = "1.0.0"
[[entrypoints]]
slot = "patches"
kind = "patch"
plane = "portable"
path = "patches/main.toml"
sha256 = "{payload_sha}"
"#
        );

        let mut writer = XmpWriter::new();
        writer
            .add_stored("manifest.toml", manifest_toml.as_bytes())
            .unwrap();
        writer.add_deflated("patches/main.toml", payload).unwrap();
        let raw = writer.finish().unwrap();

        let archive = XmpArchive::from_bytes(raw).unwrap();
        let manifest = archive.read_manifest().unwrap();
        archive.verify_entrypoints(&manifest).unwrap();
        assert_eq!(archive.read_entry("patches/main.toml").unwrap(), payload);

        // Mutating manifest expected sha256 triggers Sha256Mismatch
        let mut tampered = manifest.clone();
        tampered.entrypoints[0].sha256 =
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".to_string();
        assert!(matches!(
            archive.verify_entrypoints(&tampered),
            Err(ArchiveError::Sha256Mismatch { .. })
        ));
    }

    #[test]
    fn pack_dir_to_xmp_packs_and_extracts_cleanly() {
        let src = tempfile::tempdir().unwrap();
        let patch_body = b"[[patches]]\nname = \"nop\"\nrva = 16\nwrite = \"90\"\n";
        let sha = sha256_hex(patch_body);
        fs::create_dir_all(src.path().join("patches")).unwrap();
        fs::write(src.path().join("patches/nop.toml"), patch_body).unwrap();
        fs::write(
            src.path().join("manifest.toml"),
            format!(
                r#"
schema_version = "1.0"
[package]
id = "acme.dir-pack"
name = "Dir Pack"
version = "0.2.0"
[[entrypoints]]
slot = "main"
kind = "patch"
plane = "portable"
path = "patches/nop.toml"
sha256 = "{sha}"
"#
            ),
        )
        .unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let xmp_path = out_dir.path().join("acme.dir-pack.xmp");
        let m = pack_dir_to_xmp(src.path(), &xmp_path).unwrap();
        assert_eq!(m.package.id, "acme.dir-pack");

        let reopened = XmpArchive::open(&xmp_path).unwrap();
        let extracted = tempfile::tempdir().unwrap();
        reopened.extract_to(extracted.path()).unwrap();
        assert_eq!(
            fs::read(extracted.path().join("patches/nop.toml")).unwrap(),
            patch_body
        );
    }
}

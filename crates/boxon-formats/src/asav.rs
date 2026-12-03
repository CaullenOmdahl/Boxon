//! `ASAV\x02` save container codec and verification helpers.
//!
//! Layout (`0x170` = 368-byte header followed by zlib-compressed payload):
//! - `0x00..0x05`: magic `b"ASAV\x02"`
//! - `0x08..0x10`: 8-byte RFC 7693 BLAKE2b digest (`digest_size = 8`) over uncompressed payload
//! - `0x10..0x18`: little-endian `u64` XUID
//! - `0x18..0x1C`: little-endian `u32` uncompressed payload byte length
//! - `0x1C..0x20`: little-endian `u32` compressed stream byte length
//! - `0x20..0x60`: UTF-8 title string (up to 64 bytes, zero-padded)
//! - `0x170..0x170 + compressed_len`: zlib stream (`level = 6`)

use std::fmt;

/// Fixed `ASAV\x02` container header size in bytes.
pub const HEADER_LEN: usize = 0x170;

/// Fixed 5-byte magic identifying version-2 `ASAV` containers.
pub const MAGIC: &[u8; 5] = b"ASAV\x02";

const TITLE_OFFSET: usize = 0x20;
const TITLE_MAX_LEN: usize = 0x40;
const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024 * 1024;

/// Decoded `ASAV\x02` container contents and metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsavContainer {
    pub xuid: u64,
    pub title: String,
    pub payload: Vec<u8>,
}

/// Non-panicking errors returned while parsing, verifying, or re-signing an `ASAV\x02` blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsavError {
    TruncatedHeader { actual: usize },
    InvalidMagic([u8; 5]),
    TruncatedPayload { expected_end: usize, actual: usize },
    UncompressedTooLarge { declared: u32 },
    DecompressFailed,
    LengthMismatch { declared: usize, actual: usize },
    DigestMismatch { expected: [u8; 8], actual: [u8; 8] },
}

impl fmt::Display for AsavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { actual } => {
                write!(f, "ASAV header truncated: got {actual} bytes, need {HEADER_LEN}")
            }
            Self::InvalidMagic(m) => write!(f, "invalid ASAV magic: {m:02x?}"),
            Self::TruncatedPayload {
                expected_end,
                actual,
            } => write!(
                f,
                "ASAV payload truncated: need {expected_end} bytes, got {actual}"
            ),
            Self::UncompressedTooLarge { declared } => {
                write!(f, "ASAV uncompressed length {declared} exceeds safety limit")
            }
            Self::DecompressFailed => write!(f, "ASAV zlib decompression failed"),
            Self::LengthMismatch { declared, actual } => {
                write!(f, "ASAV uncompressed length mismatch: header={declared}, actual={actual}")
            }
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "ASAV digest mismatch: expected {:016x}, actual {:016x}",
                u64::from_le_bytes(*expected),
                u64::from_le_bytes(*actual)
            ),
        }
    }
}

impl std::error::Error for AsavError {}

const IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

#[inline]
fn blake2b_g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

fn blake2b_compress(h: &mut [u64; 8], block: &[u8; 128], t: u128, last: bool) {
    let mut m = [0u64; 16];
    for (i, word) in m.iter_mut().enumerate() {
        let off = i * 8;
        *word = u64::from_le_bytes(block[off..off + 8].try_into().expect("8-byte word"));
    }

    let mut v = [0u64; 16];
    v[..8].copy_from_slice(h);
    v[8..].copy_from_slice(&IV);
    v[12] ^= t as u64;
    v[13] ^= (t >> 64) as u64;
    if last {
        v[14] = !v[14];
    }

    for row in &SIGMA {
        blake2b_g(&mut v, 0, 4, 8, 12, m[row[0]], m[row[1]]);
        blake2b_g(&mut v, 1, 5, 9, 13, m[row[2]], m[row[3]]);
        blake2b_g(&mut v, 2, 6, 10, 14, m[row[4]], m[row[5]]);
        blake2b_g(&mut v, 3, 7, 11, 15, m[row[6]], m[row[7]]);
        blake2b_g(&mut v, 0, 5, 10, 15, m[row[8]], m[row[9]]);
        blake2b_g(&mut v, 1, 6, 11, 12, m[row[10]], m[row[11]]);
        blake2b_g(&mut v, 2, 7, 8, 13, m[row[12]], m[row[13]]);
        blake2b_g(&mut v, 3, 4, 9, 14, m[row[14]], m[row[15]]);
    }

    for i in 0..8 {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

/// Computes an unkeyed 8-byte RFC 7693 BLAKE2b digest (`digest_size = 8`).
pub fn blake2b_8(data: &[u8]) -> [u8; 8] {
    let mut h = IV;
    // RFC 7693 parameter block byte 0 = outlen (8), byte 2 = fanout (1), byte 3 = depth (1).
    h[0] ^= 0x0101_0008;

    let mut offset = 0usize;
    let mut total = 0u128;
    while data.len().saturating_sub(offset) > 128 {
        let block: &[u8; 128] = data[offset..offset + 128].try_into().expect("128-byte block");
        offset += 128;
        total += 128;
        blake2b_compress(&mut h, block, total, false);
    }

    let rem = &data[offset..];
    let mut last_block = [0u8; 128];
    last_block[..rem.len()].copy_from_slice(rem);
    total += rem.len() as u128;
    blake2b_compress(&mut h, &last_block, total, true);

    h[0].to_le_bytes()
}

/// Parses and verifies an `ASAV\x02` container without panicking on corrupt inputs.
pub fn parse_and_verify(bytes: &[u8]) -> Result<AsavContainer, AsavError> {
    if bytes.len() < HEADER_LEN {
        return Err(AsavError::TruncatedHeader {
            actual: bytes.len(),
        });
    }
    let magic: [u8; 5] = bytes[0..5].try_into().expect("5-byte magic");
    if &magic != MAGIC {
        return Err(AsavError::InvalidMagic(magic));
    }

    let expected_digest: [u8; 8] = bytes[0x08..0x10].try_into().expect("digest");
    let xuid = u64::from_le_bytes(bytes[0x10..0x18].try_into().expect("xuid"));
    let uncompressed_len = u32::from_le_bytes(bytes[0x18..0x1C].try_into().expect("uncompressed"));
    let compressed_len = u32::from_le_bytes(bytes[0x1C..0x20].try_into().expect("compressed"));

    let expected_end = HEADER_LEN
        .checked_add(compressed_len as usize)
        .ok_or(AsavError::TruncatedPayload {
            expected_end: usize::MAX,
            actual: bytes.len(),
        })?;
    if bytes.len() < expected_end {
        return Err(AsavError::TruncatedPayload {
            expected_end,
            actual: bytes.len(),
        });
    }
    if uncompressed_len as usize > MAX_DECOMPRESSED_BYTES {
        return Err(AsavError::UncompressedTooLarge {
            declared: uncompressed_len,
        });
    }

    let raw_title = &bytes[TITLE_OFFSET..TITLE_OFFSET + TITLE_MAX_LEN];
    let title_end = raw_title
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(raw_title.len());
    let title = String::from_utf8_lossy(&raw_title[..title_end]).into_owned();

    let compressed = &bytes[HEADER_LEN..expected_end];
    let payload = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
        compressed,
        uncompressed_len as usize,
    )
    .map_err(|_| AsavError::DecompressFailed)?;

    if payload.len() != uncompressed_len as usize {
        return Err(AsavError::LengthMismatch {
            declared: uncompressed_len as usize,
            actual: payload.len(),
        });
    }

    let actual_digest = blake2b_8(&payload);
    if actual_digest != expected_digest {
        return Err(AsavError::DigestMismatch {
            expected: expected_digest,
            actual: actual_digest,
        });
    }

    Ok(AsavContainer {
        xuid,
        title,
        payload,
    })
}

/// Builds a valid `ASAV\x02` container with zlib level-6 compression and an 8-byte BLAKE2b digest.
pub fn build(payload: &[u8], xuid: u64, title: &str) -> Vec<u8> {
    let digest = blake2b_8(payload);
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(payload, 6);

    let mut out = Vec::with_capacity(HEADER_LEN + compressed.len());
    out.resize(HEADER_LEN, 0);
    out[0..5].copy_from_slice(MAGIC);
    out[0x08..0x10].copy_from_slice(&digest);
    out[0x10..0x18].copy_from_slice(&xuid.to_le_bytes());
    out[0x18..0x1C].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    out[0x1C..0x20].copy_from_slice(&(compressed.len() as u32).to_le_bytes());

    let title_bytes = title.as_bytes();
    let title_len = title_bytes.len().min(TITLE_MAX_LEN);
    out[TITLE_OFFSET..TITLE_OFFSET + title_len].copy_from_slice(&title_bytes[..title_len]);
    out.extend_from_slice(&compressed);
    out
}

/// Verifies an existing `ASAV\x02` container and emits a re-signed copy bound to `new_xuid`.
pub fn resign(bytes: &[u8], new_xuid: u64) -> Result<Vec<u8>, AsavError> {
    let parsed = parse_and_verify(bytes)?;
    Ok(build(&parsed.payload, new_xuid, &parsed.title))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake2b_8_matches_rfc7693_vectors() {
        assert_eq!(blake2b_8(b""), *b"\xe4\xa6\xa0\x57\x74\x79\xb2\xb4");
        assert_eq!(blake2b_8(b"abc"), *b"\xd8\xbb\x14\xd8\x33\xd5\x95\x59");
        assert_eq!(
            blake2b_8(b"hello world"),
            *b"\x87\x86\x33\xaa\x32\xa3\xb1\x50"
        );
        // Multi-block input (>128 bytes) exercises non-final compression iterations.
        let large: Vec<u8> = (0..300u32).map(|i| (i.wrapping_mul(31)) as u8).collect();
        let built = build(&large, 1, "multi-block");
        let parsed = parse_and_verify(&built).expect("multi-block roundtrip");
        assert_eq!(parsed.payload, large);
    }

    #[test]
    fn asav_roundtrip_and_resign() {
        let payload = br#"{"checkpoint":"alpha","tick":42}"#;
        let orig = build(payload, 0x0009_0000_0000_0001, "Slot 1");
        let parsed = parse_and_verify(&orig).expect("verify orig");
        assert_eq!(parsed.xuid, 0x0009_0000_0000_0001);
        assert_eq!(parsed.title, "Slot 1");
        assert_eq!(parsed.payload, payload);

        let resigned = resign(&orig, 0x0009_0000_0000_0002).expect("resign");
        let parsed2 = parse_and_verify(&resigned).expect("verify resigned");
        assert_eq!(parsed2.xuid, 0x0009_0000_0000_0002);
        assert_eq!(parsed2.title, "Slot 1");
        assert_eq!(parsed2.payload, payload);
    }

    #[test]
    fn asav_rejects_corrupt_digest_and_truncation_cleanly() {
        let orig = build(b"valid-save-payload", 0x1234, "CorruptCheck");

        let mut bad_digest = orig.clone();
        bad_digest[0x08] ^= 0xFF;
        assert!(matches!(
            parse_and_verify(&bad_digest),
            Err(AsavError::DigestMismatch { .. })
        ));

        let trunc = &orig[..orig.len() - 6];
        assert!(matches!(
            parse_and_verify(trunc),
            Err(AsavError::TruncatedPayload { .. })
        ));

        assert!(matches!(
            parse_and_verify(&orig[..16]),
            Err(AsavError::TruncatedHeader { .. })
        ));
    }
}

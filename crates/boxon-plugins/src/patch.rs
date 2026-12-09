//! Declarative `patches/*.toml` parser, AOB scanner, and two-phase interval conflict detector.
//!
//! # Ownership & Threading
//! [`PatchFile`], [`PatchSpec`], [`ResolvedPatch`], and [`PatchConflict`] are pure owned value
//! types (`Clone + Send + Sync`). Scanning and interval conflict checks borrow immutable `&[u8]`
//! pristine image slices and can run concurrently across plugins.
//!
//! # Dataflow
//! 1. **Parse & Validate:** `patches/*.toml` files are parsed via [`PatchFile::from_toml_str`],
//!    validating AOB patterns (`??` wildcards) and hex byte strings up front.
//! 2. **Phase 1 (Pristine Resolution):** Every [`PatchSpec`] is resolved against an untouched
//!    pristine image slice via [`resolve_patch`] / [`PatchFile::resolve_against`], producing
//!    half-open byte intervals `[start, end)` in [`ResolvedPatch`] and checking optional `expect`
//!    guards before any byte is modified.
//! 3. **Phase 2 (Conflict Detection & Apply):** [`check_patch_intervals`] detects any overlapping
//!    `[start, end)` write ranges across all enabled plugins before [`apply_resolved_patches`]
//!    commits writes atomically.

use std::fmt;

use memchr::memmem::Finder;
use serde::de::{self, Deserializer, Visitor};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors produced during declarative patch parsing, resolution, or interval conflict checking.
#[derive(Debug, Error)]
pub enum PatchError {
    /// Underlying TOML deserialization failure.
    #[error("failed to parse patch TOML: {0}")]
    TomlParse(#[from] toml::de::Error),
    /// Patch entry was missing a required name or had an invalid target selector.
    #[error("invalid patch '{name}': {reason}")]
    InvalidSpec {
        /// Patch name (or `"<unnamed>"`).
        name: String,
        /// Explanation of the structural defect.
        reason: String,
    },
    /// Malformed AOB pattern string.
    #[error("invalid AOB pattern '{pattern}': {reason}")]
    InvalidPattern {
        /// Raw pattern string.
        pattern: String,
        /// Parse failure reason.
        reason: &'static str,
    },
    /// Malformed hexadecimal byte string.
    #[error("invalid hex byte sequence '{hex}': {reason}")]
    InvalidHex {
        /// Raw hex string.
        hex: String,
        /// Parse failure reason.
        reason: &'static str,
    },
    /// AOB pattern matched zero locations in the pristine image.
    #[error("patch '{plugin_id}::{patch_name}' AOB pattern did not match pristine image")]
    PatternNotFound {
        /// Plugin identifier.
        plugin_id: String,
        /// Patch specification name.
        patch_name: String,
    },
    /// AOB pattern matched multiple locations in the pristine image.
    #[error("patch '{plugin_id}::{patch_name}' AOB pattern is ambiguous ({matches} matches)")]
    AmbiguousPattern {
        /// Plugin identifier.
        plugin_id: String,
        /// Patch specification name.
        patch_name: String,
        /// Number of matches found.
        matches: usize,
    },
    /// Resolved `[start, end)` interval falls outside the image buffer.
    #[error(
        "patch '{plugin_id}::{patch_name}' target range [{start:#x}..{end:#x}) exceeds image size {image_len:#x}"
    )]
    OutOfBounds {
        /// Plugin identifier.
        plugin_id: String,
        /// Patch specification name.
        patch_name: String,
        /// Start byte offset.
        start: usize,
        /// End byte offset (exclusive).
        end: usize,
        /// Pristine image byte length.
        image_len: usize,
    },
    /// Pristine bytes at target offset disagreed with `expect`.
    #[error(
        "patch '{plugin_id}::{patch_name}' expect guard mismatch at {offset:#x}: expected {expected}, found {actual}"
    )]
    ExpectMismatch {
        /// Plugin identifier.
        plugin_id: String,
        /// Patch specification name.
        patch_name: String,
        /// Target byte offset.
        offset: usize,
        /// Expected hex string.
        expected: String,
        /// Actual hex string read from pristine image.
        actual: String,
    },
    /// One or more pairs of resolved patches write to overlapping byte intervals.
    #[error("detected {} overlapping patch interval conflict(s)", .0.len())]
    IntervalConflicts(Vec<PatchConflict>),
}

/// Top-level `patches/*.toml` document containing `[[patches]]` entries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchFile {
    /// Ordered declarative patch rules.
    #[serde(default)]
    pub patches: Vec<PatchSpec>,
}

impl PatchFile {
    /// Parses a `patches/*.toml` document and validates all AOB/hex fields.
    pub fn from_toml_str(raw: &str) -> Result<Self, PatchError> {
        let file: Self = toml::from_str(raw)?;
        file.validate()?;
        Ok(file)
    }

    /// Validates that every [`PatchSpec`] has a name, valid target (`pattern` XOR `rva`), and valid hex bytes.
    pub fn validate(&self) -> Result<(), PatchError> {
        for spec in &self.patches {
            spec.validate()?;
        }
        Ok(())
    }

    /// Resolves every patch in this file against `pristine_image` without mutating any bytes.
    pub fn resolve_against(
        &self,
        plugin_id: &str,
        pristine_image: &[u8],
    ) -> Result<Vec<ResolvedPatch>, PatchError> {
        let mut out = Vec::with_capacity(self.patches.len());
        for spec in &self.patches {
            out.push(resolve_patch(plugin_id, spec, pristine_image)?);
        }
        Ok(out)
    }
}

/// Single `[[patches]]` rule inside a [`PatchFile`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchSpec {
    /// Human-readable rule name within the patch file.
    pub name: String,
    /// Masked array-of-bytes pattern with `?` or `??` wildcards (mutually exclusive with `rva`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
    /// Fixed relative virtual address / byte offset (mutually exclusive with `pattern`).
    #[serde(
        default,
        deserialize_with = "deserialize_opt_u64",
        skip_serializing_if = "Option::is_none"
    )]
    pub rva: Option<u64>,
    /// Signed byte displacement added to the matched pattern start or `rva`.
    #[serde(default)]
    pub offset: isize,
    /// Optional hex bytes expected at the target write address in the pristine image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expect: Option<String>,
    /// Replacement hex bytes to write at the resolved target site.
    pub write: String,
}

impl PatchSpec {
    /// Validates syntax and invariants of this patch rule prior to image scanning.
    pub fn validate(&self) -> Result<(), PatchError> {
        if self.name.trim().is_empty() {
            return Err(PatchError::InvalidSpec {
                name: "<unnamed>".to_string(),
                reason: "patch name must not be empty".to_string(),
            });
        }
        match (&self.pattern, self.rva) {
            (Some(_), Some(_)) => {
                return Err(PatchError::InvalidSpec {
                    name: self.name.clone(),
                    reason: "specify either 'pattern' or 'rva', not both".to_string(),
                });
            }
            (None, None) => {
                return Err(PatchError::InvalidSpec {
                    name: self.name.clone(),
                    reason: "must specify either 'pattern' or 'rva'".to_string(),
                });
            }
            (Some(pat), None) => {
                parse_aob_pattern(pat)?;
            }
            (None, Some(_)) => {}
        }
        if let Some(exp) = &self.expect {
            let bytes = parse_hex_bytes(exp)?;
            if bytes.is_empty() {
                return Err(PatchError::InvalidSpec {
                    name: self.name.clone(),
                    reason: "'expect' must not be empty when present".to_string(),
                });
            }
        }
        let write_bytes = parse_hex_bytes(&self.write)?;
        if write_bytes.is_empty() {
            return Err(PatchError::InvalidSpec {
                name: self.name.clone(),
                reason: "'write' byte sequence must not be empty".to_string(),
            });
        }
        Ok(())
    }
}

/// Phase-1 resolved patch interval bound to a concrete `[start, end)` range in the pristine image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedPatch {
    /// Owning plugin identifier.
    pub plugin_id: String,
    /// Patch rule name.
    pub patch_name: String,
    /// Inclusive start byte offset / RVA.
    pub start: usize,
    /// Exclusive end byte offset (`start + write.len()`).
    pub end: usize,
    /// Original pristine bytes at `[start..end)`.
    pub original: Vec<u8>,
    /// Replacement bytes to commit in phase 2.
    pub write: Vec<u8>,
}

/// Overlap record emitted when two [`ResolvedPatch`] intervals intersect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchConflict {
    /// First conflicting plugin ID.
    pub first_plugin: String,
    /// First conflicting patch name.
    pub first_patch: String,
    /// First half-open byte range `(start, end)`.
    pub first_range: (usize, usize),
    /// Second conflicting plugin ID.
    pub second_plugin: String,
    /// Second conflicting patch name.
    pub second_patch: String,
    /// Second half-open byte range `(start, end)`.
    pub second_range: (usize, usize),
    /// Intersection half-open byte range `(overlap_start, overlap_end)`.
    pub overlap_range: (usize, usize),
}

/// Parses a whitespace-separated hex AOB pattern (`"48 8B ?? 00"` or `"?"`).
pub fn parse_aob_pattern(raw: &str) -> Result<Vec<Option<u8>>, PatchError> {
    let mut out = Vec::new();
    for tok in raw.split_whitespace() {
        if matches!(tok, "?" | "??") {
            out.push(None);
        } else {
            let clean = tok
                .strip_prefix("0x")
                .or_else(|| tok.strip_prefix("0X"))
                .unwrap_or(tok);
            if clean.len() == 2 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
                let byte =
                    u8::from_str_radix(clean, 16).map_err(|_| PatchError::InvalidPattern {
                        pattern: raw.to_string(),
                        reason: "invalid hex digit in byte token",
                    })?;
                out.push(Some(byte));
            } else {
                return Err(PatchError::InvalidPattern {
                    pattern: raw.to_string(),
                    reason: "tokens must be 2-digit hex bytes or '??'",
                });
            }
        }
    }
    if out.is_empty() {
        return Err(PatchError::InvalidPattern {
            pattern: raw.to_string(),
            reason: "pattern must contain at least one byte or wildcard",
        });
    }
    Ok(out)
}

/// Parses a hex byte sequence (`"90 90"` or `"9090"` or `"0x90 0x90"`).
pub fn parse_hex_bytes(raw: &str) -> Result<Vec<u8>, PatchError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(PatchError::InvalidHex {
            hex: raw.to_string(),
            reason: "hex string is empty",
        });
    }
    if trimmed.contains(char::is_whitespace) {
        let mut out = Vec::new();
        for tok in trimmed.split_whitespace() {
            let clean = tok
                .strip_prefix("0x")
                .or_else(|| tok.strip_prefix("0X"))
                .unwrap_or(tok);
            if clean.len() != 2 || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(PatchError::InvalidHex {
                    hex: raw.to_string(),
                    reason: "whitespace-separated tokens must each be 2 hex digits",
                });
            }
            out.push(u8::from_str_radix(clean, 16).unwrap());
        }
        Ok(out)
    } else {
        let clean = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        if !clean.len().is_multiple_of(2) || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(PatchError::InvalidHex {
                hex: raw.to_string(),
                reason: "contiguous hex string must have an even number of hex digits",
            });
        }
        let mut out = Vec::with_capacity(clean.len() / 2);
        for chunk in clean.as_bytes().as_chunks::<2>().0 {
            let s = std::str::from_utf8(chunk).unwrap();
            out.push(u8::from_str_radix(s, 16).unwrap());
        }
        Ok(out)
    }
}

/// Scans `pristine_image` for all byte offsets matching `pattern`.
pub fn scan_aob(pristine_image: &[u8], pattern: &[Option<u8>]) -> Vec<usize> {
    if pattern.is_empty() || pristine_image.len() < pattern.len() {
        return Vec::new();
    }
    let (anchor_offset, anchor) = longest_fixed_run(pattern);
    if anchor.is_empty() {
        return (0..=pristine_image.len() - pattern.len()).collect();
    }
    let finder = Finder::new(&anchor);
    let mut hits = Vec::new();
    let mut pos = 0;
    while let Some(rel) = finder.find(&pristine_image[pos..]) {
        let hit = pos + rel;
        if let Some(start) = hit.checked_sub(anchor_offset)
            && let Some(end) = start.checked_add(pattern.len())
            && let Some(window) = pristine_image.get(start..end)
            && window
                .iter()
                .zip(pattern)
                .all(|(b, pat)| pat.is_none_or(|expected| expected == *b))
        {
            hits.push(start);
        }
        pos = hit + 1;
    }
    hits
}

/// Resolves a single [`PatchSpec`] against `pristine_image` (Phase 1).
pub fn resolve_patch(
    plugin_id: &str,
    spec: &PatchSpec,
    pristine_image: &[u8],
) -> Result<ResolvedPatch, PatchError> {
    spec.validate()?;
    let base: usize = if let Some(pat_str) = &spec.pattern {
        let pat = parse_aob_pattern(pat_str)?;
        let matches = scan_aob(pristine_image, &pat);
        match matches.as_slice() {
            [] => {
                return Err(PatchError::PatternNotFound {
                    plugin_id: plugin_id.to_string(),
                    patch_name: spec.name.clone(),
                });
            }
            [only] => *only,
            many => {
                return Err(PatchError::AmbiguousPattern {
                    plugin_id: plugin_id.to_string(),
                    patch_name: spec.name.clone(),
                    matches: many.len(),
                });
            }
        }
    } else {
        let rva_u64 = spec.rva.unwrap();
        usize::try_from(rva_u64).map_err(|_| PatchError::OutOfBounds {
            plugin_id: plugin_id.to_string(),
            patch_name: spec.name.clone(),
            start: usize::MAX,
            end: usize::MAX,
            image_len: pristine_image.len(),
        })?
    };

    let write_bytes = parse_hex_bytes(&spec.write)?;
    let start = base
        .checked_add_signed(spec.offset)
        .ok_or_else(|| PatchError::OutOfBounds {
            plugin_id: plugin_id.to_string(),
            patch_name: spec.name.clone(),
            start: 0,
            end: write_bytes.len(),
            image_len: pristine_image.len(),
        })?;
    let end = start
        .checked_add(write_bytes.len())
        .ok_or_else(|| PatchError::OutOfBounds {
            plugin_id: plugin_id.to_string(),
            patch_name: spec.name.clone(),
            start,
            end: usize::MAX,
            image_len: pristine_image.len(),
        })?;

    if end > pristine_image.len() {
        return Err(PatchError::OutOfBounds {
            plugin_id: plugin_id.to_string(),
            patch_name: spec.name.clone(),
            start,
            end,
            image_len: pristine_image.len(),
        });
    }

    if let Some(expect_str) = &spec.expect {
        let expect_bytes = parse_hex_bytes(expect_str)?;
        let exp_end = start
            .checked_add(expect_bytes.len())
            .filter(|&e| e <= pristine_image.len())
            .ok_or_else(|| PatchError::OutOfBounds {
                plugin_id: plugin_id.to_string(),
                patch_name: spec.name.clone(),
                start,
                end: start.saturating_add(expect_bytes.len()),
                image_len: pristine_image.len(),
            })?;
        let actual_slice = &pristine_image[start..exp_end];
        if actual_slice != expect_bytes.as_slice() {
            return Err(PatchError::ExpectMismatch {
                plugin_id: plugin_id.to_string(),
                patch_name: spec.name.clone(),
                offset: start,
                expected: format_hex(expect_bytes.as_slice()),
                actual: format_hex(actual_slice),
            });
        }
    }

    Ok(ResolvedPatch {
        plugin_id: plugin_id.to_string(),
        patch_name: spec.name.clone(),
        start,
        end,
        original: pristine_image[start..end].to_vec(),
        write: write_bytes,
    })
}

/// Returns all overlapping interval conflicts among `patches` in deterministic sorted order.
pub fn find_patch_conflicts(patches: &[ResolvedPatch]) -> Vec<PatchConflict> {
    let mut indexed: Vec<(usize, &ResolvedPatch)> = patches.iter().enumerate().collect();
    indexed.sort_by(|(ia, a), (ib, b)| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| ia.cmp(ib))
    });

    let mut conflicts = Vec::new();
    for i in 0..indexed.len() {
        let (_, a) = indexed[i];
        for &(_, b) in &indexed[i + 1..] {
            if b.start >= a.end {
                break;
            }
            let overlap_start = a.start.max(b.start);
            let overlap_end = a.end.min(b.end);
            if overlap_start < overlap_end {
                conflicts.push(PatchConflict {
                    first_plugin: a.plugin_id.clone(),
                    first_patch: a.patch_name.clone(),
                    first_range: (a.start, a.end),
                    second_plugin: b.plugin_id.clone(),
                    second_patch: b.patch_name.clone(),
                    second_range: (b.start, b.end),
                    overlap_range: (overlap_start, overlap_end),
                });
            }
        }
    }
    conflicts
}

/// Phase-2 conflict detector: verifies that no two [`ResolvedPatch`] intervals intersect.
pub fn check_patch_intervals(patches: &[ResolvedPatch]) -> Result<(), PatchError> {
    let conflicts = find_patch_conflicts(patches);
    if conflicts.is_empty() {
        Ok(())
    } else {
        Err(PatchError::IntervalConflicts(conflicts))
    }
}

/// Validates non-overlapping intervals and bounds first, then commits all `patches` atomically to `image`.
pub fn apply_resolved_patches(
    image: &mut [u8],
    patches: &[ResolvedPatch],
) -> Result<(), PatchError> {
    check_patch_intervals(patches)?;
    for p in patches {
        if p.end > image.len() || p.end.checked_sub(p.start) != Some(p.write.len()) {
            return Err(PatchError::OutOfBounds {
                plugin_id: p.plugin_id.clone(),
                patch_name: p.patch_name.clone(),
                start: p.start,
                end: p.end,
                image_len: image.len(),
            });
        }
    }
    for p in patches {
        image[p.start..p.end].copy_from_slice(&p.write);
    }
    Ok(())
}

fn longest_fixed_run(pattern: &[Option<u8>]) -> (usize, Vec<u8>) {
    let (mut best_start, mut best_len) = (0usize, 0usize);
    let mut cur_start = 0usize;
    for (idx, item) in pattern.iter().enumerate() {
        if item.is_none() {
            cur_start = idx + 1;
        } else if idx + 1 - cur_start > best_len {
            best_start = cur_start;
            best_len = idx + 1 - cur_start;
        }
    }
    let bytes = pattern[best_start..best_start + best_len]
        .iter()
        .flatten()
        .copied()
        .collect();
    (best_start, bytes)
}

fn format_hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn deserialize_opt_u64<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    struct OptU64Visitor;
    impl<'de> Visitor<'de> for OptU64Visitor {
        type Value = Option<u64>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an unsigned integer or hex string like \"0x1040\"")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: Deserializer<'de>>(self, d2: D2) -> Result<Self::Value, D2::Error> {
            d2.deserialize_any(Self)
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            u64::try_from(v).map(Some).map_err(de::Error::custom)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            let t = v.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16)
                    .map(Some)
                    .map_err(de::Error::custom)
            } else {
                t.parse::<u64>().map(Some).map_err(de::Error::custom)
            }
        }
    }
    d.deserialize_option(OptU64Visitor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_patches_toml_resolves_aob_and_rva_and_applies() {
        let mut image = vec![
            0x55, 0x48, 0x89, 0xE5, // 0x00..0x04
            0x48, 0x8B, 0x45, 0x18, 0x74, 0x0A, // 0x04..0x0A
            0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3, // 0x0A..0x10
        ];

        let toml_text = r#"
[[patches]]
name = "force_branch"
pattern = "48 8B ?? 18 74 0A"
offset = 4
expect = "74 0A"
write = "EB 0A"

[[patches]]
name = "zero_return"
rva = "0x0B"
expect = "01 00 00 00"
write = "00 00 00 00"
"#;
        let pf = PatchFile::from_toml_str(toml_text).unwrap();
        let resolved = pf.resolve_against("acme.test-patch", &image).unwrap();
        assert_eq!(resolved.len(), 2);
        assert_eq!((resolved[0].start, resolved[0].end), (8, 10));
        assert_eq!((resolved[1].start, resolved[1].end), (11, 15));

        apply_resolved_patches(&mut image, &resolved).unwrap();
        assert_eq!(image[8..10], [0xEB, 0x0A]);
        assert_eq!(image[11..15], [0x00, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn detects_overlapping_intervals_and_preserves_pristine_image() {
        let mut image = vec![0x48, 0x8B, 0x05, 0x11, 0x22, 0x33, 0x44, 0x90];
        let p1 = PatchFile::from_toml_str(
            r#"
[[patches]]
name = "patch_a"
pattern = "48 8B 05 ?? ?? ?? ??"
offset = 3
write = "AA BB CC DD"
"#,
        )
        .unwrap();
        let p2 = PatchFile::from_toml_str(
            r#"
[[patches]]
name = "patch_b"
rva = 5
write = "EE FF"
"#,
        )
        .unwrap();

        let mut all = p1.resolve_against("acme.mod-a", &image).unwrap();
        all.extend(p2.resolve_against("acme.mod-b", &image).unwrap());

        let err = apply_resolved_patches(&mut image, &all).unwrap_err();
        match err {
            PatchError::IntervalConflicts(conflicts) => {
                assert_eq!(conflicts.len(), 1);
                assert_eq!(conflicts[0].overlap_range, (5, 7));
            }
            other => panic!("expected IntervalConflicts, got {other:?}"),
        }
        // Image was never partially mutated!
        assert_eq!(image, vec![0x48, 0x8B, 0x05, 0x11, 0x22, 0x33, 0x44, 0x90]);
    }
}

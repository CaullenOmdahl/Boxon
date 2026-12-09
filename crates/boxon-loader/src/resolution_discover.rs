//! Clean-room structural discovery of generic upscaler scale sites.
//!
//! When no external `TitleProfile` supplies a [`ResolutionSpec`], [`discover_resolution_spec`]
//! scans mapped PE32+ executable sections for unique structural compiler patterns (such as
//! initializing an upscaler object's minimum render-scale field alongside its clamped scale store)
//! so `BOXON_RENDER_SCALE` and live scale overrides work out of the box without hardcoded RVAs or
//! hashes. Returns `None` cleanly whenever a pattern is absent or ambiguous (`!= 1` match).

use crate::resolution::{DEFAULT_MODES, OwnScaleSpec, ResolutionSpec, Site};

/// PE32+ `IMAGE_SCN_MEM_EXECUTE` section flag.
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// IEEE-754 little-endian `2.0 / 3.0_f32` (`0x3f2a_aaab`) default minimum scale constant.
const TWO_THIRDS_F32_BYTES: [u8; 4] = [0xab, 0xaa, 0x2a, 0x3f];

/// Length of the full structural sequence:
/// `mov dword [rcx+off1], imm32` (10) + `call rel32` (5)
/// + `vmaxss xmm0, xmm0, [rsi+off1]` (8) + `vmovss [rsi+off2], xmm0` (8).
const OWN_SCALE_SEQ_LEN: usize = 31;

/// Scans `code` (mapped at `base_rva`) for all matches of the structural upscaler minimum-scale
/// clamp sequence, appending discovered [`OwnScaleSpec`] candidates to `out`.
pub fn collect_own_scale_in_slice(code: &[u8], base_rva: usize, out: &mut Vec<OwnScaleSpec>) {
    if code.len() < OWN_SCALE_SEQ_LEN {
        return;
    }
    let finder = memchr::memmem::Finder::new(&TWO_THIRDS_F32_BYTES);
    for imm_idx in finder.find_iter(code) {
        if imm_idx < 6 {
            continue;
        }
        let start = imm_idx - 6;
        if start + OWN_SCALE_SEQ_LEN > code.len() {
            continue;
        }
        let seq = &code[start..start + OWN_SCALE_SEQ_LEN];
        // 1. mov dword ptr [rcx + off1], 2/3f (`c7 81 <off1> ab aa 2a 3f`)
        if seq[0..2] != [0xc7, 0x81] || seq[6..10] != TWO_THIRDS_F32_BYTES {
            continue;
        }
        // 2. call rel32 (`e8 <rel32>`)
        if seq[10] != 0xe8 {
            continue;
        }
        // 3. vmaxss xmm0, xmm0, dword ptr [rsi + off1] (`c5 fa 5f 86 <off1>`)
        // 4. vmovss dword ptr [rsi + off2], xmm0 (`c5 fa 11 86 <off2>`) with off2 == off1 + 4
        if seq[15..19] != [0xc5, 0xfa, 0x5f, 0x86] || seq[23..27] != [0xc5, 0xfa, 0x11, 0x86] {
            continue;
        }
        let off1 = u32::from_le_bytes(seq[2..6].try_into().expect("4-byte offset"));
        let off1_check = u32::from_le_bytes(seq[19..23].try_into().expect("4-byte offset"));
        let off2 = u32::from_le_bytes(seq[27..31].try_into().expect("4-byte offset"));
        if off1 != off1_check || off2 != off1.wrapping_add(4) {
            continue;
        }
        out.push(OwnScaleSpec {
            site: Site {
                at: base_rva + start,
                what: "own_scale (discovered)".to_owned(),
                bytes: seq[0..10].to_vec(),
            },
            prefix_len: 6,
            scale_field_offset: off1,
            max_field_offset: off2,
        });
    }
}

/// Discovers a unique [`OwnScaleSpec`] across mapped PE32+ executable sections in `image`.
///
/// If `image` has a valid PE32+ header, only `IMAGE_SCN_MEM_EXECUTE` sections are scanned at their
/// mapped `VirtualAddress` ranges. Returns `None` if zero or multiple matches exist so an
/// ambiguous site is never patched.
pub fn discover_own_scale(image: &[u8]) -> Option<OwnScaleSpec> {
    let mut matches = Vec::new();
    if let Some(sections) = mapped_exec_sections(image) {
        for (vaddr, slice) in sections {
            collect_own_scale_in_slice(slice, vaddr, &mut matches);
            if matches.len() > 1 {
                return None;
            }
        }
    } else {
        collect_own_scale_in_slice(image, 0, &mut matches);
    }
    if matches.len() == 1 {
        matches.into_iter().next()
    } else {
        None
    }
}

/// Discovers a generic [`ResolutionSpec`] from mapped PE32+ image bytes when no external
/// `TitleProfile` supplies resolution hooks.
pub fn discover_resolution_spec(image: &[u8]) -> Option<ResolutionSpec> {
    let own = discover_own_scale(image)?;
    let scale_field_offset = own.scale_field_offset;
    Some(ResolutionSpec {
        modes: DEFAULT_MODES.to_vec(),
        valid_upscaler_kinds: Vec::new(),
        output: None,
        pool_check: None,
        own_scale: Some(own),
        ffx_scale: None,
        picker: None,
        ffx_min_scale: 0.67,
        upscaler_scale_field_offset: scale_field_offset,
    })
}

/// Enumerates `(virtual_address, mapped_slice)` for all `IMAGE_SCN_MEM_EXECUTE` sections of a
/// mapped PE32+ image, returning `None` if `image` does not begin with a valid MZ/PE header.
fn mapped_exec_sections(image: &[u8]) -> Option<Vec<(usize, &[u8])>> {
    if image.get(0..2) != Some(b"MZ") || image.len() < 0x40 {
        return None;
    }
    let pe_off = u32::from_le_bytes(image[0x3c..0x40].try_into().ok()?) as usize;
    if image.get(pe_off..pe_off + 4) != Some(b"PE\0\0") || image.len() < pe_off + 24 {
        return None;
    }
    let num_sec = usize::from(u16::from_le_bytes(image[pe_off + 6..pe_off + 8].try_into().ok()?));
    let opt_sz = usize::from(u16::from_le_bytes(
        image[pe_off + 20..pe_off + 22].try_into().ok()?,
    ));
    let sec_table = pe_off + 24 + opt_sz;
    if image.len() < sec_table + num_sec * 40 {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..num_sec {
        let h = &image[sec_table + i * 40..sec_table + (i + 1) * 40];
        let vsize = u32::from_le_bytes(h[8..12].try_into().ok()?) as usize;
        let vaddr = u32::from_le_bytes(h[12..16].try_into().ok()?) as usize;
        let chars = u32::from_le_bytes(h[36..40].try_into().ok()?);
        if chars & IMAGE_SCN_MEM_EXECUTE == 0 {
            continue;
        }
        let end = vaddr.saturating_add(vsize).min(image.len());
        if vaddr < end {
            out.push((vaddr, &image[vaddr..end]));
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_clamp_seq(off1: u32, off1_check: u32, off2: u32) -> Vec<u8> {
        let mut s = Vec::with_capacity(OWN_SCALE_SEQ_LEN);
        s.extend([0xc7, 0x81]);
        s.extend(off1.to_le_bytes());
        s.extend(TWO_THIRDS_F32_BYTES);
        s.extend([0xe8, 0x10, 0x20, 0x00, 0x00]);
        s.extend([0xc5, 0xfa, 0x5f, 0x86]);
        s.extend(off1_check.to_le_bytes());
        s.extend([0xc5, 0xfa, 0x11, 0x86]);
        s.extend(off2.to_le_bytes());
        s
    }

    #[test]
    fn discovers_unique_own_scale_clamp_site() {
        let mut code = vec![0x90u8; 64];
        let seq = synthetic_clamp_seq(0x90, 0x90, 0x94);
        code.splice(16..16 + seq.len(), seq.iter().copied());
        let spec = discover_resolution_spec(&code).expect("discover unique own_scale");
        let own = spec.own_scale.expect("own_scale");
        assert_eq!(own.site.at, 16);
        assert_eq!(own.prefix_len, 6);
        assert_eq!(own.scale_field_offset, 0x90);
        assert_eq!(own.max_field_offset, 0x94);
        assert_eq!(spec.upscaler_scale_field_offset, 0x90);
    }

    #[test]
    fn rejects_mismatched_vmaxss_offset() {
        let mut code = vec![0x90u8; 64];
        let seq = synthetic_clamp_seq(0x90, 0x98, 0x94);
        code.splice(16..16 + seq.len(), seq);
        assert!(discover_own_scale(&code).is_none());

        let mut code2 = vec![0x90u8; 64];
        let seq2 = synthetic_clamp_seq(0x90, 0x90, 0x98);
        code2.splice(16..16 + seq2.len(), seq2);
        assert!(discover_own_scale(&code2).is_none());
    }

    #[test]
    fn rejects_ambiguous_duplicate_sites() {
        let mut code = vec![0x90u8; 128];
        let seq = synthetic_clamp_seq(0x90, 0x90, 0x94);
        code[8..8 + seq.len()].copy_from_slice(&seq);
        code[64..64 + seq.len()].copy_from_slice(&seq);
        assert!(discover_own_scale(&code).is_none());
    }
}

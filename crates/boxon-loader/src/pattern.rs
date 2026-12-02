//! Generic masked array-of-bytes (AOB) pattern parser and scanner.

/// Parses a whitespace-separated hex byte pattern (`"48 8B ?? 00"` or `"?"`).
///
/// Returns `None` if empty or any token is neither a wildcard nor two hex digits.
pub fn parse_pattern(pattern: &str) -> Option<Vec<Option<u8>>> {
    let mut out = Vec::new();
    for tok in pattern.split_whitespace() {
        if matches!(tok, "?" | "??") {
            out.push(None);
        } else if tok.len() == 2 && tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            out.push(Some(u8::from_str_radix(tok, 16).ok()?));
        } else {
            return None;
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Returns `(start_index, bytes)` of the longest contiguous non-wildcard run in `pattern`.
pub fn longest_fixed_run(pattern: &[Option<u8>]) -> (usize, Vec<u8>) {
    let (mut best, mut start) = ((0, 0), 0);
    for (i, p) in pattern.iter().enumerate() {
        if p.is_none() {
            start = i + 1;
        } else if i + 1 - start > best.1 {
            best = (start, i + 1 - start);
        }
    }
    let run = pattern[best.0..best.0 + best.1]
        .iter()
        .flatten()
        .copied()
        .collect();
    (best.0, run)
}

/// Returns every byte offset in `code` where masked `pattern` matches.
pub fn matches(code: &[u8], pattern: &[Option<u8>]) -> Vec<usize> {
    if pattern.is_empty() || code.len() < pattern.len() {
        return Vec::new();
    }
    let (anchor_at, anchor) = longest_fixed_run(pattern);
    if anchor.is_empty() {
        return (0..=code.len() - pattern.len()).collect();
    }
    let mut out = Vec::new();
    let finder = memchr::memmem::Finder::new(&anchor);
    let mut pos = 0;
    while let Some(rel) = finder.find(&code[pos..]) {
        let hit = pos + rel;
        if let Some(start) = hit.checked_sub(anchor_at)
            && start
                .checked_add(pattern.len())
                .and_then(|end| code.get(start..end))
                .is_some_and(|window| {
                    window
                        .iter()
                        .zip(pattern)
                        .all(|(b, p)| p.is_none_or(|p| p == *b))
                })
        {
            out.push(start);
        }
        pos = hit + 1;
    }
    out
}

/// Returns the RVA of the unique match of `pattern` across executable, readable,
/// non-discardable sections of `image`, or `None` (logging diagnostics) if zero
/// or multiple matches occur.
#[cfg(windows)]
pub fn find_once(image: &crate::LoadedImage, what: &str, pattern: &str) -> Option<usize> {
    const DISCARDABLE: u32 = 0x0200_0000;
    const EXECUTE: u32 = 0x2000_0000;
    const READ: u32 = 0x4000_0000;

    let Some(pattern) = parse_pattern(pattern) else {
        eprintln!("Boxon: {what} not patched: invalid byte pattern");
        return None;
    };
    let mut found = Vec::new();
    for s in image
        .info()
        .sections
        .iter()
        .filter(|s| s.characteristics & EXECUTE != 0)
    {
        let start = s.rva as usize;
        let len = s.virtual_size as usize;
        if len == 0 {
            continue;
        }
        if s.characteristics & (DISCARDABLE | READ) != READ
            || start
                .checked_add(len)
                .is_none_or(|end| end > image.info().size_of_image as usize)
        {
            eprintln!(
                "Boxon: {what} not patched: cannot scan executable section {}",
                s.name
            );
            return None;
        }
        // SAFETY: Windows mapped this readable, non-discardable section
        // inside the image and no target or diagnostic thread is running.
        let code = unsafe { std::slice::from_raw_parts((image.base() + start) as *const u8, len) };
        found.extend(matches(code, &pattern).into_iter().map(|at| start + at));
    }
    match found[..] {
        [rva] => Some(rva),
        [] => {
            eprintln!("Boxon: {what} not patched: pattern did not match in this binary");
            None
        }
        _ => {
            eprintln!(
                "Boxon: {what} not patched: pattern matched {} places in this binary",
                found.len()
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_masked_patterns_and_rejects_invalid() {
        assert_eq!(
            parse_pattern("48 8B ?? 00 ? C3"),
            Some(vec![
                Some(0x48),
                Some(0x8B),
                None,
                Some(0x00),
                None,
                Some(0xC3)
            ])
        );
        assert!(parse_pattern("").is_none());
        assert!(parse_pattern("48 ZZ").is_none());
        assert!(parse_pattern("48 123").is_none());
        assert!(parse_pattern("+8").is_none());
        assert!(parse_pattern("48 +8 C3").is_none());
    }

    #[test]
    fn longest_fixed_run_anchors_search() {
        let pat = parse_pattern("01 ?? 02 03 ?? 04 05 06 ??").unwrap();
        assert_eq!(longest_fixed_run(&pat), (5, vec![4, 5, 6]));
    }

    #[test]
    fn matches_with_wildcards_and_bounds() {
        let pat = parse_pattern("48 83 EC ?? ?? 90 C3").unwrap();
        let mut code = vec![0x90u8; 0x80];
        code[0x10..0x17].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0xAA, 0x90, 0xC3]);
        code[0x40..0x47].copy_from_slice(&[0x48, 0x83, 0xEC, 0x30, 0xBB, 0x90, 0xC3]);
        assert_eq!(matches(&code, &pat), vec![0x10, 0x40]);

        // Mismatched fixed byte is rejected.
        code[0x45] = 0x91;
        assert_eq!(matches(&code, &pat), vec![0x10]);

        // Truncated slice at either end does not match.
        let exact = [0x48, 0x83, 0xEC, 0x28, 0xAA, 0x90, 0xC3];
        assert!(matches(&exact[1..], &pat).is_empty());
        assert!(matches(&exact[..exact.len() - 1], &pat).is_empty());
    }

    #[test]
    fn matches_overlapping_anchors() {
        let pat = parse_pattern("AA AA ?? BB").unwrap();
        assert_eq!(matches(&[0xAA, 0xAA, 0xAA, 0x00, 0xBB], &pat), vec![1]);

        let repeated = parse_pattern("90 90 90").unwrap();
        assert_eq!(matches(&[0x90; 5], &repeated), vec![0, 1, 2]);
    }
}

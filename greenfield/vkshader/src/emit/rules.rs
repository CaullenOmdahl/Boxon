//! Scoped per-shader lowering and optimization rule registry (#145).
//!
//! INVARIANT (#145, #171): Hashed into `BOXON_SHADER_SOURCE_HASH` in `build.rs` so rule changes
//! invalidate shader caches cleanly until per-digest `cache_key_suffix` is wired into all caches.

/// Per-shader lowering and optimization overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderRules {
    pub disable_loop_limit: bool,
    pub force_wave32: bool,
    pub opt_mask_override: Option<u32>,
}

/// Returns the scoped rule set matching a 16-byte shader container digest.
// reason: the digest match is the extension point for scoped per-shader rule sets; none are registered now.
#[allow(clippy::match_single_binding)]
pub fn rules_for_digest(digest: &[u8; 16]) -> ShaderRules {
    match *digest {
        _ => ShaderRules::default(),
    }
}

/// Computes a deterministic key over `rules` (`0` when equal to [`ShaderRules::default`]).
pub fn rule_key(rules: ShaderRules) -> u64 {
    if rules == ShaderRules::default() {
        return 0;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |b: u8| {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    feed(u8::from(rules.disable_loop_limit));
    feed(u8::from(rules.force_wave32));
    match rules.opt_mask_override {
        Some(mask) => {
            feed(1);
            for byte in mask.to_le_bytes() {
                feed(byte);
            }
        }
        None => feed(0),
    }
    if h == 0 { 1 } else { h }
}

/// Deterministic per-shader cache key contribution for a matched rule set (`0` for defaults).
pub fn rule_key_for_digest(digest: &[u8; 16]) -> u64 {
    rule_key(rules_for_digest(digest))
}

/// Optional cache key suffix (`.r<hex>`) appended only when a scoped rule applies to `digest`.
pub fn cache_key_suffix(digest: &[u8; 16]) -> Option<String> {
    let key = rule_key_for_digest(digest);
    (key != 0).then(|| format!(".r{key:016x}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_rules_produce_zero_key_and_no_suffix() {
        let digest = [0x12u8; 16];
        assert_eq!(rules_for_digest(&digest), ShaderRules::default());
        assert_eq!(rule_key_for_digest(&digest), 0);
        assert_eq!(cache_key_suffix(&digest), None);
    }

    #[test]
    fn custom_rules_produce_deterministic_distinct_keys_and_suffixes() {
        let r1 = ShaderRules { disable_loop_limit: true, ..Default::default() };
        let r2 = ShaderRules { force_wave32: true, opt_mask_override: Some(0x3f), ..Default::default() };
        let k1 = rule_key(r1);
        let k2 = rule_key(r2);
        assert_ne!(k1, 0);
        assert_ne!(k2, 0);
        assert_ne!(k1, k2);
        assert_eq!(k1, rule_key(r1));
    }
}

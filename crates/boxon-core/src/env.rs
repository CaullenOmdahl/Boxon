//! Environment variable lookup with `BOXON_*` primary and `VICTORY_*` legacy fallback.

use std::ffi::OsString;
use std::str::FromStr;

fn key_pair(key: &str) -> (String, String) {
    let suffix = key
        .strip_prefix("BOXON_")
        .or_else(|| key.strip_prefix("VICTORY_"))
        .unwrap_or(key);
    (format!("BOXON_{suffix}"), format!("VICTORY_{suffix}"))
}

/// Reads `BOXON_<SUFFIX>`, falling back to `VICTORY_<SUFFIX>` when unset.
pub fn var_os(key: &str) -> Option<OsString> {
    let (primary, legacy) = key_pair(key);
    std::env::var_os(&primary).or_else(|| std::env::var_os(&legacy))
}

/// Reads `BOXON_<SUFFIX>` as UTF-8, falling back to `VICTORY_<SUFFIX>`.
pub fn var(key: &str) -> Option<String> {
    var_result(key).ok()
}

/// Drop-in replacement for `std::env::var` checking `BOXON_*` then `VICTORY_*`.
pub fn var_result(key: &str) -> Result<String, std::env::VarError> {
    let (primary, legacy) = key_pair(key);
    match std::env::var(&primary) {
        Ok(v) => Ok(v),
        Err(std::env::VarError::NotPresent) => std::env::var(&legacy),
        Err(e) => Err(e),
    }
}

/// Returns `true` when the resolved variable equals `"1"` (trimmed).
pub fn flag(key: &str) -> bool {
    var(key).is_some_and(|v| v.trim() == "1")
}

/// Returns `true` when the resolved variable is present and not `"0"`.
pub fn enabled_unless_zero(key: &str) -> bool {
    var_os(key).is_none_or(|v| v != "0")
}

/// Parses the resolved variable using `FromStr`.
pub fn parse<T: FromStr>(key: &str) -> Option<T> {
    var(key).and_then(|v| v.trim().parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_boxon_then_victory_fallback() {
        let _guard = std::sync::Mutex::new(());
        // Verify key_pair normalization across prefix variants.
        assert_eq!(
            key_pair("BOXON_THIN"),
            ("BOXON_THIN".to_owned(), "VICTORY_THIN".to_owned())
        );
        assert_eq!(
            key_pair("VICTORY_THIN"),
            ("BOXON_THIN".to_owned(), "VICTORY_THIN".to_owned())
        );
        assert_eq!(
            key_pair("THIN"),
            ("BOXON_THIN".to_owned(), "VICTORY_THIN".to_owned())
        );
    }

    #[test]
    fn reads_legacy_when_primary_absent() {
        // Use unique test keys to avoid racing with parallel tests.
        // SAFETY: unique test-only environment key not shared with other tests.
        unsafe {
            std::env::set_var("VICTORY_UNIT_TEST_ENV_ONLY", "legacy_val");
        }
        assert_eq!(
            var("BOXON_UNIT_TEST_ENV_ONLY").as_deref(),
            Some("legacy_val")
        );
        // SAFETY: unique test-only environment key not shared with other tests.
        unsafe {
            std::env::set_var("BOXON_UNIT_TEST_ENV_ONLY", "primary_val");
        }
        assert_eq!(
            var("BOXON_UNIT_TEST_ENV_ONLY").as_deref(),
            Some("primary_val")
        );
        // SAFETY: cleaning up unique test-only environment keys.
        unsafe {
            std::env::remove_var("BOXON_UNIT_TEST_ENV_ONLY");
            std::env::remove_var("VICTORY_UNIT_TEST_ENV_ONLY");
        }
    }
}

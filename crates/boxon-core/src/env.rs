//! Environment variable lookup (`BOXON_*`).

use std::ffi::OsString;
use std::str::FromStr;

fn key_name(key: &str) -> String {
    let suffix = key.strip_prefix("BOXON_").unwrap_or(key);
    format!("BOXON_{suffix}")
}

/// Reads `BOXON_<SUFFIX>`.
pub fn var_os(key: &str) -> Option<OsString> {
    std::env::var_os(key_name(key))
}

/// Reads `BOXON_<SUFFIX>` as UTF-8.
pub fn var(key: &str) -> Option<String> {
    var_result(key).ok()
}

/// Drop-in replacement for `std::env::var` checking `BOXON_*`.
pub fn var_result(key: &str) -> Result<String, std::env::VarError> {
    std::env::var(key_name(key))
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
    fn normalizes_boxon_key_name() {
        assert_eq!(key_name("BOXON_THIN"), "BOXON_THIN");
        assert_eq!(key_name("THIN"), "BOXON_THIN");
    }

    #[test]
    fn reads_boxon_env_var() {
        // SAFETY: unique test-only environment key not shared with other tests.
        unsafe {
            std::env::set_var("BOXON_UNIT_TEST_ENV_ONLY", "primary_val");
        }
        assert_eq!(
            var("BOXON_UNIT_TEST_ENV_ONLY").as_deref(),
            Some("primary_val")
        );
        assert_eq!(var("UNIT_TEST_ENV_ONLY").as_deref(), Some("primary_val"));
        // SAFETY: cleaning up unique test-only environment key.
        unsafe {
            std::env::remove_var("BOXON_UNIT_TEST_ENV_ONLY");
        }
    }
}

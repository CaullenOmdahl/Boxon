//! The `BOXON_*` on/off switches (`toggled!`).

/// A switch that is on unless its variable is `0`, read once.
#[cfg(windows)]
#[macro_export]
#[doc(hidden)]
macro_rules! toggled {
    ($name:literal) => {{
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| boxon_core::env::enabled_unless_zero($name))
    }};
}

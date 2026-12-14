//! Platform-level data formats for the D3D12.X / unified-memory / RDNA2 framework.
//!
//! Each module is pure (bytes in, bytes out, no I/O): [`texture`] (the
//! GPU's tiled texture layouts and copies to and from linear rows). Planned:
//! BCPack textures, audio codecs (XMA2, Opus), and the zlib streams used by
//! hardware decompression.

pub mod asav;
pub mod bcpack;
mod detile;
pub mod manifest;
pub mod overlay_shm;
pub mod texture;
pub mod xma;
pub mod xor;
pub mod xvc;

#[cfg(test)]
pub(crate) fn env_var(key: &str) -> Result<String, std::env::VarError> {
    let suffix = key.strip_prefix("BOXON_").unwrap_or(key);
    std::env::var(format!("BOXON_{suffix}"))
}

#[cfg(test)]
pub(crate) fn env_var_os(key: &str) -> Option<std::ffi::OsString> {
    let suffix = key.strip_prefix("BOXON_").unwrap_or(key);
    std::env::var_os(format!("BOXON_{suffix}"))
}

//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

/// The version of what the translator makes, part of the key of every
/// cached translation (`boxon-gpu-vk`'s `shader_cache`): **bump it with any
/// change that changes the translation of a shader** (its DXIL or what the
/// host binds for it). Changes that do not (speed, diagnostics, tests,
/// shaders that did not translate before) leave it, and every shader
/// translated before is kept across the rebuild. `boxon shaders`
/// translates again what an earlier build of the translator cached and says
/// how many came out different: if any did, the bump was due.
pub const TRANSLATOR_VERSION: u32 = 10;

pub(crate) fn env_var(key: &str) -> Result<String, std::env::VarError> {
    let suffix = key
        .strip_prefix("BOXON_")
        .or_else(|| key.strip_prefix("VICTORY_"))
        .unwrap_or(key);
    match std::env::var(format!("BOXON_{suffix}")) {
        Ok(v) => Ok(v),
        Err(std::env::VarError::NotPresent) => std::env::var(format!("VICTORY_{suffix}")),
        Err(e) => Err(e),
    }
}

pub(crate) fn env_var_os(key: &str) -> Option<std::ffi::OsString> {
    let suffix = key
        .strip_prefix("BOXON_")
        .or_else(|| key.strip_prefix("VICTORY_"))
        .unwrap_or(key);
    std::env::var_os(format!("BOXON_{suffix}"))
        .or_else(|| std::env::var_os(format!("VICTORY_{suffix}")))
}

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

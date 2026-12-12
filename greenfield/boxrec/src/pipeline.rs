//! `CreatePipeline` creation arguments (layout from `replay.rs`): shader
//! count (u32), per shader a stage name and a container (memory each), a
//! flag (u8) and the graphics state bytes when set, then the interface id.

use crate::args::Args;

pub struct PipelineDesc<'a> {
    /// (stage name, shader container bytes).
    pub shaders: Vec<(&'a str, &'a [u8])>,
    /// The serialized graphics state (blend, raster, depth, formats...).
    pub graphics: Option<&'a [u8]>,
}

/// Parses the arguments of a `CreatePipeline` creation (after its header).
pub fn parse(args: &[u8]) -> Option<PipelineDesc<'_>> {
    let mut a = Args(args);
    let n = a.u32();
    if n > 64 {
        return None;
    }
    let mut shaders = Vec::new();
    for _ in 0..n {
        let stage = std::str::from_utf8(a.bytes()?).ok()?;
        let code = a.bytes()?;
        shaders.push((stage, code));
    }
    let graphics = if a.u8() != 0 { a.bytes() } else { None };
    Some(PipelineDesc { shaders, graphics })
}

/// Content hash used in shader file names (BLAKE3, first 16 bytes, hex).
pub fn hash_hex(bytes: &[u8]) -> String {
    let h = blake3::hash(bytes);
    h.as_bytes()[..16].iter().map(|b| format!("{b:02x}")).collect()
}

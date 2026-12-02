//! Dual-source blending: the pixel shader's second target becomes blend source 1.
//!
//! A D3D12 pipeline whose render target 0 blends with a `SRC1_*` factor (D3D12_BLEND 16-19) blends
//! with the pixel shader's `SV_Target1` as the second source; on the console the shader exports
//! MRT0 and MRT1 and the colour block reads MRT1 as source 1. In Vulkan source 1 is the fragment
//! output at `Location 0, Index 1`. dxil-spirv decorates `SV_Target<n>` with `Location n` unless
//! it is told the pipeline blends dual-source (`DXIL_SPV_OPTION_DUAL_SOURCE_BLENDING`,
//! dxil_converter.cpp:5143-5152: `Location 0` and `Index start_row`; rows from 2 on are not
//! emitted, 5018). vkd3d-proton tells it per pipeline: state.c:4184 `is_dual_source_blending` (RT 0
//! blending, a write mask, any of the four factors a SRC1 one) -> `cached_desc.is_dual_source_blending`
//! (5670) -> `compile_arguments->dual_source_blending` (3154), and keeps only RT 0 active and its
//! blend (5672-5679).
//!
//! vkback's shaders are translated once per shader, not per pipeline (the shader store keys them by
//! hash), so the option cannot be given at translation. [`apply`] makes the same change in the
//! pipeline's own copy of the module instead: the output at `Location 1` gets `Location 0, Index 1`.
//! Without it (before 2026-11-29) `SV_Target1` went to an attachment that does not exist and the
//! SRC1 factor read whatever the colour export held: the jar's first glass draw wrote up to 321 into
//! the HDR target (shore-jar, learnings shore-jar.md). The rest of the glass speckles (65504, NaN)
//! came from the shader's own output: discarded lanes missing from its quad average (boxon-vkshader
//! `wqm_kill_branch`, learnings jar.md).

use frame::gfx::RtBlend;

/// SPIR-V opcodes, storage class and decorations (SPIR-V 1.5, 3.7, 3.20, 3.32).
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const STORAGE_OUTPUT: u32 = 3;
const DEC_LOCATION: u32 = 30;
const DEC_INDEX: u32 = 32;

/// D3D12_BLEND_SRC1_COLOR .. D3D12_BLEND_INV_SRC1_ALPHA.
fn src1(b: u32) -> bool {
    (16..=19).contains(&b)
}

/// Whether render target 0's blend is dual-source, as vkd3d-proton's `is_dual_source_blending`
/// (state.c:4184): blending on, some channel written, a SRC1 factor anywhere.
pub fn is_dual_source(b: &RtBlend) -> bool {
    b.blend_enable && b.write_mask != 0 && (src1(b.src) || src1(b.dst) || src1(b.src_alpha) || src1(b.dst_alpha))
}

/// What [`apply`] did to a fragment module.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Applied {
    /// The output moved from `Location 1` to `Location 0, Index 1` (0 or 1).
    pub moved: usize,
    /// Outputs at `Location 2` and up, left as they are (dxil-spirv does not emit them in a
    /// dual-source pipeline; counted by the caller, rule 5).
    pub higher: usize,
}

/// Moves the fragment output at `Location 1` to `Location 0, Index 1`. A module without one is not
/// copied.
pub fn apply(code: &mut std::borrow::Cow<'_, [u32]>) -> Applied {
    let mut outputs = std::collections::HashSet::new();
    let mut locs = vec![];
    let mut at = 5;
    while at < code.len() {
        let (op, len) = (code[at] & 0xffff, (code[at] >> 16) as usize);
        if len == 0 || at + len > code.len() {
            break;
        }
        match op {
            // OpVariable: result type, result id, storage class.
            OP_VARIABLE if len >= 4 && code[at + 3] == STORAGE_OUTPUT => {
                outputs.insert(code[at + 2]);
            }
            // OpDecorate: target, decoration, literal.
            OP_DECORATE if len == 4 && code[at + 2] == DEC_LOCATION => locs.push((at, code[at + 1], code[at + 3])),
            _ => {}
        }
        at += len;
    }
    let mut r = Applied::default();
    let mut moved_at = None;
    for &(at, id, loc) in &locs {
        if !outputs.contains(&id) {
            continue;
        }
        match loc {
            1 => moved_at = Some((at, id)),
            l if l >= 2 => r.higher += 1,
            _ => {}
        }
    }
    if let Some((at, id)) = moved_at {
        let words = code.to_mut();
        words[at + 3] = 0;
        words.splice(at + 4..at + 4, [(4 << 16) | OP_DECORATE, id, DEC_INDEX, 1]);
        r.moved = 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![(operands.len() as u32 + 1) << 16 | op];
        v.extend_from_slice(operands);
        v
    }

    /// The decorations dxil-spirv writes for the glass pixel shader b37565055f2f7d3b (spirv-dis of the
    /// store's module): an input at Location 1, SV_Target at 0, SV_Target_1 at 1.
    #[test]
    fn moves_the_second_target_only() {
        let mut m = vec![0x0723_0203, 0x10500, 0, 100, 0];
        m.extend(inst(OP_DECORATE, &[10, DEC_LOCATION, 1])); // input COLOR
        m.extend(inst(OP_DECORATE, &[20, DEC_LOCATION, 0])); // SV_Target
        m.extend(inst(OP_DECORATE, &[21, DEC_LOCATION, 1])); // SV_Target_1
        m.extend(inst(OP_VARIABLE, &[5, 10, 1])); // Input
        m.extend(inst(OP_VARIABLE, &[6, 20, STORAGE_OUTPUT]));
        m.extend(inst(OP_VARIABLE, &[6, 21, STORAGE_OUTPUT]));
        let mut code = std::borrow::Cow::Borrowed(&m[..]);
        assert_eq!(apply(&mut code), Applied { moved: 1, higher: 0 });
        let mut want = vec![0x0723_0203, 0x10500, 0, 100, 0];
        want.extend(inst(OP_DECORATE, &[10, DEC_LOCATION, 1]));
        want.extend(inst(OP_DECORATE, &[20, DEC_LOCATION, 0]));
        want.extend(inst(OP_DECORATE, &[21, DEC_LOCATION, 0]));
        want.extend(inst(OP_DECORATE, &[21, DEC_INDEX, 1]));
        want.extend(inst(OP_VARIABLE, &[5, 10, 1]));
        want.extend(inst(OP_VARIABLE, &[6, 20, STORAGE_OUTPUT]));
        want.extend(inst(OP_VARIABLE, &[6, 21, STORAGE_OUTPUT]));
        assert_eq!(&*code, &want[..]);
    }

    #[test]
    fn one_target_is_left_alone() {
        let mut m = vec![0x0723_0203, 0x10500, 0, 100, 0];
        m.extend(inst(OP_DECORATE, &[20, DEC_LOCATION, 0]));
        m.extend(inst(OP_VARIABLE, &[6, 20, STORAGE_OUTPUT]));
        let mut code = std::borrow::Cow::Borrowed(&m[..]);
        assert_eq!(apply(&mut code), Applied::default());
        assert!(matches!(code, std::borrow::Cow::Borrowed(_)));
    }

    #[test]
    fn dual_source_as_vkd3d() {
        let b = |src, dst, mask| RtBlend { blend_enable: true, logic_enable: false, src, dst, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, logic_op: 4, write_mask: mask };
        assert!(is_dual_source(&b(2, 16, 15)));
        assert!(!is_dual_source(&b(2, 6, 15)));
        assert!(!is_dual_source(&b(2, 16, 0)));
    }
}

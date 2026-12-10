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

    fn validate_spirv(words: &[u32]) {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let strict = std::env::var("VKB_STRICT").is_ok_and(|v| v == "1");
        let mut child = match Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict => {
                eprintln!("spirv-val not found; skipping (set VKB_STRICT=1 to fail)");
                return;
            }
            Err(e) => panic!("failed to spawn spirv-val: {e}"),
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val --target-env vulkan1.3 rejected module:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn pack_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
    }

    #[test]
    fn apply_fragment_module_passes_spirv_val() {
        // Minimal valid SPIR-V 1.6 / Vulkan 1.3 fragment shader with two color outputs.
        let mut m = vec![0x0723_0203, 0x0001_0600, 0, 20, 0];
        m.extend(inst(17, &[1])); // OpCapability Shader
        m.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
        let mut ep = vec![4, 1]; // Fragment, %main
        ep.extend(pack_str("main"));
        ep.extend([8, 9, 10]); // %in_color, %out0, %out1
        m.extend(inst(15, &ep)); // OpEntryPoint
        m.extend(inst(16, &[1, 7])); // OpExecutionMode %main OriginUpperLeft
        m.extend(inst(OP_DECORATE, &[8, DEC_LOCATION, 1]));
        m.extend(inst(OP_DECORATE, &[9, DEC_LOCATION, 0]));
        m.extend(inst(OP_DECORATE, &[10, DEC_LOCATION, 1]));
        m.extend(inst(19, &[2])); // OpTypeVoid %2
        m.extend(inst(33, &[3, 2])); // OpTypeFunction %3 %2
        m.extend(inst(22, &[4, 32])); // OpTypeFloat %4 32
        m.extend(inst(23, &[5, 4, 4])); // OpTypeVector %5 %4 4
        m.extend(inst(32, &[6, 1, 5])); // OpTypePointer %6 Input %5
        m.extend(inst(32, &[7, STORAGE_OUTPUT, 5])); // OpTypePointer %7 Output %5
        m.extend(inst(OP_VARIABLE, &[6, 8, 1])); // %in_color
        m.extend(inst(OP_VARIABLE, &[7, 9, STORAGE_OUTPUT])); // %out0
        m.extend(inst(OP_VARIABLE, &[7, 10, STORAGE_OUTPUT])); // %out1
        m.extend(inst(54, &[2, 1, 0, 3])); // OpFunction %2 %1 None %3
        m.extend(inst(248, &[11])); // OpLabel %11
        m.extend(inst(61, &[5, 12, 8])); // OpLoad %5 %12 %8
        m.extend(inst(62, &[9, 12])); // OpStore %9 %12
        m.extend(inst(62, &[10, 12])); // OpStore %10 %12
        m.extend(inst(253, &[])); // OpReturn
        m.extend(inst(56, &[])); // OpFunctionEnd

        validate_spirv(&m);
        let mut code = std::borrow::Cow::Borrowed(&m[..]);
        assert_eq!(apply(&mut code), Applied { moved: 1, higher: 0 });
        validate_spirv(&code);
    }
}

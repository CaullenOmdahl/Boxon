//! Raw 16-bit half/integer typed buffer load detection (`halves`): identifies
//! `buffer_load_format_*` sites whose loaded dwords are consumed strictly as
//! unpacked 16-bit bit patterns (`v_cvt_f32_f16`, 16-bit bit-field / shift+mask
//! unpacking, `*_f16`, `v_pack_b32_f16`) rather than driver-converted `f32`
//! values, and tracks root-table descriptors `(slot, dword)` for backend twin
//! rebinding (`R16*_UINT`).

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::native::{NativeProgram, RootType};
use crate::resource::{Resources, Site, Source};

/// Root descriptor-table entry read via a raw 16-bit integer view instead of a
/// float/signed format conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HalfView {
    pub slot: u8,
    pub dword: u32,
}

/// Detected typed-format load sites (`sites`) and unique root-table slots (`views`).
#[derive(Debug, Default)]
pub(crate) struct Halves {
    pub sites: HashSet<Site>,
    pub views: Vec<HalfView>,
}

/// Analyzes `p` for typed `buffer_load_format_*` reads consumed strictly as
/// raw 16-bit half/integer payloads (`bufferLoad.i32` from immutable `R16*_UINT`
/// companion slots at `index + VKBACK_RAW_VIEWS`, `BOXON_HALF_VIEWS=0` opts out).
/// INVARIANT (#207, #143, #162): Enabled by default via immutable companion descriptors;
/// never silently gate off without breaking 16-bit unpacked buffer reads. And `inst_uses`
/// MUST iterate `ir::operand_reads(p, inst)` rather than raw `&inst.reads`, because `ir.rs`
/// appends overwritten VGPRs to `inst.reads` for inactive-EXEC-lane preservation and raw
/// `inst.reads` would falsely disqualify earlier 16-bit unpacked loads on unrelated overwrites.
pub(crate) fn find(p: &Program, native: &NativeProgram, res: &Resources) -> Halves {
    if crate::env_var("BOXON_HALF_VIEWS").is_ok_and(|v| v.trim() == "0") {
        return Halves::default();
    }
    find_unconditional(p, native, res)
}

pub(crate) fn find_unconditional(p: &Program, native: &NativeProgram, res: &Resources) -> Halves {
    // Map each SSA Value to all instructions / phis that read it as an actual operand.
    let mut inst_uses: HashMap<Value, Vec<Site>> = HashMap::new();
    let mut phi_uses: HashMap<Value, Vec<Value>> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for phi in &blk.phis {
            for &arg in &phi.args {
                phi_uses.entry(arg).or_default().push(phi.value);
            }
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            let operands = crate::ir::operand_reads(p, inst);
            for &(r, v) in &inst.reads {
                if matches!(r, Reg::V(_)) && operands.contains(&r) {
                    let list = inst_uses.entry(v).or_default();
                    if list.last() != Some(&(b, i)) {
                        list.push((b, i));
                    }
                }
            }
        }
    }

    let mut sites = HashSet::new();
    let mut views_set = HashSet::new();

    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            let name = inst.name();
            if !name.starts_with("buffer_load_format_") {
                continue;
            }
            let Fields::Buffer {
                format: None,
                data: Some(Operand::Vector { reg, .. }),
                ..
            } = &inst.fields
            else {
                continue;
            };
            let loaded: Vec<Value> = inst
                .writes
                .iter()
                .filter(|&&(r, _)| matches!(r, Reg::V(vr) if vr >= *reg))
                .map(|&(_, w)| w)
                .collect();
            if loaded.is_empty() {
                continue;
            }

            if strictly_raw_16bit_consumers(p, &loaded, &inst_uses, &phi_uses) {
                let site = (b, i);
                sites.insert(site);
                collect_table_views(native, res, site, &mut views_set);
            }
        }
    }

    let mut views: Vec<HalfView> = views_set.into_iter().collect();
    views.sort();
    Halves { sites, views }
}

fn strictly_raw_16bit_consumers(
    p: &Program,
    roots: &[Value],
    inst_uses: &HashMap<Value, Vec<Site>>,
    phi_uses: &HashMap<Value, Vec<Value>>,
) -> bool {
    let mut visited: HashSet<Value> = roots.iter().copied().collect();
    let mut queue: Vec<Value> = roots.to_vec();
    let mut saw_half_unpack = false;

    while let Some(v) = queue.pop() {
        if let Some(phis) = phi_uses.get(&v) {
            for &pv in phis {
                if visited.insert(pv) {
                    queue.push(pv);
                }
            }
        }
        let Some(users) = inst_uses.get(&v) else {
            continue;
        };
        for &(ub, ui) in users {
            let inst = &p.blocks[ub].insts[ui];
            match classify_consumer(p, inst, v) {
                ConsumerKind::Disqualify => return false,
                ConsumerKind::HalfLeaf => saw_half_unpack = true,
                ConsumerKind::RawLeaf => {}
                ConsumerKind::Forward(is_unpack) => {
                    saw_half_unpack |= is_unpack;
                    for &(r, w) in &inst.writes {
                        if matches!(r, Reg::V(_)) && visited.insert(w) {
                            queue.push(w);
                        }
                    }
                }
            }
        }
    }

    saw_half_unpack
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConsumerKind {
    /// Consumes loaded bits as 16-bit half-float / packed half directly.
    HalfLeaf,
    /// Consumes unpacked integer/raw bits safely (integer arithmetic/stores).
    RawLeaf,
    /// Copies/extracts/shifts raw bits onward; bool indicates explicit 16-bit unpack.
    Forward(bool),
    /// Uses value as converted `f32` / export / unrecognized instruction.
    Disqualify,
}

fn classify_consumer(p: &Program, inst: &Inst, target: Value) -> ConsumerKind {
    let name = inst.name();
    // INVARIANT (#207): Check mixed-precision `v_fma_mix*` BEFORE `ends_with("_f16")`:
    // `v_fma_mixlo_f16` / `v_fma_mixhi_f16` read whole `f32` when `(opsel_hi >> k) & 1 == 0`.
    if matches!(name, "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16")
        && let Fields::Valu(v) = &inst.fields
    {
        let operands = crate::ir::operand_reads(p, inst);
        let reads_target = |op: &Operand| -> bool {
            matches!(*op, Operand::Vector { reg, .. }
                if inst.reads.iter().any(|&(r, rv)| rv == target && r == Reg::V(reg) && operands.contains(&r)))
        };
        let whole = v
            .src
            .iter()
            .enumerate()
            .any(|(k, op)| reads_target(op) && (v.opsel_hi >> k) & 1 == 0);
        return if whole {
            ConsumerKind::Disqualify
        } else {
            ConsumerKind::HalfLeaf
        };
    }
    // Explicit 16-bit float / half unpack consumers.
    if name == "v_cvt_f32_f16"
        || name == "v_pack_b32_f16"
        || name.starts_with("v_pk_")
        || name.ends_with("_f16")
        || name.ends_with("_u16")
        || name.ends_with("_i16")
    {
        return ConsumerKind::HalfLeaf;
    }

    if matches!(name, "v_readfirstlane_b32" | "v_readlane_b32") {
        return ConsumerKind::RawLeaf;
    }
    if let Fields::Valu(v) = &inst.fields {
        let operands = crate::ir::operand_reads(p, inst);
        let reads_target = |op: &Operand| -> bool {
            matches!(*op, Operand::Vector { reg, .. }
                if inst.reads.iter().any(|&(r, rv)| rv == target && r == Reg::V(reg) && operands.contains(&r)))
        };
        let sdwa_subword = v.sdwa.is_some_and(|sdwa| {
            v.src
                .iter()
                .take(2)
                .enumerate()
                .any(|(k, op)| sdwa.src_sel[k] <= 5 && reads_target(op))
        });
        if sdwa_subword {
            if matches!(name, "v_cvt_f32_u32" | "v_cvt_f32_i32") {
                return ConsumerKind::HalfLeaf;
            }
            if matches!(
                name,
                "v_mov_b32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
                    | "v_lshlrev_b32"
                    | "v_lshrrev_b32"
                    | "v_ashrrev_i32"
            ) {
                return ConsumerKind::Forward(true);
            }
            if name.ends_with("_u32") || name.ends_with("_i32") {
                return if name.starts_with("v_cmp_") {
                    ConsumerKind::HalfLeaf
                } else {
                    ConsumerKind::Forward(true)
                };
            }
        }
    }
    // Forwarding moves, conditionals, and wave-lane broadcasts/permutes (after SDWA check).
    if matches!(
        name,
        "v_mov_b32"
            | "v_cndmask_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
            | "v_perm_b32"
            | "v_bfi_b32"
            | "v_xor_b32"
    ) {
        if matches!(&inst.fields, Fields::Valu(v) if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0) {
            return ConsumerKind::Disqualify;
        }
        return ConsumerKind::Forward(false);
    }
    if let Fields::Valu(v) = &inst.fields {
        // Check literal/inline-constant 16-bit unpack patterns (`v_and_b32(_, 0xFFFF)`,
        // `v_lshrrev_b32(16, _)`, `v_bfe_u32(_, _, width<=16)`).
        if name == "v_and_b32" {
            let mask16 = v.src.iter().any(|op| {
                const_u32(op).is_some_and(|k| k != 0 && k <= 0xFFFF)
            });
            return ConsumerKind::Forward(mask16);
        }
        if name == "v_lshrrev_b32" || name == "v_ashrrev_i32" {
            let sh16 = v.src.first().is_some_and(|op| const_u32(op) == Some(16));
            return ConsumerKind::Forward(sh16);
        }
        if name == "v_bfe_u32" || name == "v_bfe_i32" {
            let w16 = v.src.get(2).is_some_and(|op| const_u32(op).is_some_and(|w| w > 0 && w <= 16));
            return ConsumerKind::Forward(w16);
        }
        if name == "v_lshlrev_b32" || name == "v_or_b32" {
            return ConsumerKind::Forward(false);
        }
        if name == "v_cvt_f32_u32" || name == "v_cvt_f32_i32" || name.starts_with("v_cvt_f32_ubyte") {
            return ConsumerKind::RawLeaf;
        }
        if name.starts_with("v_cmp_")
            && (name.ends_with("_u32") || name.ends_with("_i32"))
        {
            return ConsumerKind::RawLeaf;
        }
        if name.ends_with("_u32") || name.ends_with("_i32") {
            return ConsumerKind::RawLeaf;
        }
        // Any remaining `*_f32` operation uses driver float conversion directly!
        return ConsumerKind::Disqualify;
    }

    if name.starts_with("ds_write")
        || (name.starts_with("buffer_store_") && !name.starts_with("buffer_store_format_"))
        || name.starts_with("global_store_")
    {
        return ConsumerKind::RawLeaf;
    }

    ConsumerKind::Disqualify
}

fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(k) => crate::resource::inline(k),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

fn collect_table_views(
    native: &NativeProgram,
    res: &Resources,
    site: Site,
    out: &mut HashSet<HalfView>,
) {
    let Some(desc) = res
        .descriptors
        .iter()
        .find(|d| d.site == site && d.role != crate::resource::Role::Sampler)
    else {
        return;
    };
    let mut stack = vec![&desc.source];
    while let Some(src) = stack.pop() {
        match src {
            Source::Loaded { load, first } => {
                if let Some((_, a)) = res.scalar.iter().find(|&&(s, _)| s == *load)
                    && let Some(rp) = native.layout.get(a.param)
                    && rp.root == RootType::Table
                {
                    let dword = (a.offset / 4) + u32::from(*first);
                    out.insert(HalfView {
                        slot: rp.slot,
                        dword,
                    });
                }
            }
            Source::Phi { args, .. }
            | Source::Select { args, .. }
            | Source::Lanes { args, .. } => {
                stack.extend(args.iter());
            }
            Source::LanePhi { args, .. } => {
                stack.extend(args.iter().filter_map(|a| a.as_ref()));
            }
            Source::Built { .. } | Source::Constant(_) | Source::Fetched { .. } => {}
        }
    }
}

#[cfg(test)]
mod tests {
    // reason: the test words spell every hardware instruction field (including zero ones) as `value << shift`.
    #![allow(clippy::identity_op)]
    use super::super::lower::{Parts, lower};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn typed_table_program(body: &[u32]) -> NativeProgram {
        let mut words = vec![
            0xBE82_0380, // s_mov_b32 s2, 0
            0x3D << 26 | 0x02 << 18 | 4 << 6 | 1,
            125 << 25, // s_load_dwordx4 s[4:7], s[2:3], 0 (wrong root? below overwrites properly)
        ];
        // Read descriptor from s0 (user SGPR table pointer):
        words.clear();
        words.extend_from_slice(&[
            0xBE81_0380, // s_mov_b32 s1, 0
            0x3D << 26 | 0x02 << 18 | 4 << 6 | 0,
            125 << 25, // s_load_dwordx4 s[4:7], s[0:1], 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        ]);
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 3,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 3,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 1,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn half_unpack_format_load_detects_half_view_and_emits_integer_buffer_load() {
        // `buffer_load_format_x v1, v0, s[4:7], 0 idxen` followed by `v_cvt_f32_f16 v2, v1`.
        let mubuf0 = (0x38 << 26) | (0 << 18) | (1 << 13);
        let mubuf1 = (128 << 24) | (1 << 16) | (1 << 8);
        let cvt_word = 0x7E00_0000 | (2 << 17) | (0x0B << 9) | 257;

        let native = typed_table_program(&[
            mubuf0,
            mubuf1,
            cvt_word,
            0x0A04_0502, // v_add_f32 v2, v2, v2 (consumer AFTER cvt_f32_f16 stays safe!)
        ]);
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let halves = super::find_unconditional(&p, &native, &res);
        assert_eq!(halves.sites.len(), 1, "half unpack site must be detected");
        assert_eq!(halves.views, vec![super::HalfView { slot: 3, dword: 0 }]);

        let io = io::raise(&p, &native).unwrap();
        let lowered = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        assert!(!lowered.dxil.is_empty());

        if let Some(home) = std::env::var_os("HOME") {
            let probe = std::path::PathBuf::from(home).join(".cache/boxon-vulkan/bin/dxil-probe");
            if probe.is_file() {
                let tmp = std::env::temp_dir().join(format!("boxon-halves-{}", std::process::id()));
                let _ = std::fs::create_dir_all(&tmp);
                let in_dxil = tmp.join("half.dxil");
                let out_spv = tmp.join("half.spv");
                std::fs::write(&in_dxil, &lowered.dxil).unwrap();
                let dwords = lowered
                    .user_data
                    .iter()
                    .map(|u| u.index + 1)
                    .max()
                    .unwrap_or(0)
                    .div_ceil(4)
                    * 4;
                let mut cmd = std::process::Command::new(&probe);
                cmd.args([&in_dxil, &out_spv])
                    .args(["--push-base", "0", "--user-dwords"])
                    .arg(dwords.to_string());
                if !lowered.root_srvs.is_empty() {
                    let roots: Vec<String> = lowered.root_srvs.iter().map(|s| format!("s:{s}")).collect();
                    cmd.arg("--root").arg(roots.join(","));
                }
                let out = cmd.output().unwrap();
                let stdout = String::from_utf8_lossy(&out.stdout);
                let stderr = String::from_utf8_lossy(&out.stderr);
                assert!(
                    out.status.success() && stdout.contains("\"status\":\"ok\""),
                    "dxil-probe failed on half_views bufferLoad.i32: stdout={stdout} stderr={stderr}"
                );
                if let Ok(val) = std::process::Command::new("spirv-val").arg(&out_spv).output() {
                    assert!(
                        val.status.success(),
                        "spirv-val failed: {}",
                        String::from_utf8_lossy(&val.stderr)
                    );
                }
                let _ = std::fs::remove_dir_all(&tmp);
            }
        }
    }

    #[test]
    fn normal_float_format_load_does_not_trigger_half_view() {
        let mubuf0 = (0x38 << 26) | (0 << 18) | (1 << 13);
        let mubuf1 = (128 << 24) | (1 << 16) | (1 << 8);
        let native = typed_table_program(&[
            mubuf0,
            mubuf1,
            0x0A04_0301, // v_add_f32 v2, v1, v1 (direct float use of loaded dword)
        ]);
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let halves = super::find_unconditional(&p, &native, &res);
        assert!(halves.sites.is_empty(), "float format consumer must not become half_view");
        assert!(halves.views.is_empty());
    }

    #[test]
    fn find_enabled_by_default_and_shifts_companion_slot_under_vkback_host() {
        crate::emit::set_vkback_host();
        let mubuf0 = (0x38 << 26) | (0 << 18) | (1 << 13);
        let mubuf1 = (128 << 24) | (1 << 16) | (1 << 8);
        let cvt_word = 0x7E00_0000 | (2 << 17) | (0x0B << 9) | 257;
        // Load raw UAV descriptor at table_offset_dwords = 4 (byte offset 16) into s[8:11],
        // and store v2 so drop_dead keeps the companion-slot bufferLoad.i32 live in SPIR-V.
        let s_load_uav0 = (0x3D << 26) | (0x02 << 18) | (8 << 6) | 0;
        let s_load_uav1 = (125 << 25) | 16;
        let s_wait = 0xBF8C_C07F;
        let store0 = (0x38 << 26) | (0x1C << 18);
        let store1 = (0x80 << 24) | ((8 >> 2) << 16) | (2 << 8);
        let mut native = typed_table_program(&[
            mubuf0,
            mubuf1,
            cvt_word,
            s_load_uav0,
            s_load_uav1,
            s_wait,
            store0,
            store1,
        ]);
        native.used.push(UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 4,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 3,
        });
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let halves = super::find(&p, &native, &res);
        assert_eq!(halves.sites.len(), 1, "half_views must run by default");
        let io = io::raise(&p, &native).unwrap();
        let lowered = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .unwrap();
        assert_eq!(
            lowered.bounded_handles, 2,
            "lowered half_view typed load + raw store must both index companion slots + VKBACK_RAW_VIEWS"
        );
        if let Some(home) = std::env::var_os("HOME") {
            let probe = std::path::PathBuf::from(home).join(".cache/boxon-vulkan/bin/dxil-probe");
            if probe.is_file() {
                let tmp = std::env::temp_dir().join(format!("boxon-halves-companion-{}", std::process::id()));
                let _ = std::fs::create_dir_all(&tmp);
                let in_dxil = tmp.join("half.dxil");
                let out_spv = tmp.join("half.spv");
                std::fs::write(&in_dxil, &lowered.dxil).unwrap();
                let dwords = lowered.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0).div_ceil(4) * 4;
                let mut cmd = std::process::Command::new(&probe);
                cmd.args([&in_dxil, &out_spv])
                    .args(["--push-base", "0", "--user-dwords"])
                    .arg(dwords.to_string());
                if !lowered.root_srvs.is_empty() {
                    let roots: Vec<String> = lowered.root_srvs.iter().map(|s| format!("s:{s}")).collect();
                    cmd.arg("--root").arg(roots.join(","));
                }
                let out = cmd.output().unwrap();
                assert!(out.status.success(), "dxil-probe failed: {}", String::from_utf8_lossy(&out.stderr));
                if let Ok(val) = std::process::Command::new("spirv-val").arg(&out_spv).output() {
                    assert!(
                        val.status.success(),
                        "spirv-val failed: {}",
                        String::from_utf8_lossy(&val.stderr)
                    );
                }
                let spv_bytes = std::fs::read(&out_spv).unwrap();
                assert!(
                    spv_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|c| u32::from_le_bytes(*c) == crate::emit::VKBACK_RAW_VIEWS),
                    "compiled SPIR-V must reference VKBACK_RAW_VIEWS ({})",
                    crate::emit::VKBACK_RAW_VIEWS
                );
                let _ = std::fs::remove_dir_all(&tmp);
            }
        }
    }

    #[test]
    fn later_vgpr_overwrite_under_exec_does_not_disqualify_half_view() {
        // buffer_load_format_x v1, v0, s[4:7], 0 idxen
        // v_and_b32 v2, 0xFFF, v1
        // v_mul_f32 v1, v3, v3  (overwrites v1; ir.reads includes v1 for inactive-EXEC preservation!)
        let mubuf0 = (0x38 << 26) | (0 << 18) | (1 << 13);
        let mubuf1 = (128 << 24) | (1 << 16) | (1 << 8);
        let and_w0 = (0x1B << 25) | (2 << 17) | (1 << 9) | 255;
        let and_lit = 0x0FFF;
        let mul_v1 = (0x08 << 25) | (1 << 17) | (3 << 9) | (256 + 3);
        let native = typed_table_program(&[mubuf0, mubuf1, and_w0, and_lit, mul_v1]);
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let halves = super::find_unconditional(&p, &native, &res);
        assert_eq!(halves.sites.len(), 1, "EXEC-preservation overwrite of v1 must not disqualify half unpack");
        assert_eq!(halves.views, vec![super::HalfView { slot: 3, dword: 0 }]);
    }

    #[test]
    fn fma_mix_opsel_hi_classifies_half_vs_whole_float() {
        // v_fma_mix_f32 v2, v1, 0.5, 0.0: opsel_hi bit 0 set -> src0 is f16 (HalfLeaf), cleared -> f32 (Disqualify)
        let mubuf0 = (0x38 << 26) | (0 << 18) | (1 << 13);
        let mubuf1 = (128 << 24) | (1 << 16) | (1 << 8);
        let fma_w0 = (0x33 << 26) | (0x20 << 16) | 2;
        // src0=v1 (257), src1=0.5 (240), src2=0 (128)
        let fma_w1_half = (128 << 18) | (240 << 9) | 257 | (1 << 27);
        let fma_w1_f32 = (128 << 18) | (240 << 9) | 257;

        let native_half = typed_table_program(&[mubuf0, mubuf1, fma_w0, fma_w1_half]);
        let p = ir::build(&native_half.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native_half.layout, native_half.stage, Some(&st)).unwrap();
        assert_eq!(
            super::find_unconditional(&p, &native_half, &res).sites.len(),
            1,
            "v_fma_mix_f32 with opsel_hi bit set on loaded source must stay half_view"
        );

        let native_f32 = typed_table_program(&[mubuf0, mubuf1, fma_w0, fma_w1_f32]);
        let p = ir::build(&native_f32.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native_f32.layout, native_f32.stage, Some(&st)).unwrap();
        assert!(
            super::find_unconditional(&p, &native_f32, &res).sites.is_empty(),
            "v_fma_mix_f32 with opsel_hi cleared (f32 source) must disqualify"
        );
    }

    #[test]
    fn readfirstlane_and_sdwa_subword_unpack_stay_half_view() {
        // buffer_load_format_x v1, v0, s[4:7], 0 idxen
        // v_readfirstlane_b32 s0, v1
        // v_add_nc_u32_sdwa v2, v1, v3 dst_sel:DWORD src0_sel:WORD_1 src1_sel:DWORD
        let mubuf0 = (0x38 << 26) | (0 << 18) | (1 << 13);
        let mubuf1 = (128 << 24) | (1 << 16) | (1 << 8);
        let rfl = 0x7E00_0000 | (0 << 17) | (0x02 << 9) | 257;
        let sdwa_w0 = (0x25 << 25) | (2 << 17) | (3 << 9) | 0xF9;
        let sdwa_w1 = (6 << 24) | (5 << 16) | (6 << 8) | 1;
        let native = typed_table_program(&[mubuf0, mubuf1, rfl, sdwa_w0, sdwa_w1]);
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let halves = super::find_unconditional(&p, &native, &res);
        assert_eq!(halves.sites.len(), 1, "readfirstlane + SDWA subword unpack must qualify as half_view");
    }
}

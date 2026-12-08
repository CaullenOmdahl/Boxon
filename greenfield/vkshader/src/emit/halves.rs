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
/// raw 16-bit half/integer payloads. Opt-in via `BOXON_HALF_VIEWS=1` until
/// immutable companion descriptor slots replace in-place slot rebinding (#160, #162).
pub(crate) fn find(p: &Program, native: &NativeProgram, res: &Resources) -> Halves {
    if !std::env::var("BOXON_HALF_VIEWS").is_ok_and(|v| v.trim() == "1") {
        return Halves::default();
    }
    find_unconditional(p, native, res)
}

pub(crate) fn find_unconditional(p: &Program, native: &NativeProgram, res: &Resources) -> Halves {
    // Map each SSA Value to all instructions / phis that read it.
    let mut inst_uses: HashMap<Value, Vec<Site>> = HashMap::new();
    let mut phi_uses: HashMap<Value, Vec<Value>> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for phi in &blk.phis {
            for &arg in &phi.args {
                phi_uses.entry(arg).or_default().push(phi.value);
            }
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(r, v) in &inst.reads {
                if matches!(r, Reg::V(_)) {
                    inst_uses.entry(v).or_default().push((b, i));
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
            match classify_consumer(inst, v) {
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

fn classify_consumer(inst: &Inst, target: Value) -> ConsumerKind {
    let name = inst.name();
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

    // Forwarding moves and bitfield unpacking ops.
    if name == "v_mov_b32" {
        return ConsumerKind::Forward(false);
    }
    if name == "v_cndmask_b32" {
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
        let _ = target;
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
                let out = std::process::Command::new(&probe)
                    .args([&in_dxil, &out_spv])
                    .args(["--push-base", "0", "--user-dwords"])
                    .arg(dwords.to_string())
                    .output()
                    .unwrap();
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
}

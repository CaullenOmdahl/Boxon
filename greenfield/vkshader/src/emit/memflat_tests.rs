//! Loads of title memory by address that share one view over the title window
//! (`lower/memory_flat.rs`): synthetic compute programs whose address comes from root constants
//! (title memory as the address stands, `resource::MEMORY`). (No title window here: these check the
//! lowering, not the bytes; the bytes' equality is argued at `memory_loads`.)

use super::lower;
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{gfx10, io, ir, resource, structure};

/// `global_load_dword*` (`n` dwords) `v[dst..]`, `v[addr:addr+1]`, off, `offset`.
fn load(n: u8, dst: u8, addr: u8, offset: i16) -> [u32; 2] {
    let op = match n {
        1 => 12,
        2 => 13,
        3 => 15,
        _ => 14,
    };
    [0xDC00_8000 | op << 18 | (offset as u32 & 0xFFF), u32::from(dst) << 24 | 0x7D << 16 | u32::from(addr)]
}

/// `global_store_dword v[addr:addr+1], v<data>, off`.
fn store(addr: u8, data: u8) -> [u32; 2] {
    [0xDC70_8000, 0x7D << 16 | u32::from(data) << 8 | u32::from(addr)]
}

/// The program: the address in v[1:2] from root constants s0, s1; `body`; v[3:6] stored to the
/// table's UAV at 16 bytes a thread.
fn program(body: &[u32]) -> Vec<u32> {
    let mut w = vec![
        0x7E02_0200, // v_mov_b32 v1, s0
        0x7E04_0201, // v_mov_b32 v2, s1
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
    ];
    w.extend_from_slice(body);
    w.extend([
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0
        0xE078_1000,
        0x8003_0315, // buffer_store_dwordx4 v[3:6], v21, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    w
}

fn native(words: &[u32]) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// Lowers `body` in [`program`].
fn lowered(body: &[u32]) -> lower::Lowered {
    let native = native(&program(body));
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    l.expect("lower")
}

/// A node's fields: `global_load_dword v3, v[1:2], off offset:16`, `... v4 ... offset:20`,
/// `global_load_dwordx2 v[5:6] ... offset:24`, as f22a76fc reads them.
fn node() -> Vec<u32> {
    [load(1, 3, 1, 16), load(1, 4, 1, 20), load(2, 5, 1, 24)].concat()
}

#[test]
fn encodings_are_what_they_say() {
    let mut words = node();
    words.extend(store(1, 3));
    words.push(0xBF81_0000); // s_endpgm
    let text: Vec<String> = gfx10::decode(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
        .unwrap()
        .iter()
        .map(|i| i.text(false))
        .collect();
    assert!(text[0].starts_with("global_load_dword v3, v[1:2], off"), "{text:?}");
    assert!(text[1].starts_with("global_load_dword v4, v[1:2], off"), "{text:?}");
    assert!(text[2].starts_with("global_load_dwordx2 v[5:6], v[1:2], off"), "{text:?}");
    assert!(text[3].starts_with("global_store_dword v[1:2], v3, off"), "{text:?}");
}

#[test]
fn a_run_shares_its_first_loads_view() {
    let on = lowered(&node());
    // One anchor view covers the whole 16-byte run inside FLAT_VIEW_TAIL (64 KiB).
    assert_eq!(on.memory_shared, 2);
    assert_eq!(on.memory_lookups, 1);
    // Every view through the read-only binding: the program does not store by address.
    assert_eq!(on.memory_read_handles, 1);
}

#[test]
fn descending_offset_run_anchors_at_min_offset_with_single_lookup() {
    let body = [load(2, 5, 1, 24), load(1, 4, 1, 20), load(1, 3, 1, 16)].concat();
    let on = lowered(&body);
    assert_eq!(on.memory_shared, 2);
    assert_eq!(on.memory_lookups, 1);
    assert_eq!(on.memory_read_handles, 1);
}

#[test]
fn a_load_that_writes_the_address_ends_the_run() {
    // The second load writes v1: the third reads another address.
    let body = [load(1, 3, 1, 16), load(1, 1, 1, 20), load(2, 5, 1, 24)].concat();
    let on = lowered(&body);
    assert_eq!(on.memory_shared, 1);
    // Another instruction between two loads ends the run too.
    let mut body = load(1, 3, 1, 16).to_vec();
    body.push(0x7E08_0280); // v_mov_b32 v4, 0
    body.extend(load(2, 5, 1, 24));
    assert_eq!(lowered(&body).memory_shared, 0);
}

#[test]
fn a_program_that_stores_by_address_reads_through_the_writable_views() {
    let mut body = node();
    body.extend(store(1, 3));
    let on = lowered(&body);
    assert_eq!(on.memory_shared, 2);
    assert_eq!(on.memory_read_handles, 0);
}

#[test]
fn a_wide_scalar_load_shares_one_view() {
    // s_load_dwordx8 s[16:23], s[0:1], 0x0 (title memory at the root constants' address)
    let body = [
        0xF40C_0400,
        0xFA00_0000,
        0x7E06_0210, // v_mov_b32 v3, s16
        0x7E08_0214, // v_mov_b32 v4, s20
        0x7E0A_0217, // v_mov_b32 v5, s23
        0x7E0C_0211, // v_mov_b32 v6, s17
    ];
    let on = lowered(&body);
    assert_eq!((on.memory_lookups, on.memory_shared), (1, 1));
}

// --- `BOXON_SHADER_OPT` bit `opt::SLICE` (#228): one view handle for a wave that is in one slice.

use super::bitcode::opt;

/// Runs `f` with `BOXON_SHADER_OPT` = `passes` on this thread.
fn with_passes<R>(passes: u32, f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            super::SHADER_OPT_HERE.with(|c| c.set(None));
        }
    }
    let _reset = Reset;
    super::SHADER_OPT_HERE.with(|c| c.set(Some(passes)));
    f()
}

/// `body` lowered with the clean-up passes `passes`.
fn lowered_with(passes: u32, body: &[u32]) -> lower::Lowered {
    with_passes(passes, || lowered(body))
}

/// The SPIR-V text dxil-spirv makes of `l` (`~/.cache/boxon-vulkan/bin/dxil-probe`), after
/// `spirv-val --target-env vulkan1.3` says it is valid; `None` where a tool is missing.
fn validated_spirv(l: &lower::Lowered, tag: &str) -> Option<String> {
    let probe = std::path::PathBuf::from(std::env::var_os("HOME")?).join(".cache/boxon-vulkan/bin/dxil-probe");
    let tool = |name: &str| std::process::Command::new(name).arg("--version").output().is_ok();
    if !probe.is_file() || !tool("spirv-val") || !tool("spirv-dis") {
        return None;
    }
    let tmp = std::env::temp_dir().join(format!("boxon-slice-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let (dxil, spv) = (tmp.join("test.dxil"), tmp.join("test.spv"));
    std::fs::write(&dxil, &l.dxil).unwrap();
    let dwords = l.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0).div_ceil(4) * 4;
    let out = std::process::Command::new(&probe)
        .args([&dxil, &spv])
        .args(["--push-base", "0", "--user-dwords"])
        .arg(dwords.to_string())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success() && said.contains("\"status\":\"ok\""), "dxil-probe on {tag}: {said}");
    let val = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&spv).output().unwrap();
    assert!(val.status.success(), "spirv-val on {tag}: {}", String::from_utf8_lossy(&val.stderr));
    let text = std::process::Command::new("spirv-dis").arg("--no-header").arg(&spv).output().unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
    Some(String::from_utf8_lossy(&text.stdout).into_owned())
}

/// `(access chains into the descriptor array, of them non-uniform)` of `spirv`'s text.
fn descriptor_chains(spirv: &str) -> (usize, usize) {
    let marked: std::collections::HashSet<&str> = spirv
        .lines()
        .filter_map(|l| l.trim().strip_prefix("OpDecorate ")?.strip_suffix(" NonUniform"))
        .collect();
    let chains: Vec<&str> = spirv
        .lines()
        .filter(|l| l.contains("= OpAccessChain %_ptr_StorageBuffer_SSBO"))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    (chains.len(), chains.iter().filter(|c| marked.contains(**c)).count())
}

#[test]
fn the_slice_bit_is_not_in_the_default_passes() {
    assert_eq!(opt::DEFAULT & opt::SLICE, 0);
    assert_ne!(opt::ALL & opt::SLICE, 0);
    let l = with_passes(opt::DEFAULT, || lowered(&node()));
    assert_eq!(l.uniform_slice_lookups, 0);
}

#[test]
fn a_lookup_asks_the_wave_for_one_slice_and_keeps_the_per_lane_arm() {
    let on = lowered_with(opt::DEFAULT | opt::SLICE, &node());
    // One lookup for the run of three loads: one diamond of the two arms.
    assert_eq!((on.memory_lookups, on.uniform_slice_lookups), (1, 1));
    // The per-lane arm is the only non-uniform handle: the other arm's has no flag.
    assert_eq!(on.nonuniform_handles, 1);
    let ops = |name: &str| on.op_names.iter().filter(|n| *n == name).count();
    assert_eq!(ops("waveReadLaneFirst.i32"), 1);
    assert_eq!(ops("waveAllTrue"), 1);
    assert!(on.wave_ops);
    // Both arms read the whole run: three loads each.
    assert_eq!(ops("rawBufferLoad.f32"), 6);
}

#[test]
fn without_the_bit_a_lookup_is_the_per_lane_handle_alone() {
    let off = lowered_with(opt::DEFAULT, &node());
    assert_eq!((off.memory_lookups, off.uniform_slice_lookups), (1, 0));
    assert_eq!(off.nonuniform_handles, 1);
    assert!(!off.op_names.iter().any(|n| n == "waveAllTrue" || n == "waveReadLaneFirst.i32"));
    assert_eq!(off.op_names.iter().filter(|n| *n == "rawBufferLoad.f32").count(), 3);
    // The same program with the bit on is another module.
    let on = lowered_with(opt::DEFAULT | opt::SLICE, &node());
    assert_ne!(on.dxil, off.dxil);
    // And the default is what an unset switch gives: nothing else moved.
    assert_eq!(lowered_with(opt::DEFAULT, &node()).dxil, off.dxil);
}

#[test]
fn only_a_load_is_asked_of_the_wave() {
    // A store by address keeps its per-lane handle: no vote, no second arm.
    let mut body = node();
    body.extend(store(1, 3));
    let on = lowered_with(opt::DEFAULT | opt::SLICE, &body);
    assert_eq!(on.memory_lookups, 2);
    assert_eq!(on.uniform_slice_lookups, 1);
    assert_eq!(on.nonuniform_handles, 2);
}

#[test]
fn the_uniform_arm_has_no_non_uniform_index_in_spirv() {
    // `spirv-val` accepts both modules, dxil-spirv keeps the arms apart (no phi of handles: it
    // aborts on one), and the one added chain into the descriptor array, the uniform arm's,
    // carries no `NonUniform`.
    let off = lowered_with(opt::DEFAULT, &node());
    let on = lowered_with(opt::DEFAULT | opt::SLICE, &node());
    let (Some(off), Some(on)) = (validated_spirv(&off, "off"), validated_spirv(&on, "on")) else {
        return;
    };
    let ((off_all, off_marked), (on_all, on_marked)) = (descriptor_chains(&off), descriptor_chains(&on));
    assert_eq!(on_all, off_all + 1, "one more chain: the uniform arm's");
    assert_eq!(on_marked, off_marked, "no chain became or stayed non-uniform for it");
    assert!(on.contains("OpGroupNonUniformAll "), "the vote");
    assert!(on.contains("OpGroupNonUniformBroadcastFirst "), "the first lane's slice");
}

#[test]
fn a_load_under_a_lane_guard_lets_idle_lanes_agree() {
    // exec narrowed by `v_cmp_lt_u32 vcc, v0, v1` + `s_and_b32 exec, exec, vcc`: the lanes
    // that do not run say yes to the vote.
    let mut body = vec![0x7D82_0300, 0x877E_6A7E]; // v_cmp_lt_u32 vcc_lo, v0, v1; s_and_b32 exec_lo, exec_lo, vcc_lo
    body.extend(node());
    body.push(0xBEFE_03C1); // s_mov_b32 exec_lo, -1
    let on = lowered_with(opt::DEFAULT | opt::SLICE, &body);
    assert_eq!(on.uniform_slice_lookups, 1);
    if let Some(text) = validated_spirv(&on, "guard") {
        assert!(text.contains("OpGroupNonUniformAll "));
    }
}

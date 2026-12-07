//! DXIL 1.5 inline ray-query emission (`dx.op.allocateRayQuery` / `dx.op.rayQuery_*`),
//! guarded by finite-ray checks (`is_finite_f32`, non-zero direction, `0 <= t_min <= t_max`) and a
//! hard [`bvh::RAY_PROCEED_LIMIT`] iteration cap with `dx.op.rayQuery_Abort` to prevent GPU TDRs.

#![allow(dead_code)] // Entry points are tested in-crate ahead of live ray-traced capture cutover.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::Shader;
use crate::bvh;

/// DXIL 1.5 RayQuery opcodes (Microsoft DirectX Shader Compiler `DxilConstants.h`).
pub(crate) const OP_ALLOCATE_RAY_QUERY: u32 = 178;
pub(crate) const OP_RAY_QUERY_TRACE_RAY_INLINE: u32 = 179;
pub(crate) const OP_RAY_QUERY_PROCEED: u32 = 180;
pub(crate) const OP_RAY_QUERY_ABORT: u32 = 181;
pub(crate) const OP_RAY_QUERY_COMMITTED_STATUS: u32 = 183;
pub(crate) const OP_RAY_QUERY_COMMITTED_RAY_T: u32 = 190;
pub(crate) const OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 200;

/// Committed hit values produced by `emit_inline_ray_query`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayQueryResult {
    pub status: V,
    pub t: V,
    pub bary_u: V,
    pub bary_v: V,
}

fn is_finite_f32(s: &mut Shader, block: usize, x: V) -> V {
    let bits = s.m.cast(block, Cast::Bitcast, x, s.t.i32);
    let exp_mask = s.m.i32(0x7f80_0000);
    let exp = s.m.bin(block, Bin::And, bits, exp_mask);
    s.m.cmp(block, pred::NE, exp, exp_mask)
}

fn emit_finite_ray_guard(
    s: &mut Shader,
    block: usize,
    origin: [V; 3],
    t_min: V,
    direction: [V; 3],
    t_max: V,
) -> V {
    let mut ok = is_finite_f32(s, block, t_min);
    let fmax = is_finite_f32(s, block, t_max);
    ok = s.m.bin(block, Bin::And, ok, fmax);
    for c in origin.into_iter().chain(direction) {
        let fc = is_finite_f32(s, block, c);
        ok = s.m.bin(block, Bin::And, ok, fc);
    }

    let zero_f = s.m.f32(0);
    let mut non_zero_dir = s.m.bool(false);
    for d in direction {
        let nz = s.m.cmp(block, pred::UNE, d, zero_f);
        non_zero_dir = s.m.bin(block, Bin::Or, non_zero_dir, nz);
    }
    ok = s.m.bin(block, Bin::And, ok, non_zero_dir);

    let min_ok = s.m.cmp(block, pred::OGE, t_min, zero_f);
    let range_ok = s.m.cmp(block, pred::OGE, t_max, t_min);
    let bounds_ok = s.m.bin(block, Bin::And, min_ok, range_ok);
    s.m.bin(block, Bin::And, ok, bounds_ok)
}

/// DXIL `ResourceKind::RTAccelerationStructure` (`16`, matching `probe.cpp` `KIND[16] = "rtas"`).
pub(crate) const RESOURCE_KIND_RTAS: u32 = 16;

/// Creates an SM 6.6 `ResourceDescriptorHeap[]` handle annotated as `RTAccelerationStructure`
/// (`set = 0, binding = 7` in `vkback` / `dxil-probe`).
pub(crate) fn emit_heap_tlas_handle(s: &mut Shader, block: usize, slot_index: V) -> V {
    s.heap_handle(block, slot_index, false, false, (RESOURCE_KIND_RTAS, 0))
}

/// Emits a bounded, NaN-guarded DXIL 1.5 inline `RayQuery` sequence into `s`, returning the
/// continuation basic block index and committed hit phis (`RayQueryResult`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_inline_ray_query(
    s: &mut Shader,
    block: usize,
    tlas_handle: V,
    ray_flags: V,
    instance_mask: V,
    origin: [V; 3],
    t_min: V,
    direction: [V; 3],
    t_max: V,
) -> (usize, RayQueryResult) {
    let entry_ok = emit_finite_ray_guard(s, block, origin, t_min, direction, t_max);
    let trace_bb = s.m.new_block();
    let loop_hdr = s.m.new_block();
    let loop_check = s.m.new_block();
    let loop_cont = s.m.new_block();
    let abort_bb = s.m.new_block();
    let read_bb = s.m.new_block();
    let merge_bb = s.m.new_block();

    s.m.terminate(block, Term::CondBr(entry_ok, trace_bb, merge_bb));

    // trace_bb: allocate query + start inline traversal
    let rq_handle = s.op(
        trace_bb,
        "allocateRayQuery",
        Attr::NoUnwind,
        s.t.i32,
        OP_ALLOCATE_RAY_QUERY,
        &[ray_flags],
    );
    s.op(
        trace_bb,
        "rayQuery_TraceRayInline",
        Attr::NoUnwind,
        s.t.void,
        OP_RAY_QUERY_TRACE_RAY_INLINE,
        &[
            rq_handle,
            tlas_handle,
            ray_flags,
            instance_mask,
            origin[0],
            origin[1],
            origin[2],
            t_min,
            direction[0],
            direction[1],
            direction[2],
            t_max,
        ],
    );
    s.m.terminate(trace_bb, Term::Br(loop_hdr));

    // loop_hdr: phi step counter capped at bvh::RAY_PROCEED_LIMIT
    let count_phi = s.m.phi(loop_hdr, s.t.i32);
    let proceed = s.op(
        loop_hdr,
        "rayQuery_Proceed.i1",
        Attr::NoUnwind,
        s.t.i1,
        OP_RAY_QUERY_PROCEED,
        &[rq_handle],
    );
    s.m.terminate(loop_hdr, Term::CondBr(proceed, loop_check, read_bb));

    let limit = s.m.i32(bvh::RAY_PROCEED_LIMIT);
    let under_limit = s.m.cmp(loop_check, pred::IULT, count_phi, limit);
    s.m.terminate(loop_check, Term::CondBr(under_limit, loop_cont, abort_bb));

    let one = s.m.i32(1);
    let next_count = s.m.bin(loop_cont, Bin::Add, count_phi, one);
    s.m.terminate(loop_cont, Term::Br(loop_hdr));
    let zero_i = s.m.i32(0);
    s.m.set_phi(count_phi, vec![(zero_i, trace_bb), (next_count, loop_cont)]);

    // abort_bb: terminate degenerate / over-limit traversal cleanly
    s.op(
        abort_bb,
        "rayQuery_Abort",
        Attr::NoUnwind,
        s.t.void,
        OP_RAY_QUERY_ABORT,
        &[rq_handle],
    );
    s.m.terminate(abort_bb, Term::Br(read_bb));

    // read_bb: collect committed status, hit distance, and triangle barycentrics
    let status = s.op(
        read_bb,
        "rayQuery_CommittedStatus",
        Attr::ReadOnly,
        s.t.i32,
        OP_RAY_QUERY_COMMITTED_STATUS,
        &[rq_handle],
    );
    let hit_t = s.op(
        read_bb,
        "rayQuery_CommittedRayT.f32",
        Attr::ReadOnly,
        s.t.f32,
        OP_RAY_QUERY_COMMITTED_RAY_T,
        &[rq_handle],
    );
    let b0 = s.m.i8(0);
    let b1 = s.m.i8(1);
    let bary_u = s.op(
        read_bb,
        "rayQuery_CommittedTriangleBarycentrics.f32",
        Attr::ReadOnly,
        s.t.f32,
        OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS,
        &[rq_handle, b0],
    );
    let bary_v = s.op(
        read_bb,
        "rayQuery_CommittedTriangleBarycentrics.f32",
        Attr::ReadOnly,
        s.t.f32,
        OP_RAY_QUERY_COMMITTED_TRIANGLE_BARYCENTRICS,
        &[rq_handle, b1],
    );
    s.m.terminate(read_bb, Term::Br(merge_bb));

    // merge_bb: join finite-ray traversal outcome with non-finite miss fallback
    let zero_f = s.m.f32(0);
    let out_status = s.m.phi(merge_bb, s.t.i32);
    let out_t = s.m.phi(merge_bb, s.t.f32);
    let out_u = s.m.phi(merge_bb, s.t.f32);
    let out_v = s.m.phi(merge_bb, s.t.f32);
    s.m.set_phi(out_status, vec![(zero_i, block), (status, read_bb)]);
    s.m.set_phi(out_t, vec![(t_max, block), (hit_t, read_bb)]);
    s.m.set_phi(out_u, vec![(zero_f, block), (bary_u, read_bb)]);
    s.m.set_phi(out_v, vec![(zero_f, block), (bary_v, read_bb)]);

    (
        merge_bb,
        RayQueryResult {
            status: out_status,
            t: out_t,
            bary_u: out_u,
            bary_v: out_v,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_guarded_inline_ray_query_with_proceed_cap_and_abort() {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let bind = [s.m.i32(0), s.m.i32(0), s.m.i32(0), s.m.i8(0)];
        let bind_v = s.m.aggregate(s.t.bind, &bind);
        let c0 = s.m.i32(0);
        let b_false = s.m.bool(false);
        let tlas_handle = s.op(
            entry,
            "createHandleFromBinding",
            Attr::ReadNone,
            s.t.handle,
            217,
            &[bind_v, c0, b_false],
        );
        let origin = [s.m.f32(0), s.m.f32(0), s.m.f32(0)];
        let direction = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0f32.to_bits())];
        let t_min = s.m.f32(0);
        let t_max = s.m.f32(100.0f32.to_bits());
        let mask = s.m.i32(0xff);
        let (done_bb, res) = emit_inline_ray_query(
            &mut s,
            entry,
            tlas_handle,
            c0,
            mask,
            origin,
            t_min,
            direction,
            t_max,
        );
        // Keep phi results referenced so dead-code pruning retains the ray-query outputs.
        let cast_t = s.m.cast(done_bb, Cast::FpToUi, res.t, s.t.i32);
        let _keep = s.m.bin(done_bb, Bin::Add, res.status, cast_t);
        s.m.terminate(done_bb, Term::Ret);

        let bitcode = s.m.write();
        assert!(bitcode.starts_with(b"BC\xC0\xDE"));

        let void_fn_ty = s.m.func_ty(s.t.void, vec![]);
        let V::Func(sentinel_idx) = s.m.function("__test_sentinel", void_fn_ty, None, false) else {
            unreachable!()
        };
        for expected in [
            "dx.op.allocateRayQuery",
            "dx.op.rayQuery_TraceRayInline",
            "dx.op.rayQuery_Proceed.i1",
            "dx.op.rayQuery_Abort",
            "dx.op.rayQuery_CommittedStatus",
            "dx.op.rayQuery_CommittedRayT.f32",
            "dx.op.rayQuery_CommittedTriangleBarycentrics.f32",
        ] {
            let re_id = s.m.function(expected, void_fn_ty, None, false);
            assert!(
                matches!(re_id, V::Func(idx) if idx > 0 && idx < sentinel_idx),
                "expected {expected} to be pre-registered before sentinel"
            );
        }
    }

    #[test]
    fn compiles_inline_ray_query_to_spirv_via_dxil_probe() {
        let home = std::env::var("HOME").unwrap_or_default();
        let probe = std::path::PathBuf::from(home).join(".cache/boxon-vulkan/bin/dxil-probe");
        if !probe.is_file() {
            return;
        }
        let mut s = Shader::new(false);
        s.threads = Some([8, 8, 1]);
        let entry = s.entry;
        let zero = s.m.i32(0);
        let one = s.m.i32(1);
        let tlas_handle = emit_heap_tlas_handle(&mut s, entry, zero);
        let origin = [s.m.f32(0), s.m.f32(0), s.m.f32(0)];
        let direction = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0f32.to_bits())];
        let t_min = s.m.f32(0);
        let t_max = s.m.f32(100.0f32.to_bits());
        let mask = s.m.i32(0xff);
        let (done_bb, res) = emit_inline_ray_query(
            &mut s,
            entry,
            tlas_handle,
            zero,
            mask,
            origin,
            t_min,
            direction,
            t_max,
        );
        let uav = s.heap_handle(done_bb, one, false, false, (10 | 0x1000, 0x409));
        let status_f = s.m.cast(done_bb, Cast::UiToFp, res.status, s.t.f32);
        let mask_f = s.m.i8(0xF);
        s.op(
            done_bb,
            "bufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            69,
            &[uav, zero, zero, status_f, res.t, res.bary_u, res.bary_v, mask_f],
        );
        s.m.terminate(done_bb, Term::Ret);

        let dxbc = s.finish();
        let dir = std::env::temp_dir().join(format!("boxon-rq-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let in_dxil = dir.join("rq.dxil");
        let out_spv = dir.join("rq.spv");
        std::fs::write(&in_dxil, &dxbc).unwrap();

        let out = std::process::Command::new(&probe)
            .arg(&in_dxil)
            .arg(&out_spv)
            .output()
            .expect("run dxil-probe");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "dxil-probe failed: stdout={stdout} stderr={stderr}");
        assert!(stdout.contains("\"status\":\"ok\""), "dxil-probe convert failed: {stdout}");
        assert!(stdout.contains("\"srv:rtas:heap\":1"), "expected RTAS heap binding in {stdout}");

        if let Ok(dis) = std::process::Command::new("spirv-dis").arg("--no-header").arg(&out_spv).output() {
            if dis.status.success() {
                let spv_txt = String::from_utf8_lossy(&dis.stdout);
                assert!(spv_txt.contains("OpRayQueryInitializeKHR"), "missing OpRayQueryInitializeKHR in SPIR-V");
                assert!(spv_txt.contains("OpRayQueryProceedKHR"), "missing OpRayQueryProceedKHR in SPIR-V");
                assert!(spv_txt.contains("Binding 7"), "missing Binding 7 (AS_BINDING) in SPIR-V");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

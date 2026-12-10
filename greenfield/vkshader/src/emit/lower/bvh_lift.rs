//! Inline hardware ray-query BVH loop lifting (`lift_bvh_loop`) and per-instruction RDNA2 dispatch
//! (`inst`, `exported_out`, `has_done_export`) for [`super::Lower`].
//!
//! Ownership & Threading: Pure single-shader IR-to-DXIL emission methods on `&mut Lower<'a>`,
//! invoked per translation job with no shared mutable global state.

use super::*;
use crate::emit::rayquery;

impl<'a> Lower<'a> {
    pub(super) fn lift_bvh_loop(&mut self, lifted: &rayquery::LiftedLoop) -> Result<(), Why> {
        use rayquery::{
            LiftedOut, emit_heap_tlas_guard, emit_heap_tlas_handle, emit_inline_ray_query_guarded,
        };
        let slot = self.heap_index(lifted.tlas_load_site, 0, false)?;
        let tlas_guard = emit_heap_tlas_guard(&mut self.s, self.cur, slot);
        let tlas_handle = emit_heap_tlas_handle(&mut self.s, self.cur, slot);
        let orig_i = [
            self.i32_of(lifted.origin[0])?,
            self.i32_of(lifted.origin[1])?,
            self.i32_of(lifted.origin[2])?,
        ];
        let dir_i = [
            self.i32_of(lifted.direction[0])?,
            self.i32_of(lifted.direction[1])?,
            self.i32_of(lifted.direction[2])?,
        ];
        let tmax_i = self.i32_of(lifted.t_max)?;
        let origin = [
            self.as_float(orig_i[0]),
            self.as_float(orig_i[1]),
            self.as_float(orig_i[2]),
        ];
        let direction = [
            self.as_float(dir_i[0]),
            self.as_float(dir_i[1]),
            self.as_float(dir_i[2]),
        ];
        let t_min = self.s.m.f32(0);
        let t_max = self.as_float(tmax_i);
        let ray_flags = self.s.m.i32(lifted.ray_flags);
        let instance_mask = self.s.m.i32(0xff);
        let (merge_bb, rq) = emit_inline_ray_query_guarded(
            &mut self.s,
            self.cur,
            tlas_handle,
            Some(tlas_guard),
            ray_flags,
            instance_mask,
            origin,
            t_min,
            direction,
            t_max,
        );
        self.cur = merge_bb;
        for &(ir_val, kind) in &lifted.outputs {
            let val = match kind {
                LiftedOut::Status => Val::I32(rq.status),
                LiftedOut::HitT => Val::I32(self.as_int(rq.t)),
                LiftedOut::BaryU => Val::I32(self.as_int(rq.bary_u)),
                LiftedOut::BaryV => Val::I32(self.as_int(rq.bary_v)),
                LiftedOut::Zero => Val::I32(self.s.m.i32(0)),
                LiftedOut::PassThrough(ext_v) => self.get(ext_v)?,
            };
            self.vals.insert(ir_val, val);
        }
        self.tail[lifted.header] = Some(merge_bb);
        self.tail[lifted.exit_pred] = Some(merge_bb);
        let next_bb = self.block[lifted.next_ir].expect("reachable");
        self.enter_loop(lifted.header, lifted.next_ir, merge_bb);
        self.s.m.terminate(merge_bb, Term::Br(next_bb));
        Ok(())
    }

    pub(super) fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    pub(super) fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    pub(super) fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        self.local_ok = name.starts_with("s_bcnt1_i32_")
            || name.starts_with("s_ff1_i32_")
            || name.starts_with("v_mbcnt_");
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                name.starts_with("s_bcnt1_i32_")
                    || name.starts_with("s_ff1_i32_")
                    || name.starts_with("v_mbcnt_")
                    || matches!(
                        name,
                        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
                    )
            }
            MaskData::None => self.uniform_test(inst),
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
            || name.contains("store")
            || name.contains("atomic")
            || name == "s_barrier"
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        if self.split_lds
            && matches!(inst.fields, Fields::Ds { .. })
            && !(name.starts_with("ds_swizzle") || name.contains("permute"))
            && self.lds_meet.as_ref().is_none_or(|(all, _)| all[b])
        {
            let mode = self.s.m.i32(meeting_mode());
            let void = self.s.t.void;
            self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        }
        let ordered = (name.starts_with("buffer_atomic") || name.starts_with("global_atomic"))
            && crate::spill::is_spilled(self.x.native)
            && super::super::builder_fences();
        if ordered {
            self.memory_fence();
        }
        let r = match &inst.fields {
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if name == "s_barrier" => {
                let mut mode = if self.writes_uavs { 1 | 2 | 8 } else { 1 | 8 };
                let waits = match super::super::group_sync() {
                    0 => false,
                    1 => !self.fence_only.contains(&b),
                    _ => true,
                };
                if !waits {
                    mode &= !1;
                }
                let mode = self.s.m.i32(mode);
                let void = self.s.t.void;
                self.s
                    .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
                Ok(())
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                return self
                    .bvh(inst, b, i)
                    .map_err(|why| unsupported(offset, why));
            }
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        if ordered && r.is_ok() {
            self.memory_fence();
        }
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                for &(_, v) in &inst.writes {
                    self.vals.insert(v, Val::Missing(why));
                }
                Ok(())
            }
        }
    }
}

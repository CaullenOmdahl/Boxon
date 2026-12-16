//! The state one command list's recording owns: what D3D12's `Reset` returns to its defaults.
//!
//! First step toward recording an Execute's lists on several threads (perf-10, design in the learnings
//! `perf-spikes.md` hand-off 10): a recording thread will own one `ListRec` per list, while the caches
//! and the cross-list state stay with the backend. Today it is one field of `VulkanBackend`, reset at
//! every `begin_list`, with the same semantics as the separate fields it replaces.
//!
//! Reference (rule 9): boxon-gpu-vk `State::reset` (draw.rs:960, `*self = State::default(); self.pipeline
//! = pipeline`) and D3D12's `ID3D12GraphicsCommandList::Reset`: no heaps, roots, buffers or targets,
//! the default viewports, topology, stencil reference and blend factor, and the list's initial pipeline.

use crate::fx::{FxNew, HashMap};
use crate::pipestate;
use frame::backend::{Stage, TargetRef};

/// The topology a list starts with: D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST (4). boxon-gpu-vk's default
/// state has the same.
pub const DEFAULT_TOPOLOGY: u32 = 4;

const INLINE_ROOT_SLOTS: usize = 16;
const INLINE_CONST_DWORDS: usize = 8;

#[inline]
fn stage_idx(s: Stage) -> usize {
    match s {
        Stage::Graphics => 0,
        Stage::Compute => 1,
    }
}

#[inline]
fn stage_from_idx(i: usize) -> Stage {
    if i == 0 { Stage::Graphics } else { Stage::Compute }
}

pub struct ListRec {
    /// The pipeline draws and dispatches use (the list's initial pipeline after a reset).
    pub cur_pipeline: u64,
    pub bound_heaps: Vec<u64>,
    root_consts: [[[u32; INLINE_CONST_DWORDS]; INLINE_ROOT_SLOTS]; 2],
    root_consts_len: [[u8; INLINE_ROOT_SLOTS]; 2],
    root_consts_mask: [u64; 2],
    root_consts_extra: HashMap<(Stage, u32), Vec<u32>>,
    root_tables: [[u64; INLINE_ROOT_SLOTS]; 2],
    root_tables_mask: [u64; 2],
    root_tables_extra: HashMap<(Stage, u32), u64>,
    root_views: [[u64; INLINE_ROOT_SLOTS]; 2],
    root_views_mask: [u64; 2],
    root_views_extra: HashMap<(Stage, u32), u64>,
    pub targets: Vec<TargetRef>,
    pub depth_target: Option<TargetRef>,
    pub viewports: Vec<frame::d3d::Viewport>,
    pub scissors: Vec<frame::d3d::Rect>,
    pub topology: u32,
    /// Stencil reference, blend constants, depth bounds, and the dynamic state set on the list's cb.
    pub list_state: pipestate::ListState,
    /// Live: vertex and index buffers as the title set them.
    pub vertex_views: [Option<frame::d3d::VertexView>; 16],
    pub index_view: Option<frame::d3d::IndexView>,
    /// The next dispatch is counted in threads (`DispatchX` flag 0x20): those threads.
    pub counted_threads: Option<[u32; 3]>,
    /// `RSSetShadingRate`: the D3D12 rate and its two combiners.
    pub shading_rate: (u32, u32, u32),
    /// `RSSetShadingRateImage`: the shading-rate image object (0: none).
    pub shading_rate_image: u64,
    /// That image resolved to its `R8_UINT` attachment view by the recorder (serial: `set_shading_rate_image`;
    /// parallel: Stage 1 `PreVrsImage`); `None` when no image is bound or the device cannot use it.
    pub vrs_att: Option<crate::dev::vrs::VrsAtt>,
    /// `OMSetSampleMaskX`: the 2x2 quad sample mask (four 16-bit pixel lanes, #215). All ones after a
    /// reset: every sample of every pixel, which the draw reads through
    /// [`crate::spv_pass::quadmask::push_words`].
    pub quad_sample_mask: u64,
    /// Monotonic state-generation counter bumped on every graphics state change except
    /// `set_root_constants` and `set_quad_sample_mask` (`#468` DGC continuation invariant).
    pub dgc_state_gen: u64,
}

impl ListRec {
    pub fn new() -> Self {
        Self {
            cur_pipeline: 0,
            bound_heaps: vec![],
            root_consts: [[[0; INLINE_CONST_DWORDS]; INLINE_ROOT_SLOTS]; 2],
            root_consts_len: [[0; INLINE_ROOT_SLOTS]; 2],
            root_consts_mask: [0; 2],
            root_consts_extra: HashMap::new(),
            root_tables: [[0; INLINE_ROOT_SLOTS]; 2],
            root_tables_mask: [0; 2],
            root_tables_extra: HashMap::new(),
            root_views: [[0; INLINE_ROOT_SLOTS]; 2],
            root_views_mask: [0; 2],
            root_views_extra: HashMap::new(),
            targets: vec![],
            depth_target: None,
            viewports: vec![],
            scissors: vec![],
            topology: DEFAULT_TOPOLOGY,
            list_state: Default::default(),
            vertex_views: [None; 16],
            index_view: None,
            counted_threads: None,
            shading_rate: (0, 0, 0),
            shading_rate_image: 0,
            vrs_att: None,
            quad_sample_mask: u64::MAX,
            dgc_state_gen: 0,
        }
    }

    #[inline]
    pub fn set_root_table(&mut self, stage: Stage, slot: u32, handle: u64) {
        if (slot as usize) < INLINE_ROOT_SLOTS {
            let si = stage_idx(stage);
            self.root_tables[si][slot as usize] = handle;
            self.root_tables_mask[si] |= 1u64 << slot;
        } else {
            self.root_tables_extra.insert((stage, slot), handle);
        }
    }

    #[inline]
    pub fn root_table(&self, stage: Stage, slot: u32) -> Option<u64> {
        if (slot as usize) < INLINE_ROOT_SLOTS {
            let si = stage_idx(stage);
            if self.root_tables_mask[si] & (1u64 << slot) != 0 {
                return Some(self.root_tables[si][slot as usize]);
            }
            None
        } else {
            self.root_tables_extra.get(&(stage, slot)).copied()
        }
    }

    #[inline]
    pub fn set_root_view(&mut self, stage: Stage, slot: u32, address: u64) {
        if (slot as usize) < INLINE_ROOT_SLOTS {
            let si = stage_idx(stage);
            self.root_views[si][slot as usize] = address;
            self.root_views_mask[si] |= 1u64 << slot;
        } else {
            self.root_views_extra.insert((stage, slot), address);
        }
    }

    #[inline]
    pub fn root_view(&self, stage: Stage, slot: u32) -> Option<u64> {
        if (slot as usize) < INLINE_ROOT_SLOTS {
            let si = stage_idx(stage);
            if self.root_views_mask[si] & (1u64 << slot) != 0 {
                return Some(self.root_views[si][slot as usize]);
            }
            None
        } else {
            self.root_views_extra.get(&(stage, slot)).copied()
        }
    }

    #[inline]
    pub fn set_root_constants(&mut self, stage: Stage, slot: u32, offset: u32, values: &[u32]) {
        let end = offset as usize + values.len();
        if (slot as usize) < INLINE_ROOT_SLOTS && end <= INLINE_CONST_DWORDS {
            let si = stage_idx(stage);
            let bit = 1u64 << slot;
            if self.root_consts_extra.is_empty() || !self.root_consts_extra.contains_key(&(stage, slot)) {
                let sl = slot as usize;
                let was = if self.root_consts_mask[si] & bit != 0 { self.root_consts_len[si][sl] as usize } else { 0 };
                let off = offset as usize;
                if off > was {
                    self.root_consts[si][sl][was..off].fill(0);
                }
                self.root_consts[si][sl][off..end].copy_from_slice(values);
                self.root_consts_len[si][sl] = was.max(end) as u8;
                self.root_consts_mask[si] |= bit;
                return;
            }
        }
        let si = stage_idx(stage);
        let e = self.root_consts_extra.entry((stage, slot)).or_insert_with(|| {
            if (slot as usize) < INLINE_ROOT_SLOTS && self.root_consts_mask[si] & (1u64 << slot) != 0 {
                let len = self.root_consts_len[si][slot as usize] as usize;
                self.root_consts_mask[si] &= !(1u64 << slot);
                self.root_consts[si][slot as usize][..len].to_vec()
            } else {
                Vec::new()
            }
        });
        if e.len() < end {
            e.resize(end, 0);
        }
        e[offset as usize..end].copy_from_slice(values);
    }

    #[inline]
    pub fn root_const(&self, stage: Stage, slot: u32, dword: u32) -> u32 {
        if (slot as usize) < INLINE_ROOT_SLOTS {
            let si = stage_idx(stage);
            if self.root_consts_mask[si] & (1u64 << slot) != 0 {
                let sl = slot as usize;
                let len = self.root_consts_len[si][sl] as usize;
                return if (dword as usize) < len { self.root_consts[si][sl][dword as usize] } else { 0 };
            }
        }
        self.root_consts_extra.get(&(stage, slot)).and_then(|c| c.get(dword as usize)).copied().unwrap_or(0)
    }

    pub fn iter_root_tables(&self) -> Vec<((Stage, u32), u64)> {
        let mut out = Vec::new();
        for si in 0..2 {
            let mut m = self.root_tables_mask[si];
            while m != 0 {
                let slot = m.trailing_zeros();
                out.push(((stage_from_idx(si), slot), self.root_tables[si][slot as usize]));
                m &= m - 1;
            }
        }
        for (&k, &v) in &self.root_tables_extra {
            out.push((k, v));
        }
        out
    }

    pub fn iter_root_views(&self) -> Vec<((Stage, u32), u64)> {
        let mut out = Vec::new();
        for si in 0..2 {
            let mut m = self.root_views_mask[si];
            while m != 0 {
                let slot = m.trailing_zeros();
                out.push(((stage_from_idx(si), slot), self.root_views[si][slot as usize]));
                m &= m - 1;
            }
        }
        for (&k, &v) in &self.root_views_extra {
            out.push((k, v));
        }
        out
    }

    pub fn iter_root_consts(&self) -> Vec<((Stage, u32), Vec<u32>)> {
        let mut out = Vec::new();
        for si in 0..2 {
            let mut m = self.root_consts_mask[si];
            while m != 0 {
                let slot = m.trailing_zeros();
                let len = self.root_consts_len[si][slot as usize] as usize;
                out.push(((stage_from_idx(si), slot), self.root_consts[si][slot as usize][..len].to_vec()));
                m &= m - 1;
            }
        }
        for (k, v) in &self.root_consts_extra {
            out.push((*k, v.clone()));
        }
        out
    }

    /// Back to the state a list starts with, keeping the allocations (~200 lists a present).
    pub fn reset(&mut self, pipeline: u64) {
        self.index_view = None;
        self.vertex_views = Default::default();
        self.bound_heaps.clear();
        self.root_consts_mask = [0; 2];
        if !self.root_consts_extra.is_empty() {
            self.root_consts_extra.clear();
        }
        self.root_tables_mask = [0; 2];
        if !self.root_tables_extra.is_empty() {
            self.root_tables_extra.clear();
        }
        self.root_views_mask = [0; 2];
        if !self.root_views_extra.is_empty() {
            self.root_views_extra.clear();
        }
        self.targets.clear();
        self.depth_target = None;
        self.viewports.clear();
        self.scissors.clear();
        self.topology = DEFAULT_TOPOLOGY;
        self.list_state = Default::default();
        self.counted_threads = None;
        // INVARIANT (#214): D3D12 `Reset` returns the shading rate to 1x1 / passthrough and drops the shading-rate
        // image; the previous list's rate must not leak into the next (a coarse rate on an unrelated pass).
        self.shading_rate = (0, 0, 0);
        self.shading_rate_image = 0;
        self.vrs_att = None;
        // INVARIANT (#215): a Reset returns the quad sample mask to all ones, as the guest's
        // `State::reset` does (it records only changes from the list's current mask).
        self.quad_sample_mask = u64::MAX;
        self.dgc_state_gen = 0;
        self.cur_pipeline = pipeline;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reset list holds what a new one does, apart from its initial pipeline: nothing of the
    /// previous list leaks (an indexed draw before the list's own IASetIndexBuffer once used the
    /// previous list's buffer).
    #[test]
    fn reset_is_a_fresh_list() {
        let mut r = ListRec::new();
        r.cur_pipeline = 7;
        r.bound_heaps.push(1);
        r.set_root_constants(Stage::Graphics, 0, 0, &[1, 2]);
        r.set_root_table(Stage::Compute, 1, 3);
        r.set_root_view(Stage::Graphics, 2, 4);
        let t = TargetRef { handle: 1, resource: 5, desc: None, depth: false };
        r.targets.push(t);
        r.depth_target = Some(TargetRef { depth: true, ..t });
        r.viewports.push(frame::d3d::Viewport { x: 0.0, y: 0.0, w: 8.0, h: 8.0, min_depth: 0.0, max_depth: 1.0 });
        r.scissors.push(frame::d3d::Rect { left: 0, top: 0, right: 8, bottom: 8 });
        r.topology = 17;
        r.vertex_views[3] = Some(frame::d3d::VertexView { address: 0x1000, size: 64, stride: 16 });
        r.index_view = Some(frame::d3d::IndexView { address: 0x2000, size: 64, format: 57 });
        r.counted_threads = Some([1, 2, 3]);
        r.shading_rate = (4, 1, 2);
        r.shading_rate_image = 0x77;
        r.vrs_att = Some(crate::dev::vrs::VrsAtt { view: ash::vk::ImageView::null(), ext: ash::vk::Extent2D { width: 4, height: 4 } });
        r.quad_sample_mask = 0xffff_0000;
        r.reset(9);
        let f = ListRec::new();
        assert_eq!(r.cur_pipeline, 9);
        assert!(r.bound_heaps.is_empty() && r.iter_root_consts().is_empty() && r.iter_root_tables().is_empty() && r.iter_root_views().is_empty());
        assert!(r.targets.is_empty() && r.depth_target.is_none() && r.viewports.is_empty() && r.scissors.is_empty());
        assert_eq!(r.topology, f.topology);
        // INVARIANT (#214): a reset list has no shading rate and no image left from the last one.
        assert!(r.shading_rate == (0, 0, 0) && r.shading_rate_image == 0 && r.vrs_att.is_none());
        assert_eq!(r.quad_sample_mask, u64::MAX, "a reset list is all ones (#215)");
        assert!(r.vertex_views.iter().all(Option::is_none) && r.index_view.is_none() && r.counted_threads.is_none());
        assert_eq!(format!("{:?}", r.list_state), format!("{:?}", f.list_state));
    }
}

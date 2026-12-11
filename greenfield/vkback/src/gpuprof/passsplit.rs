//! Render-pass split census for `VK_KHR_dynamic_rendering_local_read` (`#265`), part of the
//! `gpuprof` report (`gpuprof passsplit*` lines).
//!
//! Local read keeps one dynamic rendering instance open while a fragment shader reads, at its own
//! pixel, an attachment an earlier draw of that instance wrote. The census counts, for one profiled
//! frame, the pass boundaries where that could apply at all:
//! - the title moved an attachment of the previous pass from render-target or depth-write to
//!   pixel-shader-resource between the two passes;
//! - no dispatch, copy, new command list or new command buffer lies between them (none of these fit
//!   inside a rendering instance); a clear alone is counted apart, since a load op could absorb it;
//! - both passes can share one instance: same extent, sample and layer counts, at most 8 color
//!   attachments together and at most one depth view.
//!
//! The count is an **upper bound**: whether the shader reads only its own pixel is not knowable
//! here, nor are the few splits that leave no timestamp label (rect-list expansion, unaligned view
//! copies). `docs/wiki/unknowns.md` U11 has the design and the decision rule.
//!
//! Ownership and threading: owned by [`super::ProfTags`] on the renderer thread and fed only while
//! `marks_on` (the profiled frame, which records serially, `live/execpar.rs`). Nothing on the draw
//! path or in the workers knows about it.

use frame::backend::TargetRef;
use frame::d3d::{GroupBarrier, ResBarrier};

/// `maxColorAttachments` of the supported desktop drivers, and the D3D12 render-target limit.
const MAX_COLOR: usize = 8;
/// Candidate pass numbers listed in the report (they match its `gpuprof pass <n>` lines).
const MAX_LISTED: usize = 24;

/// The strongest thing recorded between two render passes, weakest first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Between {
    #[default]
    Nothing,
    Clear,
    /// A clamp or epoch prologue: the body continues in another command buffer.
    CmdBuffer,
    Copy,
    Dispatch,
    List,
}

/// Why two passes cannot be one rendering instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mismatch {
    Extent,
    Samples,
    Layers,
    Attachments,
}

/// A render pass as `vkCmdBeginRendering` saw it.
#[derive(Clone, Debug, Default)]
pub(crate) struct PassShape {
    pub(crate) pass: u32,
    pub(crate) colors: Vec<TargetRef>,
    pub(crate) depth: Option<TargetRef>,
    pub(crate) extent: (u32, u32),
    pub(crate) samples: u32,
    pub(crate) layers: u32,
}

/// One view of a resource: the descriptor handle it came through does not matter.
fn view(t: &TargetRef) -> (u64, Option<[u32; 6]>) {
    (t.resource, t.desc)
}

impl PassShape {
    fn same_attachments(&self, o: &PassShape) -> bool {
        self.colors.len() == o.colors.len()
            && self.colors.iter().zip(&o.colors).all(|(a, b)| view(a) == view(b))
            && self.depth.as_ref().map(view) == o.depth.as_ref().map(view)
    }

    fn mismatch(&self, o: &PassShape) -> Option<Mismatch> {
        if self.extent != o.extent {
            return Some(Mismatch::Extent);
        }
        if self.samples != o.samples {
            return Some(Mismatch::Samples);
        }
        if self.layers != o.layers {
            return Some(Mismatch::Layers);
        }
        let added = o.colors.iter().filter(|c| !self.colors.iter().any(|p| view(p) == view(c))).count();
        let two_depths = matches!((&self.depth, &o.depth), (Some(a), Some(b)) if view(a) != view(b));
        (two_depths || self.colors.len() + added > MAX_COLOR).then_some(Mismatch::Attachments)
    }

    fn writes(&self, resource: u64) -> bool {
        self.colors.iter().chain(self.depth.iter()).any(|t| t.resource == resource)
    }
}

/// Counts of one profiled frame (see the module doc).
#[derive(Debug, Default)]
pub(crate) struct PassSplit {
    prev: Option<PassShape>,
    between: Between,
    /// Resources the title moved from attachment write to pixel-shader read since the last pass.
    pixel_reads: Vec<u64>,
    pub(crate) passes: u64,
    /// Passes opened again with the previous pass's attachments, whatever split them.
    pub(crate) reopened: u64,
    /// Boundaries where the title makes an attachment of the previous pass pixel-readable.
    pub(crate) attachment_reads: u64,
    pub(crate) candidates: u64,
    pub(crate) candidates_after_clear: u64,
    /// Attachment reads that something between the passes keeps apart: indexed by [`Between`].
    pub(crate) blocked: [u64; 6],
    /// Attachment reads of passes that cannot share an instance: indexed by [`Mismatch`].
    pub(crate) mismatched: [u64; 4],
    pub(crate) candidate_passes: Vec<u32>,
    /// Timestamp indices of the barrier spans in front of the candidates (`mode=op` only).
    pub(crate) candidate_sync_marks: Vec<usize>,
}

impl PassSplit {
    fn raise(&mut self, b: Between) {
        self.between = self.between.max(b);
    }

    /// A new command list: a new command buffer, which one rendering instance does not span.
    pub(crate) fn list_start(&mut self) {
        self.raise(Between::List);
    }

    /// Every timestamp label, whether or not the profile mode writes a timestamp for it.
    #[inline]
    pub(crate) fn label(&mut self, label: &str) {
        match label {
            // An indirect op keeps the pass; its clamp, if it splits, has a label of its own.
            "op: draw" | crate::INDIRECT_CLASS => {}
            "op: clear" => self.raise(Between::Clear),
            "op: copy" => self.raise(Between::Copy),
            l if l.starts_with("op: ") => self.raise(Between::Dispatch),
            l if l == "sync: clamp_prologue" || l.starts_with("sync: epoch prologue") => self.raise(Between::CmdBuffer),
            _ => {}
        }
    }

    /// Legacy transitions: `RENDER_TARGET` (0x4) or `DEPTH_WRITE` (0x10) to a state with
    /// `PIXEL_SHADER_RESOURCE` (0x80). A depth-read state alone is the depth test, not a shader read.
    pub(crate) fn barriers(&mut self, barriers: &[ResBarrier]) {
        for b in barriers {
            if let ResBarrier::Transition { resource, before, after, .. } = *b
                && before & (0x4 | 0x10) != 0
                && after & 0x80 != 0
            {
                self.pixel_reads.push(resource);
            }
        }
    }

    /// Enhanced texture barriers: access `RENDER_TARGET` (0x8) or `DEPTH_STENCIL_WRITE` (0x20) to
    /// `SHADER_RESOURCE` (0x80), with a destination sync that includes pixel shading (`ALL` 0x1,
    /// `DRAW` 0x2, `PIXEL_SHADING` 0x10, `ALL_SHADING` 0x1000).
    pub(crate) fn barrier_groups(&mut self, groups: &[frame::d3d::BarrierGroup]) {
        for b in groups.iter().flat_map(|g| &g.barriers) {
            if let GroupBarrier::Texture { resource, sync, access, .. } = *b
                && access[0] & (0x8 | 0x20) != 0
                && access[1] & 0x80 != 0
                && sync[1] & (0x1 | 0x2 | 0x10 | 0x1000) != 0
            {
                self.pixel_reads.push(resource);
            }
        }
    }

    /// A render pass began. Returns whether it is a candidate (including after a clear).
    // INVARIANT (#265): counts only. A future local-read path must not be built on these attachment
    // transitions alone: they do not prove the shader reads its own pixel.
    pub(crate) fn pass_begin(&mut self, shape: PassShape) -> bool {
        self.passes += 1;
        let between = std::mem::take(&mut self.between);
        let reads = std::mem::take(&mut self.pixel_reads);
        let Some(prev) = self.prev.replace(shape) else { return false };
        let Some(cur) = self.prev.as_ref() else { return false };
        if prev.same_attachments(cur) {
            self.reopened += 1;
        }
        if !reads.iter().any(|&r| prev.writes(r)) {
            return false;
        }
        self.attachment_reads += 1;
        if between > Between::Clear {
            self.blocked[between as usize] += 1;
        } else if let Some(why) = prev.mismatch(cur) {
            self.mismatched[why as usize] += 1;
        } else {
            if between == Between::Clear {
                self.candidates_after_clear += 1;
            } else {
                self.candidates += 1;
            }
            if self.candidate_passes.len() < MAX_LISTED {
                self.candidate_passes.push(cur.pass);
            }
            return true;
        }
        false
    }

    /// Remembers the barrier spans between the previous draw and the draw that opened a candidate
    /// pass. `marks` are `gpuprof`'s `(query, label, cb_gen)`, ending with that draw's mark.
    pub(crate) fn note_sync_marks(&mut self, marks: &[(u32, &'static str, u64)]) {
        let before_draw = marks.len().saturating_sub(1);
        for (i, m) in marks[..before_draw].iter().enumerate().rev() {
            match m.1 {
                "op: draw" => break,
                "sync: barriers + descriptor copies" => self.candidate_sync_marks.push(i),
                _ => {}
            }
        }
    }

    /// The report lines. `sync_ms` is the GPU time of the candidates' barrier spans, `None` when
    /// the mode records none.
    pub(crate) fn report(&self, sync_ms: Option<f64>) -> Vec<String> {
        use Between::{CmdBuffer, Copy, Dispatch, List};
        let b = |k: Between| self.blocked[k as usize];
        let m = |k: Mismatch| self.mismatched[k as usize];
        vec![
            format!(
                "gpuprof passsplit: passes={} reopened_same_targets={} attachment_reads={} candidates={} candidates_after_clear={}",
                self.passes, self.reopened, self.attachment_reads, self.candidates, self.candidates_after_clear
            ),
            format!(
                "gpuprof passsplit_excluded: list={} dispatch={} copy={} cmdbuf={} extent={} samples={} layers={} attachments={}",
                b(List),
                b(Dispatch),
                b(Copy),
                b(CmdBuffer),
                m(Mismatch::Extent),
                m(Mismatch::Samples),
                m(Mismatch::Layers),
                m(Mismatch::Attachments),
            ),
            format!(
                "gpuprof passsplit_candidates: barrier_ms={} passes={:?}",
                sync_ms.map_or_else(|| "n/a (needs mode=op)".to_string(), |v| format!("{v:.3}")),
                self.candidate_passes
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt(resource: u64) -> TargetRef {
        TargetRef { handle: resource, resource, desc: None, depth: false }
    }

    fn pass(n: u32, colors: &[u64], depth: Option<u64>) -> PassShape {
        PassShape { pass: n, colors: colors.iter().map(|&r| rt(r)).collect(), depth: depth.map(rt), extent: (64, 64), samples: 1, layers: 1 }
    }

    fn to_pixel_read(resource: u64) -> ResBarrier {
        ResBarrier::Transition { resource, subresource: 0, before: 0x4, after: 0x80, flags: 0 }
    }

    #[test]
    fn attachment_read_with_nothing_between_is_a_candidate() {
        let mut s = PassSplit::default();
        assert!(!s.pass_begin(pass(1, &[1, 2], Some(9))));
        s.barriers(&[to_pixel_read(2)]);
        s.label("sync: barriers + descriptor copies");
        s.label(crate::INDIRECT_CLASS);
        s.label("op: draw");
        assert!(s.pass_begin(pass(2, &[3], None)));
        assert_eq!((s.attachment_reads, s.candidates, s.candidates_after_clear), (1, 1, 0));
        assert_eq!(s.candidate_passes, vec![2]);
        // The read set is per boundary.
        assert!(!s.pass_begin(pass(3, &[3], None)));
        assert_eq!((s.reopened, s.attachment_reads), (1, 1));
    }

    #[test]
    fn work_between_the_passes_excludes_the_read_and_a_clear_is_counted_apart() {
        let kinds: [(&str, Between); 4] = [
            ("op: dispatch", Between::Dispatch),
            ("op: copy", Between::Copy),
            ("sync: clamp_prologue", Between::CmdBuffer),
            ("sync: epoch prologue (barriers, descriptor copies, clamps)", Between::CmdBuffer),
        ];
        for (label, kind) in kinds {
            let mut s = PassSplit::default();
            s.pass_begin(pass(1, &[1], None));
            s.barriers(&[to_pixel_read(1)]);
            s.label(label);
            // A later clear does not weaken the stronger reason.
            s.label("op: clear");
            assert!(!s.pass_begin(pass(2, &[2], None)), "{label}");
            assert_eq!(s.blocked[kind as usize], 1, "{label}");
            assert_eq!(s.candidates + s.candidates_after_clear, 0, "{label}");
        }
        let mut s = PassSplit::default();
        s.pass_begin(pass(1, &[1], None));
        s.barriers(&[to_pixel_read(1)]);
        s.list_start();
        assert!(!s.pass_begin(pass(2, &[2], None)));
        assert_eq!(s.blocked[Between::List as usize], 1);
        s.barriers(&[to_pixel_read(2)]);
        s.label("op: clear");
        assert!(s.pass_begin(pass(3, &[3], None)));
        assert_eq!((s.candidates, s.candidates_after_clear), (0, 1));
    }

    #[test]
    fn passes_that_cannot_share_an_instance_are_excluded() {
        let prev = pass(1, &[1, 2, 3, 4, 5], Some(9));
        let mut wide = pass(2, &[6], None);
        wide.extent = (32, 32);
        let mut msaa = pass(2, &[6], None);
        msaa.samples = 4;
        let mut layered = pass(2, &[6], None);
        layered.layers = 6;
        let cases = [
            (wide, Mismatch::Extent),
            (msaa, Mismatch::Samples),
            (layered, Mismatch::Layers),
            (pass(2, &[6, 7, 8, 10], None), Mismatch::Attachments),
            (pass(2, &[6], Some(11)), Mismatch::Attachments),
        ];
        for (next, why) in cases {
            let mut s = PassSplit::default();
            s.pass_begin(prev.clone());
            s.barriers(&[to_pixel_read(1)]);
            assert!(!s.pass_begin(next), "{why:?}");
            assert_eq!(s.mismatched[why as usize], 1, "{why:?}");
        }
        // Eight in all, one of them shared, and the same depth: fits.
        let mut s = PassSplit::default();
        s.pass_begin(prev);
        s.barriers(&[to_pixel_read(9)]);
        assert!(s.pass_begin(pass(2, &[5, 6, 7, 8], Some(9))));
    }

    #[test]
    fn only_attachment_write_to_pixel_read_counts() {
        let transition = |before, after| ResBarrier::Transition { resource: 1, subresource: 0, before, after, flags: 0 };
        for (before, after, counts) in [
            (0x4, 0x80, true),
            (0x4, 0xc0, true),
            (0x10, 0xa0, true),
            (0x4, 0x40, false),  // non-pixel shader read only
            (0x10, 0x20, false), // depth test only
            (0x8, 0x80, false),  // not an attachment write
        ] {
            let mut s = PassSplit::default();
            s.barriers(&[transition(before, after), ResBarrier::Uav { resource: 1 }]);
            assert_eq!(!s.pixel_reads.is_empty(), counts, "{before:#x} -> {after:#x}");
        }
        let texture = |sync, access| {
            [frame::d3d::BarrierGroup {
                kind: 1,
                barriers: vec![GroupBarrier::Texture { resource: 1, sync, access, layout: [0; 2], subresources: [0; 6] }],
            }]
        };
        for (sync, access, counts) in [
            ([0x40, 0x10], [0x8, 0x80], true),
            ([0x20, 0x1000], [0x20, 0x80], true),
            ([0x40, 0x80], [0x8, 0x80], false),   // compute read
            ([0x40, 0x10], [0x10, 0x80], false),  // UAV write
            ([0x40, 0x200], [0x8, 0x800], false), // copy source
        ] {
            let mut s = PassSplit::default();
            s.barrier_groups(&texture(sync, access));
            assert_eq!(!s.pixel_reads.is_empty(), counts, "{sync:x?} {access:x?}");
        }
    }

    #[test]
    fn sync_spans_reach_back_to_the_previous_draw_only() {
        let sync = "sync: barriers + descriptor copies";
        let marks = [(0, sync, 1), (1, "op: draw", 1), (2, sync, 1), (3, crate::INDIRECT_CLASS, 1), (4, sync, 1), (5, "op: draw", 1)];
        let mut s = PassSplit::default();
        s.note_sync_marks(&marks);
        assert_eq!(s.candidate_sync_marks, vec![4, 2]);
        s.note_sync_marks(&[]);
        assert_eq!(s.candidate_sync_marks.len(), 2);
        assert!(s.report(Some(0.25))[2].contains("barrier_ms=0.250"));
        assert!(s.report(None)[2].contains("needs mode=op"));
    }
}

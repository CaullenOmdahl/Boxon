//! Per-kind `gpuprof` spans inside the setup command buffers (renderer thread only): texture fills,
//! CPU uploads, ray tracing BLAS and TLAS work and the rest.
//!
//! A setup buffer is one `gpuprof` generation ([`super::next_setup_gen`]). Each piece recorded into
//! it names its kind, and a mark is written where the kind changes, so `span_pairs` gives one span
//! per run of a kind. In `mode=op` a full barrier goes in front of each such mark, so the runs do not
//! overlap and each figure is that kind's own time (the buffer's total can grow by what they would
//! have overlapped). In `mode=pass` there is no barrier: a figure is the completion time the run
//! added after the runs before it. Async compute fills and `one_shot` submits are not stamped.
//! Nothing here records anything outside a profiled frame.

use super::GpuProfMode;
use crate::VulkanBackend;
use ash::vk;

/// Texture fills: detile dispatches and buffer-to-image copies.
pub(crate) const SETUP_FILLS: &str = "setup: fills (detile + copy)";
/// CPU-detiled texels copied from a staging buffer.
pub(crate) const SETUP_UPLOADS: &str = "setup: uploads (CPU texels)";
/// BLAS builds, refits, compaction-size queries and compaction copies.
pub(crate) const SETUP_BLAS: &str = "setup: RT BLAS (build, update, compact)";
/// TLAS builds.
pub(crate) const SETUP_TLAS: &str = "setup: RT TLAS (build)";
/// The buffer's opening barrier, image initialisation, descriptor writes and image remake copies.
pub(crate) const SETUP_OTHER: &str = "setup: other (init, clears, descriptors, remake copies)";

/// The kinds in report order, with their short names.
const KINDS: [(&str, &str); 5] =
    [(SETUP_FILLS, "fills"), (SETUP_UPLOADS, "uploads"), (SETUP_BLAS, "rt_blas"), (SETUP_TLAS, "rt_tlas"), (SETUP_OTHER, "other")];

/// A span of a setup command buffer (submitted ahead of the lists, in no list's time).
pub(crate) fn is_setup_class(label: &str) -> bool {
    label.starts_with("setup: ")
}

/// The report's one-line split of the setup spans; `class_us` gives a class's GPU time and spans.
pub(super) fn report(class_us: impl Fn(&str) -> (f64, u64)) -> Option<String> {
    let rows: Vec<(&str, f64, u64)> = KINDS.iter().map(|&(label, name)| {
        let (us, n) = class_us(label);
        (name, us / 1e3, n)
    }).collect();
    if rows.iter().all(|r| r.2 == 0) {
        return None;
    }
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let parts: Vec<String> = rows.iter().map(|(name, ms, n)| format!("{name}={ms:.2} ms/{n}")).collect();
    Some(format!("gpuprof setup_split: {} total={total:.2} ms (ms/spans; async compute fills and one_shot submits not stamped)", parts.join(" ")))
}

impl VulkanBackend {
    /// Stamps the start of a new setup command buffer `cb`, whose first run is of `kind`.
    pub(crate) fn setup_span_open(&mut self, cb: vk::CommandBuffer, kind: &'static str) {
        // INVARIANT (#258): each batched setup buffer is stamped under a generation of its own, or
        // `gpuprof` reports its GPU time as `inter_cb_gap` (or pairs its end with an older buffer).
        self.sync.setup_gen = super::next_setup_gen(self.sync.setup_gen);
        self.sync.setup_kind = kind;
        self.mark_gen(cb, kind, self.sync.setup_gen);
    }

    /// A piece of `kind` is about to be recorded into the open setup buffer `cb`.
    pub(crate) fn setup_span(&mut self, cb: vk::CommandBuffer, kind: &'static str) {
        if !self.marks_on || self.sync.setup_kind == kind {
            return;
        }
        if self.prof_tags.mode == GpuProfMode::Op {
            self.barrier_all(cb);
        }
        self.sync.setup_kind = kind;
        self.mark_gen(cb, kind, self.sync.setup_gen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setup_buffer_splits_into_one_span_per_run_of_a_kind() {
        let gen_ = super::super::next_setup_gen(0);
        // BLAS, TLAS, BLAS again, then the end of the buffer; list buffer 7 records around it.
        let marks = [
            (0, "op: dispatch", 7),
            (1, SETUP_BLAS, gen_),
            (2, SETUP_TLAS, gen_),
            (3, SETUP_BLAS, gen_),
            (4, "end", gen_),
            (5, "end", 7),
        ];
        let at = [0.0, 10.0, 13.0, 18.0, 20.0, 99.0];
        let pairs = super::super::span_pairs(&marks);
        let class = |label: &str| {
            pairs.iter().filter(|&&(i, _)| marks[i].1 == label).fold((0.0, 0), |(us, n), &(i, j)| (us + (at[j] - at[i]) * 1e3, n + 1))
        };
        let line = report(class).unwrap_or_default();
        assert!(line.contains("rt_blas=5.00 ms/2") && line.contains("rt_tlas=5.00 ms/1"), "{line}");
        assert!(line.contains("fills=0.00 ms/0") && line.contains("total=10.00 ms"), "{line}");
    }

    #[test]
    fn every_setup_kind_is_a_setup_class_and_a_frame_without_one_has_no_line() {
        assert!(KINDS.iter().all(|k| is_setup_class(k.0)));
        assert!(!is_setup_class("op: copy") && !is_setup_class("sync: clamp_prologue"));
        assert_eq!(report(|_| (0.0, 0)), None);
    }
}

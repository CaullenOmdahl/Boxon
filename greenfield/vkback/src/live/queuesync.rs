//! Cross-queue synchronization graph for title `kind == 2` async compute routing (`#264`, `O38`).
//!
//! Ownership and threading: owned exclusively by [`super::Live`] on the `vkback-live` renderer
//! thread (no locks). Tracks which Vulkan timeline (`Graphics` or `Compute`) and serial produced
//! each title queue's last submission, each D3D12 fence signal (`Call::Signal` vs CPU
//! `Call::FenceSignal`), and each bottom-of-pipe label write (`Write32` / `Write64`).
//!
//! Deadlock invariants (`#264`):
//! - CPU-signaled fences (`Call::FenceSignal`) clear any stale GPU wait point once they reach or
//!   exceed that value, so waiters never emit a Vulkan semaphore wait for a CPU-only signal.
//! - `Call::Present` force-released unmet waits (`met == false`) never emit a Vulkan semaphore
//!   wait; only genuinely signaled GPU fences (`met == true`) inject a cross-queue wait.
//! - Pending waits are stored per title queue as `(gfx, comp)` and filtered against the *actual*
//!   Vulkan queue selected at submission time (`take_cross_wait_for`), so a `kind == 2` batch that
//!   falls back to the graphics queue automatically waits on `comp` instead of `gfx`.

use super::{ClosedList, Live, ValueWait};
use crate::fx::{FxNew, HashMap};
use crate::tape::QueueFamilyKind;
use frame::decode::{self, Call};
use std::sync::Arc;

/// Pending cross-queue timeline serials accumulated for a title queue before its next submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PendingCrossWaits {
    /// Highest `VulkanBackend::timeline` (graphics) serial this title queue must wait on if
    /// submitted to the compute queue.
    pub gfx: u64,
    /// Highest `VulkanBackend::compute_timeline` serial this title queue must wait on if
    /// submitted to the graphics queue.
    pub comp: u64,
}

impl PendingCrossWaits {
    #[inline]
    pub fn record(&mut self, src_kind: QueueFamilyKind, src_serial: u64) {
        if src_serial == 0 {
            return;
        }
        match src_kind {
            QueueFamilyKind::Graphics => self.gfx = self.gfx.max(src_serial),
            QueueFamilyKind::Compute => self.comp = self.comp.max(src_serial),
        }
    }
}

/// Tracks cross-queue GPU timeline dependencies across D3D12 fences and memory label writes.
#[derive(Default)]
pub(super) struct QueueSync {
    /// Last Vulkan `(queue_kind, serial)` submitted for each title command queue id.
    last_submit: HashMap<u64, (QueueFamilyKind, u64)>,
    /// Highest GPU-signaled `(fence_value, vk_queue_kind, serial)` per D3D12 fence id.
    /// Cleared when a CPU `FenceSignal` reaches `>= fence_value`.
    fence_points: HashMap<u64, (u64, QueueFamilyKind, u64)>,
    /// Bottom-of-pipe label writes (`Write32`/`Write64`): `address -> (value, writer_kind, serial)`.
    label_writes: HashMap<u64, (u64, QueueFamilyKind, u64)>,
    /// Accumulated cross-queue waits per title queue, drained on its next submission.
    pending_waits: HashMap<u64, PendingCrossWaits>,
}

impl QueueSync {
    pub fn new() -> Self {
        Self {
            last_submit: HashMap::new(),
            fence_points: HashMap::new(),
            label_writes: HashMap::new(),
            pending_waits: HashMap::new(),
        }
    }

    /// Records a completed submission on `title_queue` targeting `vk_kind` at `serial`, together
    /// with every bottom-of-pipe label write `(address, value)` emitted by its lists.
    pub fn record_submit(
        &mut self,
        title_queue: u64,
        vk_kind: QueueFamilyKind,
        serial: u64,
        writes: impl IntoIterator<Item = (u64, u64)>,
    ) {
        self.last_submit.insert(title_queue, (vk_kind, serial));
        for (addr, val) in writes {
            self.label_writes.insert(addr, (val, vk_kind, serial));
        }
    }

    /// Records a GPU queue `Call::Signal { fence, value }` on `title_queue` and returns the
    /// `(vk_kind, serial)` timeline point that completes it (for `vkback-bridge` fence watching).
    pub fn record_gpu_signal(
        &mut self,
        title_queue: u64,
        fence: u64,
        value: u64,
        fallback_gfx_serial: u64,
    ) -> (QueueFamilyKind, u64) {
        let (kind, serial) = self
            .last_submit
            .get(&title_queue)
            .copied()
            .unwrap_or((QueueFamilyKind::Graphics, fallback_gfx_serial));
        let replace = self
            .fence_points
            .get(&fence)
            .is_none_or(|&(prev_v, _, _)| value >= prev_v);
        if replace {
            self.fence_points.insert(fence, (value, kind, serial));
        }
        (kind, serial)
    }

    /// Records a CPU `Call::FenceSignal { value }`. Any GPU wait point at or below `value` is
    /// cleared because the fence is already satisfied on the CPU without a GPU semaphore wait.
    pub fn record_cpu_signal(&mut self, fence: u64, value: u64) {
        if self
            .fence_points
            .get(&fence)
            .is_some_and(|&(prev_v, _, _)| value >= prev_v)
        {
            self.fence_points.remove(&fence);
        }
    }

    /// Records a D3D12 `Call::Wait { fence, value }` passing on `title_queue`.
    ///
    /// INVARIANT (#264): `met` MUST be `false` when `Call::Present` force-releases an unmet wait;
    /// in that case no GPU semaphore wait is injected (preventing a cross-queue deadlock on an
    /// unsubmitted or CPU-only fence).
    pub fn on_fence_wait(&mut self, title_queue: u64, fence: u64, value: u64, met: bool) {
        if !met {
            return;
        }
        if let Some(&(sig_val, src_kind, src_serial)) = self.fence_points.get(&fence)
            && sig_val >= value
            && src_serial > 0
        {
            self.add_wait(title_queue, src_kind, src_serial);
        }
    }

    /// Checks whether a `WaitValue`/`WaitValue64` is satisfied by an in-flight GPU label write
    /// recorded on either timeline. Returns `Some((writer_kind, writer_serial))` when satisfied
    /// by an uncompleted GPU write (which callers must add as a cross-queue dependency if the
    /// consumer submits on the opposite queue).
    pub fn check_label_write(
        &self,
        w: &ValueWait,
        done_gfx: u64,
        done_comp: u64,
    ) -> Option<(QueueFamilyKind, u64)> {
        if w.address == 0 {
            return None;
        }
        let &(val, writer_kind, writer_serial) = self.label_writes.get(&w.address)?;
        let done = match writer_kind {
            QueueFamilyKind::Graphics => done_gfx,
            QueueFamilyKind::Compute => done_comp,
        };
        (writer_serial > done && w.holds_for(val)).then_some((writer_kind, writer_serial))
    }

    /// Merges a producer `(src_kind, src_serial)` dependency onto `title_queue`.
    #[inline]
    pub fn add_wait(&mut self, title_queue: u64, src_kind: QueueFamilyKind, src_serial: u64) {
        if src_serial > 0 {
            self.pending_waits
                .entry(title_queue)
                .or_default()
                .record(src_kind, src_serial);
        }
    }

    /// Drains and returns the accumulated `(gfx_wait, comp_wait)` serials for `title_queue`.
    ///
    /// At submission time:
    /// - a compute-queue submission waits on `(gfx_timeline, gfx_wait)` if `gfx_wait > 0`;
    /// - a graphics-queue submission waits on `(compute_timeline, comp_wait)` if `comp_wait > 0`.
    pub fn take_pending_waits(&mut self, title_queue: u64) -> PendingCrossWaits {
        self.pending_waits.remove(&title_queue).unwrap_or_default()
    }
}

impl Live {
    /// True when `VKB_COMPUTE_QUEUE=1` is active and `queue` is a D3D12 compute queue (`kind == 2`).
    #[inline]
    pub(super) fn prefer_compute_queue(&self, queue: u64) -> bool {
        self.be.d.title_compute_active() && self.queue_kind(queue) == 2
    }

    /// Scans `lists` on the fast (non-held) path for `WaitValue`/`WaitValue64` calls satisfied by
    /// an in-flight GPU label write and records their cross-queue dependencies onto `queue` (`#264`).
    pub(super) fn collect_cross_label_waits(&mut self, queue: u64, lists: &[&Arc<ClosedList>]) {
        if !self.be.d.title_compute_active() || !lists.iter().any(|v| v.has_waits) {
            return;
        }
        let done_gfx = self.be.completed_serial();
        let done_comp = self.be.compute_completed_serial();
        let mut local: HashMap<u64, u64> = HashMap::new();
        for v in lists {
            for &idx in &v.wait_write_idxs {
                let c = &v.calls[idx as usize];
                let Ok(rec) = decode::decode_call(c.entry, v.list_id, v.args(c)) else { continue };
                match rec.call {
                    Call::Write32 { address, value, .. } => {
                        local.insert(address, u64::from(value));
                    }
                    Call::Write64 { address, value, b: 0, .. } => {
                        local.insert(address, value);
                    }
                    Call::WaitValue { address, op, value } | Call::WaitValue64 { address, op, value } => {
                        let w = ValueWait {
                            address,
                            op,
                            value,
                            wide: matches!(rec.call, Call::WaitValue64 { .. }),
                        };
                        if local.get(&address).is_some_and(|&val| w.holds_for(val)) {
                            continue;
                        }
                        if let Some((src_kind, src_serial)) =
                            self.qsync.check_label_write(&w, done_gfx, done_comp)
                        {
                            self.qsync.add_wait(queue, src_kind, src_serial);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Records cross-queue label-write dependencies for a held `gate` that passed cleanly (`#264`).
    pub(super) fn record_gate_cross_waits(
        &mut self,
        queue: u64,
        gate: &[ValueWait],
        done_gfx: u64,
        done_comp: u64,
    ) {
        if !self.be.d.title_compute_active() {
            return;
        }
        for w in gate {
            if let Some((src_kind, src_serial)) =
                self.qsync.check_label_write(w, done_gfx, done_comp)
            {
                self.qsync.add_wait(queue, src_kind, src_serial);
            }
        }
    }

    /// Submits already-recorded lists on `queue` (routing to `title_compute_queue` when
    /// `prefer_compute` is set and compute-safe) and records the resulting `(vk_kind, serial)` and
    /// `label_writes` in `self.qsync` (`#264`).
    pub(super) fn submit_recorded(
        &mut self,
        queue: u64,
        ran_ids: &[u64],
        prefer_compute: bool,
        label_writes: impl IntoIterator<Item = (u64, u64)>,
    ) {
        let waits = self.qsync.take_pending_waits(queue);
        let actual_kind =
            self.be.submit_queue(queue, ran_ids, prefer_compute, waits.gfx, waits.comp);
        let serial = match actual_kind {
            QueueFamilyKind::Compute => self.be.compute_submitted_serial(),
            QueueFamilyKind::Graphics => self.be.submitted_serial(),
        };
        self.qsync.record_submit(queue, actual_kind, serial, label_writes);
    }

    /// Whether a value wait is met: by memory, or by a bottom-of-pipe write submitted before it
    /// that the GPU has not completed yet (cross-queue dependencies are tracked by `self.qsync`).
    pub(super) fn value_met(&self, w: &ValueWait, done_gfx: u64, done_comp: u64) -> bool {
        if w.address == 0 {
            return true;
        }
        if self.qsync.check_label_write(w, done_gfx, done_comp).is_some() {
            return true;
        }
        let n = if w.wide { 8 } else { 4 };
        let mut raw = [0u8; 8];
        if !super::peek_small(w.address, &mut raw[..n]) {
            self.value_unreadable.set(self.value_unreadable.get() + 1);
            let a = w.address;
            umem::loud::fail(
                "vkback live: a wait value cannot be read (counted as met)",
                || format!("address {a:#x}, {n} bytes"),
            );
            return true;
        }
        w.holds_for(u64::from_le_bytes(raw))
    }

    /// Whether any of the lists has a value wait not met at its place (writes earlier in the
    /// submission count, as they run before it).
    pub(super) fn lists_wait(&self, lists: &[Option<Arc<ClosedList>>]) -> bool {
        if !lists.iter().flatten().any(|v| v.has_waits) {
            return false;
        }
        let done_gfx = self.be.completed_serial();
        let done_comp = self.be.compute_completed_serial();
        let mut local: HashMap<u64, u64> = HashMap::new();
        for v in lists.iter().flatten() {
            for &idx in &v.wait_write_idxs {
                let c = &v.calls[idx as usize];
                let Ok(rec) = decode::decode_call(c.entry, v.list_id, v.args(c)) else { continue };
                match rec.call {
                    Call::Write32 { address, value, .. } => {
                        local.insert(address, u64::from(value));
                    }
                    Call::Write64 { address, value, b: 0, .. } => {
                        local.insert(address, value);
                    }
                    Call::WaitValue { address, op, value }
                    | Call::WaitValue64 { address, op, value } => {
                        let w = ValueWait {
                            address,
                            op,
                            value,
                            wide: matches!(rec.call, Call::WaitValue64 { .. }),
                        };
                        if local.get(&address).is_some_and(|&val| w.holds_for(val)) {
                            continue;
                        }
                        if !self.value_met(&w, done_gfx, done_comp) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_queue_fence_signal_and_wait_tracks_both_directions_264() {
        let mut qs = QueueSync::new();
        let gfx_q = 0x10;
        let comp_q = 0x20;
        let fence_a = 0xF1;
        let fence_b = 0xF2;

        // Graphics submits serial 7 and signals fence_a = 1.
        qs.record_submit(gfx_q, QueueFamilyKind::Graphics, 7, []);
        assert_eq!(
            qs.record_gpu_signal(gfx_q, fence_a, 1, 7),
            (QueueFamilyKind::Graphics, 7)
        );

        // Compute queue waits on fence_a = 1 (met): must wait on gfx serial 7.
        qs.on_fence_wait(comp_q, fence_a, 1, true);
        let w = qs.take_pending_waits(comp_q);
        assert_eq!(w, PendingCrossWaits { gfx: 7, comp: 0 });

        // Compute submits serial 3 and signals fence_b = 4.
        qs.record_submit(comp_q, QueueFamilyKind::Compute, 3, []);
        assert_eq!(
            qs.record_gpu_signal(comp_q, fence_b, 4, 7),
            (QueueFamilyKind::Compute, 3)
        );

        // Graphics queue waits on fence_b = 4 (met): must wait on comp serial 3.
        qs.on_fence_wait(gfx_q, fence_b, 4, true);
        let w = qs.take_pending_waits(gfx_q);
        assert_eq!(w, PendingCrossWaits { gfx: 0, comp: 3 });
    }

    #[test]
    fn present_force_release_and_cpu_signal_never_inject_gpu_wait_264() {
        let mut qs = QueueSync::new();
        let gfx_q = 0x10;
        let comp_q = 0x20;
        let fence = 0xF3;

        // Unmet wait force-released at Call::Present (`met == false`): zero GPU wait.
        qs.record_submit(gfx_q, QueueFamilyKind::Graphics, 5, []);
        qs.record_gpu_signal(gfx_q, fence, 1, 5);
        qs.on_fence_wait(comp_q, fence, 2, false);
        assert_eq!(qs.take_pending_waits(comp_q), PendingCrossWaits::default());

        // CPU FenceSignal advances fence to 2: clears stale GPU wait point so waiters don't wait.
        qs.record_cpu_signal(fence, 2);
        qs.on_fence_wait(comp_q, fence, 2, true);
        assert_eq!(qs.take_pending_waits(comp_q), PendingCrossWaits::default());
    }

    #[test]
    fn label_write_cross_queue_dependency_respects_per_timeline_done_264() {
        let mut qs = QueueSync::new();
        let comp_q = 0x20;
        let gfx_q = 0x10;
        let addr = 0x1000_0040;
        let wait = ValueWait { address: addr, op: 7, value: 42, wide: true };

        qs.record_submit(comp_q, QueueFamilyKind::Compute, 9, [(addr, 42)]);

        // Compute serial 9 not yet done (done_comp = 8): satisfied by Compute serial 9.
        assert_eq!(
            qs.check_label_write(&wait, 100, 8),
            Some((QueueFamilyKind::Compute, 9))
        );
        // Once compute serial 9 completes (done_comp = 9): no longer needs in-flight GPU wait.
        assert_eq!(qs.check_label_write(&wait, 100, 9), None);

        // Recording the dependency on gfx_q surfaces comp = 9.
        qs.add_wait(gfx_q, QueueFamilyKind::Compute, 9);
        assert_eq!(
            qs.take_pending_waits(gfx_q),
            PendingCrossWaits { gfx: 0, comp: 9 }
        );
    }
}

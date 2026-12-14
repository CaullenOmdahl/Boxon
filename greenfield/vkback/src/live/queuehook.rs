//! Feeds the title-queue census (`queuecensus.rs`, `#264`) from the live driver: submissions, queue
//! signals and waits, and the lists' memory values, in the order vkback gives them to its queue.
//!
//! Ownership and threading: renderer thread. Every hook returns at once unless a gpuprof frame is
//! recording (`Live::gpuprof`); none of them changes what is submitted, held or signalled.

use super::{ClosedList, Live, ValueWait};
use crate::queuecensus::{LabelWait, Ops};
use frame::decode::{self, Call};
use frame::objects::Kind;
use std::sync::Arc;

impl From<&ValueWait> for LabelWait {
    fn from(w: &ValueWait) -> LabelWait {
        LabelWait { address: w.address, op: w.op, value: w.value, wide: w.wide }
    }
}

impl Live {
    /// The queue's description type (2: compute), `u32::MAX` if the object is unknown.
    pub(super) fn queue_kind(&self, queue: u64) -> u32 {
        match self.objects.latest(queue).map(|o| &o.kind) {
            Some(Kind::Queue { desc_type, .. }) => *desc_type,
            _ => u32::MAX,
        }
    }

    fn census_ops(&self) -> Ops {
        Ops { dispatches: self.be.dispatches, draws: self.be.draws, indirects: self.be.indirects }
    }

    /// A gpuprof frame starts.
    pub(super) fn census_start(&mut self) {
        let ops = self.census_ops();
        let floor = self.fence_values.clone();
        self.be.prof_tags.census.queues.start(floor, ops);
    }

    /// The memory values these whole lists wait for.
    pub(super) fn census_list_waits<'a>(&self, lists: impl Iterator<Item = &'a Arc<ClosedList>>) -> Vec<LabelWait> {
        let mut out = vec![];
        if !self.gpuprof {
            return out;
        }
        for v in lists.filter(|v| v.has_waits) {
            for &idx in &v.wait_write_idxs {
                let c = &v.calls[idx as usize];
                let Ok(rec) = decode::decode_call(c.entry, v.list_id, v.args(c)) else { continue };
                if let Call::WaitValue { address, op, value } | Call::WaitValue64 { address, op, value } = rec.call {
                    out.push(LabelWait { address, op, value, wide: matches!(rec.call, Call::WaitValue64 { .. }) });
                }
            }
        }
        out
    }

    /// Lists went to the queue (`VulkanBackend::submit` just returned).
    pub(super) fn census_submit(&mut self, queue: u64, waits: &[LabelWait], writes: impl Iterator<Item = (u64, u64)>) {
        if !self.gpuprof {
            return;
        }
        let (kind, ops) = (self.queue_kind(queue), self.census_ops());
        let writes: Vec<_> = writes.collect();
        let lists = self.be.prof_tags.lists_recorded();
        self.be.prof_tags.census.queues.submit(queue, kind, lists, ops, waits, &writes);
    }

    pub(super) fn census_signal(&mut self, queue: u64, fence: u64, value: u64) {
        if !self.gpuprof {
            return;
        }
        let kind = self.queue_kind(queue);
        self.be.prof_tags.census.queues.signal(queue, kind, fence, value);
    }

    /// INVARIANT (#264): called exactly once per queue wait, where the queue passes it: at the call
    /// when the queue holds nothing, else when `release` takes it off the held queue.
    pub(super) fn census_wait(&mut self, queue: u64, fence: u64, value: u64) {
        if !self.gpuprof {
            return;
        }
        let kind = self.queue_kind(queue);
        let forced = self.fence_values.get(&fence).copied().unwrap_or(0) < value;
        self.be.prof_tags.census.queues.wait(queue, kind, fence, value, forced);
    }

    pub(super) fn census_cpu_signal(&mut self, fence: u64, value: u64) {
        if self.gpuprof {
            self.be.prof_tags.census.queues.cpu_signal(fence, value);
        }
    }
}

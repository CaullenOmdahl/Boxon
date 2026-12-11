//! Title-queue census of a gpuprof frame (`#264`): how much title compute-queue work (`kind == 2`)
//! could overlap the rest of the frame if it ran on a Vulkan queue of its own.
//!
//! Ownership and threading: renderer thread only. The census lives in `gpuprof::ProfCensus`, so
//! each profiled frame starts empty; `live/queuehook.rs` feeds it and only while a profiled frame
//! records (no cost and no behaviour change otherwise). It is read-only: nothing here changes where
//! or when work is submitted.
//!
//! Dataflow: submissions, queue signals, fence waits and the lists' memory-value writes and waits,
//! in the order vkback gave them to its one Vulkan queue, plus each list's GPU time from the
//! frame's timestamp marks. [`QueueCensus::schedule`] replays that stream on two serial engines
//! (title `kind == 2` queues on one, everything else on the other), held back only by the title's
//! own fences and memory values.
//!
//! What the result is: an upper bound on the saving. It does not model shared shader units, queue
//! ownership transfers, vkback's own cross-list barriers or CPU-side fence waits of the title, and
//! it sees one frame, so work that would overlap the next frame is not counted.

use crate::fx::HashMap;

/// The title's `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue description type.
pub(crate) const COMPUTE_KIND: u32 = 2;
/// `#264`'s kill switch: below this much overlappable GPU time a frame, a second queue is not worth
/// its synchronization.
pub(crate) const KILL_SWITCH_MS: f64 = 3.0;
/// Most `queue_event` lines one report writes.
const EVENT_LINES: usize = 256;

/// Shader ops of one submission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ops {
    pub(crate) dispatches: u64,
    pub(crate) draws: u64,
    /// `ExecuteIndirect` ops, draws and dispatches together.
    pub(crate) indirects: u64,
}

/// A list's wait for a memory value (`WaitValue`, `WaitValue64`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LabelWait {
    pub(crate) address: u64,
    pub(crate) op: u32,
    pub(crate) value: u64,
    pub(crate) wide: bool,
}

#[derive(Clone, Copy, Debug)]
enum Ev {
    /// Lists `from + 1 ..= to` of the profiled frame (`ProfTags` numbering).
    Submit { queue: u64, from: u32, to: u32, ops: Ops },
    Signal { queue: u64, fence: u64, value: u64 },
    /// `forced`: passed at a present before its fence got there.
    Wait { queue: u64, fence: u64, value: u64, forced: bool },
    LabelWrite { queue: u64, address: u64, value: u64 },
    LabelWait { queue: u64, wait: LabelWait },
}

/// One profiled frame's queue traffic.
#[derive(Default)]
pub(crate) struct QueueCensus {
    events: Vec<Ev>,
    /// Queue object id -> description type.
    kinds: HashMap<u64, u32>,
    /// Fence values reached before the frame, or by the CPU: waits for them hold nothing back.
    floor: HashMap<u64, u64>,
    /// Lists of the profiled frame already given to a submission.
    listed: u32,
    /// The backend's op counters at the last submission (or at the frame's start).
    seen: Ops,
}

/// Per title queue kind.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct KindTotals {
    pub(crate) submits: u64,
    pub(crate) lists: u64,
    pub(crate) ops: Ops,
    pub(crate) ms: f64,
}

/// The two-engine replay of a frame.
#[derive(Default, Debug)]
pub(crate) struct Schedule {
    pub(crate) by_kind: std::collections::BTreeMap<u32, KindTotals>,
    /// All list time one after another (what one queue does).
    pub(crate) serial_ms: f64,
    /// End of the later engine.
    pub(crate) split_ms: f64,
    pub(crate) compute_ms: f64,
    pub(crate) signals: u64,
    pub(crate) fence_waits: u64,
    /// Fence waits met by another queue's signal in this frame.
    pub(crate) cross_fence_waits: u64,
    /// Fence waits met before the frame, by the CPU, or by nothing recorded.
    pub(crate) external_fence_waits: u64,
    pub(crate) forced_waits: u64,
    pub(crate) label_waits: u64,
    pub(crate) cross_label_waits: u64,
    pub(crate) external_label_waits: u64,
    /// One line per event with its place on the two-engine clock.
    pub(crate) lines: Vec<String>,
}

impl Schedule {
    /// GPU time a second queue could save in this frame.
    pub(crate) fn overlap_ms(&self) -> f64 {
        (self.serial_ms - self.split_ms).max(0.0)
    }

    /// The most any ordering could overlap, ignoring every title wait.
    pub(crate) fn bound_ms(&self) -> f64 {
        self.compute_ms.min(self.serial_ms - self.compute_ms).max(0.0)
    }

    pub(crate) fn verdict(&self) -> &'static str {
        if self.bound_ms() < KILL_SWITCH_MS {
            "below-kill-switch (even with no waits at all)"
        } else if self.overlap_ms() < KILL_SWITCH_MS {
            "below-kill-switch (title waits serialize this frame; next-frame overlap not modelled)"
        } else {
            "candidate (upper bound; confirm over several frames)"
        }
    }
}

impl QueueCensus {
    /// The frame starts: fence values already reached and the op counters now.
    pub(crate) fn start(&mut self, floor: HashMap<u64, u64>, ops: Ops) {
        self.floor = floor;
        self.seen = ops;
    }

    fn queue(&mut self, queue: u64, kind: u32) {
        self.kinds.insert(queue, kind);
    }

    /// A submission: the lists numbered since the last one, the ops recorded since then, the memory
    /// values its lists wait for and the ones they write when they have run.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit(&mut self, queue: u64, kind: u32, lists_so_far: u32, ops_so_far: Ops, waits: &[LabelWait], writes: &[(u64, u64)]) {
        self.queue(queue, kind);
        self.events.extend(waits.iter().map(|&wait| Ev::LabelWait { queue, wait }));
        let ops = Ops {
            dispatches: ops_so_far.dispatches.saturating_sub(self.seen.dispatches),
            draws: ops_so_far.draws.saturating_sub(self.seen.draws),
            indirects: ops_so_far.indirects.saturating_sub(self.seen.indirects),
        };
        self.events.push(Ev::Submit { queue, from: self.listed, to: lists_so_far, ops });
        self.listed = lists_so_far;
        self.seen = ops_so_far;
        self.events.extend(writes.iter().map(|&(address, value)| Ev::LabelWrite { queue, address, value }));
    }

    pub(crate) fn signal(&mut self, queue: u64, kind: u32, fence: u64, value: u64) {
        self.queue(queue, kind);
        self.events.push(Ev::Signal { queue, fence, value });
    }

    /// A queue's fence wait, at its place in that queue's order (once per wait).
    pub(crate) fn wait(&mut self, queue: u64, kind: u32, fence: u64, value: u64, forced: bool) {
        self.queue(queue, kind);
        self.events.push(Ev::Wait { queue, fence, value, forced });
    }

    /// `ID3D12Fence::Signal` from the CPU: no GPU work to wait behind.
    pub(crate) fn cpu_signal(&mut self, fence: u64, value: u64) {
        let v = self.floor.entry(fence).or_insert(0);
        *v = (*v).max(value);
    }

    /// Replays the frame on two serial engines. `list_us`: GPU µs per list number.
    pub(crate) fn schedule(&self, list_us: &HashMap<u32, f64>) -> Schedule {
        let mut s = Schedule::default();
        let mut free = [0f64; 2];
        let mut ready: HashMap<u64, f64> = HashMap::default();
        // Per fence / address: (value, time on the clock, queue), in recording order.
        type Marks = HashMap<u64, Vec<(u64, f64, u64)>>;
        let (mut fences, mut labels): (Marks, Marks) = Default::default();
        let kind_of = |q: u64| self.kinds.get(&q).copied().unwrap_or(u32::MAX);
        for ev in &self.events {
            let line = match *ev {
                Ev::Submit { queue, from, to, ops } => {
                    let kind = kind_of(queue);
                    let ms: f64 = (from + 1..=to).filter_map(|l| list_us.get(&l)).sum::<f64>() / 1e3;
                    let engine = usize::from(kind == COMPUTE_KIND);
                    let start = free[engine].max(ready.get(&queue).copied().unwrap_or(0.0));
                    free[engine] = start + ms;
                    ready.insert(queue, start + ms);
                    s.serial_ms += ms;
                    if engine == 1 {
                        s.compute_ms += ms;
                    }
                    let k = s.by_kind.entry(kind).or_default();
                    k.submits += 1;
                    k.lists += u64::from(to - from);
                    k.ops.dispatches += ops.dispatches;
                    k.ops.draws += ops.draws;
                    k.ops.indirects += ops.indirects;
                    k.ms += ms;
                    format!("submit q={queue:#x} kind={kind} lists={}..={to} dispatches={} draws={} indirects={} at {start:.2}..{:.2} ms", from + 1, ops.dispatches, ops.draws, ops.indirects, start + ms)
                }
                Ev::Signal { queue, fence, value } => {
                    let at = ready.get(&queue).copied().unwrap_or(0.0);
                    s.signals += 1;
                    fences.entry(fence).or_default().push((value, at, queue));
                    format!("signal q={queue:#x} kind={} fence={fence:#x} value={value} at {at:.2} ms", kind_of(queue))
                }
                Ev::Wait { queue, fence, value, forced } => {
                    s.fence_waits += 1;
                    s.forced_waits += u64::from(forced);
                    // INVARIANT (#264): a value reached before the frame (or by the CPU) must not
                    // bind to this frame's later signal of a higher value.
                    let by = if self.floor.get(&fence).is_some_and(|&v| v >= value) {
                        None
                    } else {
                        fences.get(&fence).and_then(|v| v.iter().find(|m| m.0 >= value)).copied()
                    };
                    let from = match by {
                        Some((_, at, q)) => {
                            s.cross_fence_waits += u64::from(q != queue);
                            let t = ready.entry(queue).or_insert(0.0);
                            *t = t.max(at);
                            format!("q={q:#x} at {at:.2} ms")
                        }
                        None => {
                            s.external_fence_waits += 1;
                            "outside the frame".to_owned()
                        }
                    };
                    format!("wait q={queue:#x} kind={} fence={fence:#x} value={value} forced={forced} met by {from}", kind_of(queue))
                }
                Ev::LabelWrite { queue, address, value } => {
                    let at = ready.get(&queue).copied().unwrap_or(0.0);
                    labels.entry(address).or_default().push((value, at, queue));
                    continue;
                }
                Ev::LabelWait { queue, wait } => {
                    s.label_waits += 1;
                    let mask = if wait.wide { u64::MAX } else { 0xFFFF_FFFF };
                    // Only "equal" (3) and "greater or equal" (7) name the write they wait for; an
                    // exact value keeps an old counter value from binding to this frame's writes.
                    let by = matches!(wait.op, 3 | 7)
                        .then(|| labels.get(&wait.address).and_then(|v| v.iter().find(|m| m.0 & mask == wait.value & mask)))
                        .flatten()
                        .copied();
                    match by {
                        Some((_, at, q)) => {
                            s.cross_label_waits += u64::from(q != queue);
                            let t = ready.entry(queue).or_insert(0.0);
                            *t = t.max(at);
                            if q == queue {
                                continue;
                            }
                            format!("label_wait q={queue:#x} kind={} address={:#x} value={:#x} met by q={q:#x} at {at:.2} ms", kind_of(queue), wait.address, wait.value)
                        }
                        None => {
                            s.external_label_waits += 1;
                            continue;
                        }
                    }
                }
            };
            if s.lines.len() < EVENT_LINES {
                s.lines.push(line);
            }
        }
        s.split_ms = free[0].max(free[1]);
        s
    }

    /// The report's lines, for `gpu_prof_report`. `truncated`: the mark pool filled, so later lists
    /// have no time.
    pub(crate) fn report(&self, list_us: &HashMap<u32, f64>, truncated: bool) -> Vec<String> {
        if self.events.is_empty() {
            return vec![];
        }
        let s = self.schedule(list_us);
        let mut out = vec![];
        for (&kind, k) in &s.by_kind {
            let name = match kind {
                0 => "direct",
                COMPUTE_KIND => "compute",
                3 => "copy",
                _ => "other",
            };
            out.push(format!(
                "gpuprof queue kind={kind} ({name}): submits={} lists={} dispatches={} draws={} indirects={} gpu={:.2} ms",
                k.submits, k.lists, k.ops.dispatches, k.ops.draws, k.ops.indirects, k.ms
            ));
        }
        out.push(format!(
            "gpuprof queue_sync: signals={} fence_waits={} cross_queue={} external={} forced_at_present={} label_waits={} label_cross_queue={} label_external={}",
            s.signals, s.fence_waits, s.cross_fence_waits, s.external_fence_waits, s.forced_waits, s.label_waits, s.cross_label_waits, s.external_label_waits
        ));
        out.push(format!(
            "gpuprof async_overlap: serial={:.2} ms two_queue={:.2} ms overlap={:.2} ms compute={:.2} ms bound={:.2} ms kill_switch={KILL_SWITCH_MS:.2} ms truncated={truncated} verdict={}",
            s.serial_ms,
            s.split_ms,
            s.overlap_ms(),
            s.compute_ms,
            s.bound_ms(),
            s.verdict()
        ));
        out.extend(s.lines.iter().map(|l| format!("gpuprof queue_event {l}")));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GFX: u64 = 0x10;
    const CS: u64 = 0x20;
    const FENCE_G: u64 = 0xf0;
    const FENCE_C: u64 = 0xf1;

    /// Builds a census where submission `i` is list `i + 1`, `ms[i]` long.
    struct B {
        c: QueueCensus,
        us: HashMap<u32, f64>,
        lists: u32,
        ops: Ops,
    }

    impl B {
        fn new() -> B {
            B { c: QueueCensus::default(), us: HashMap::default(), lists: 0, ops: Ops::default() }
        }

        fn run_with(&mut self, queue: u64, ms: f64, waits: &[LabelWait], writes: &[(u64, u64)]) {
            self.lists += 1;
            self.us.insert(self.lists, ms * 1e3);
            self.ops.dispatches += 1;
            self.c.submit(queue, Self::kind(queue), self.lists, self.ops, waits, writes);
        }

        fn run(&mut self, queue: u64, ms: f64) {
            self.run_with(queue, ms, &[], &[]);
        }

        fn kind(queue: u64) -> u32 {
            if queue == CS { COMPUTE_KIND } else { 0 }
        }

        fn signal(&mut self, queue: u64, fence: u64, value: u64) {
            self.c.signal(queue, Self::kind(queue), fence, value);
        }

        fn wait(&mut self, queue: u64, fence: u64, value: u64) {
            self.c.wait(queue, Self::kind(queue), fence, value, false);
        }

        fn s(&self) -> Schedule {
            self.c.schedule(&self.us)
        }
    }

    #[test]
    fn unfenced_compute_overlaps_graphics_fully() {
        let mut b = B::new();
        b.run(GFX, 10.0);
        b.run(CS, 4.0);
        let s = b.s();
        assert_eq!((s.serial_ms, s.split_ms, s.overlap_ms(), s.bound_ms()), (14.0, 10.0, 4.0, 4.0));
        assert_eq!(s.by_kind[&COMPUTE_KIND].ops.dispatches, 1);
        assert_eq!(s.by_kind[&0].lists, 1);
        assert!(s.verdict().starts_with("candidate"));
    }

    /// Graphics hands over to compute and waits for it: a second queue saves nothing.
    #[test]
    fn a_ping_pong_of_fences_leaves_no_overlap() {
        let mut b = B::new();
        b.run(GFX, 10.0);
        b.signal(GFX, FENCE_G, 1);
        b.wait(CS, FENCE_G, 1);
        b.run(CS, 5.0);
        b.signal(CS, FENCE_C, 1);
        b.wait(GFX, FENCE_C, 1);
        b.run(GFX, 8.0);
        let s = b.s();
        assert_eq!((s.overlap_ms(), s.bound_ms(), s.cross_fence_waits), (0.0, 5.0, 2));
        assert!(s.verdict().contains("title waits serialize"));
    }

    /// Compute kicked by a signal runs beside the graphics work until graphics waits for it.
    #[test]
    fn overlap_is_the_graphics_work_between_the_kick_and_the_join() {
        let mut b = B::new();
        b.run(GFX, 2.0);
        b.signal(GFX, FENCE_G, 1);
        b.wait(CS, FENCE_G, 1);
        b.run(CS, 6.0);
        b.signal(CS, FENCE_C, 1);
        b.run(GFX, 4.0);
        b.wait(GFX, FENCE_C, 1);
        b.run(GFX, 3.0);
        let s = b.s();
        assert_eq!((s.serial_ms, s.split_ms, s.overlap_ms()), (15.0, 11.0, 4.0));
    }

    /// A wait for last frame's value is not held by this frame's later signal of the same fence.
    #[test]
    fn a_value_reached_before_the_frame_holds_nothing_back() {
        let mut b = B::new();
        let mut floor: HashMap<u64, u64> = HashMap::default();
        floor.insert(FENCE_G, 7);
        b.c.start(floor, Ops::default());
        b.run(GFX, 10.0);
        b.signal(GFX, FENCE_G, 8);
        b.wait(CS, FENCE_G, 7);
        b.run(CS, 5.0);
        let s = b.s();
        assert_eq!((s.overlap_ms(), s.external_fence_waits, s.cross_fence_waits), (5.0, 1, 0));

        // The CPU's signal counts the same way.
        b.c.cpu_signal(FENCE_C, 3);
        b.wait(CS, FENCE_C, 3);
        assert_eq!(b.s().external_fence_waits, 2);
    }

    #[test]
    fn memory_value_waits_bind_to_the_write_of_that_value() {
        let at = 0x1000;
        let wait = |value| LabelWait { address: at, op: 7, value, wide: false };
        let mut b = B::new();
        b.run_with(GFX, 10.0, &[], &[(at, 5)]);
        b.run_with(CS, 5.0, &[wait(5)], &[]);
        let s = b.s();
        assert_eq!((s.overlap_ms(), s.label_waits, s.cross_label_waits), (0.0, 1, 1));

        // An older value is met already: it must not wait behind this frame's write.
        let mut b = B::new();
        b.run_with(GFX, 10.0, &[], &[(at, 5)]);
        b.run_with(CS, 5.0, &[wait(4)], &[]);
        let s = b.s();
        assert_eq!((s.overlap_ms(), s.external_label_waits, s.cross_label_waits), (5.0, 1, 0));
    }

    #[test]
    fn small_compute_work_is_below_the_kill_switch_and_ops_are_deltas() {
        let mut b = B::new();
        b.c.start(HashMap::default(), Ops { dispatches: 100, draws: 50, indirects: 7 });
        b.ops = Ops { dispatches: 100, draws: 50, indirects: 7 };
        b.run(GFX, 20.0);
        b.run(CS, 1.5);
        let s = b.s();
        assert_eq!(s.by_kind[&0].ops, Ops { dispatches: 1, draws: 0, indirects: 0 });
        assert!(s.verdict().contains("even with no waits"));
        let lines = b.c.report(&b.us, false);
        assert!(lines.iter().any(|l| l.starts_with("gpuprof queue kind=2 (compute): submits=1 lists=1")), "{lines:#?}");
        assert!(lines.iter().any(|l| l.starts_with("gpuprof async_overlap: serial=21.50 ms two_queue=20.00 ms overlap=1.50 ms")), "{lines:#?}");
        assert!(QueueCensus::default().report(&b.us, false).is_empty());
    }
}

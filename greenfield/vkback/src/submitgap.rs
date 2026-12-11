//! Graphics-queue idle time between submissions in steady frames (`#258`, `VKB_LAT`).
//!
//! Owned by `vkback-live`: `VulkanBackend::lat_collect` feeds it the GPU start/end timestamps that
//! `flush_held` brackets every held submission with, in submission order, and the 60-present
//! telemetry window takes one line from it. Unlike `gpuprof`'s `inter_cb_gap` (one frame, drained
//! first, lists recorded serially) it perturbs neither the queue depth nor the parallel list path.
//! "Idle" is queue time inside no stamped submission: host starvation, waits on other queues or
//! sparse binds, and the unstamped present blit. It therefore also includes waits on async compute
//! fills and the time of non-batched / `one_shot` submits, none of which is stamped.

/// A gap at least this long is counted on its own.
const LONG_GAP_NS: f64 = 1e6;

/// Busy and idle time of the stamped submissions since the last line.
#[derive(Default)]
pub(crate) struct QueueIdle {
    /// Nanoseconds per timestamp tick (`lat_init`).
    pub(crate) period_ns: f64,
    /// End of the latest submission seen; kept across lines so a gap between windows counts.
    last_end: Option<u64>,
    busy: u64,
    idle: u64,
    longest: u64,
    long_gaps: u64,
    submissions: u64,
}

impl QueueIdle {
    /// Adds one submission's `(start, end)` ticks. Callers pass submissions in queue order; the
    /// spans may overlap (a `TOP_OF_PIPE` start is written while the one before still runs), so
    /// busy time is their union.
    pub(crate) fn add(&mut self, start: u64, end: u64) {
        if end < start {
            return;
        }
        self.submissions += 1;
        match self.last_end {
            Some(last) if start > last => {
                let gap = start - last;
                self.idle += gap;
                self.busy += end - start;
                self.longest = self.longest.max(gap);
                if gap as f64 * self.period_ns >= LONG_GAP_NS {
                    self.long_gaps += 1;
                }
            }
            Some(last) => self.busy += end.saturating_sub(last),
            None => self.busy += end - start,
        }
        self.last_end = Some(self.last_end.map_or(end, |last| last.max(end)));
    }

    /// The line for the `frames` presents since the last one, and a fresh window. `None` when no
    /// submission was stamped (`VKB_LAT` off).
    pub(crate) fn take_line(&mut self, frames: usize) -> Option<String> {
        if self.submissions == 0 || frames == 0 {
            return None;
        }
        let ms = |ticks: u64| ticks as f64 * self.period_ns * 1e-6;
        let (busy, idle) = (ms(self.busy), ms(self.idle));
        let line = format!(
            "gpu queue since the last line: {} stamped submissions over {frames} frames; busy {:.2} ms/frame, idle {:.2} ms/frame ({:.1} %); {} gaps of 1 ms or more, longest {:.2} ms",
            self.submissions,
            busy / frames as f64,
            idle / frames as f64,
            100.0 * idle / (busy + idle).max(f64::MIN_POSITIVE),
            self.long_gaps,
            ms(self.longest),
        );
        *self = QueueIdle { period_ns: self.period_ns, last_end: self.last_end, ..Default::default() };
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::QueueIdle;

    /// One tick is one microsecond.
    fn meter() -> QueueIdle {
        QueueIdle { period_ns: 1000.0, ..Default::default() }
    }

    #[test]
    fn overlapping_and_nested_submissions_are_one_busy_span_258() {
        let mut m = meter();
        m.add(0, 4000);
        m.add(3000, 9000);
        m.add(5000, 8000);
        assert_eq!((m.busy, m.idle, m.long_gaps), (9000, 0, 0));
    }

    #[test]
    fn gaps_between_submissions_are_idle_and_long_ones_counted_258() {
        let mut m = meter();
        m.add(0, 2000);
        m.add(2500, 3000); // 0.5 ms gap
        m.add(8000, 9000); // 5 ms gap
        assert_eq!((m.busy, m.idle, m.long_gaps, m.longest), (3500, 5500, 1, 5000));
        let line = m.take_line(2).unwrap();
        assert!(line.contains("3 stamped submissions over 2 frames"), "{line}");
        assert!(line.contains("busy 1.75 ms/frame, idle 2.75 ms/frame (61.1 %)"), "{line}");
        assert!(line.contains("1 gaps of 1 ms or more, longest 5.00 ms"), "{line}");
    }

    #[test]
    fn a_gap_spanning_two_windows_counts_in_the_second_258() {
        let mut m = meter();
        m.add(0, 1000);
        assert!(m.take_line(1).is_some());
        assert!(m.take_line(1).is_none(), "nothing stamped since");
        m.add(4000, 5000);
        assert_eq!((m.busy, m.idle), (1000, 3000));
    }

    #[test]
    fn an_unwritten_or_wrapped_pair_is_left_out_258() {
        let mut m = meter();
        m.add(500, 100);
        assert!(m.take_line(1).is_none());
    }
}

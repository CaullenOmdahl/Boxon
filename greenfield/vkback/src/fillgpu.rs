//! Latency trace (`VKB_LAT`, owner and removal condition in `lat.rs`): the GPU time of the texture
//! fills. Timestamps before and after the fill phases of each setup job (`take_setup`), read once
//! the timeline passes the job's serial. The profile line then shows "gpu: texture fills" (GPU ms,
//! count = fills), so a fill's share of the GPU time per present is measured, not guessed
//! (streaming agent, 2026-11-27: the cell's dip and its settled state are GPU-bound).

use crate::VulkanBackend;
use ash::vk;

/// Query pairs in flight at most (a setup job is one pair).
const PAIRS: u32 = 1024;

#[derive(Default)]
pub(crate) struct FillClock {
    pool: vk::QueryPool,
    next: u32,
    /// (serial, first query, fills) not read yet.
    pending: Vec<(u64, u32, u32)>,
    period_ns: f64,
}

impl VulkanBackend {
    /// Before the fill phases of a setup job recorded into `cb` (with `fills` fills): the first
    /// timestamp. Returns the query pair, or None when the trace is off.
    pub(crate) fn fill_clock_start(&mut self, cb: vk::CommandBuffer) -> Option<u32> {
        if !crate::lat::on() {
            return None;
        }
        if self.res.fill_clock.pool == vk::QueryPool::null() {
            let pool = unsafe { self.d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(PAIRS * 2), None) }.ok()?;
            self.res.fill_clock.pool = pool;
            self.res.fill_clock.period_ns = f64::from(unsafe { self.d.instance.get_physical_device_properties(self.d.phys) }.limits.timestamp_period);
        }
        // All pairs in flight: this job goes untimed (counted, so the share is not silently low).
        if self.res.fill_clock.pending.len() as u32 >= PAIRS {
            self.pf_count("gpu: texture fills not timed (all query pairs in flight)");
            return None;
        }
        let q = (self.res.fill_clock.next % PAIRS) * 2;
        self.res.fill_clock.next += 1;
        unsafe {
            self.vk.cmd_reset_query_pool(cb, self.res.fill_clock.pool, q, 2);
            self.vk.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.res.fill_clock.pool, q);
        }
        Some(q)
    }

    /// After the fill phases: the second timestamp; the job's serial is the next one (`take_setup`'s
    /// callers number the submission right after it).
    pub(crate) fn fill_clock_end(&mut self, cb: vk::CommandBuffer, q: u32, fills: u32) {
        unsafe { self.vk.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.res.fill_clock.pool, q + 1) };
        self.res.fill_clock.pending.push((self.sync.serial + 1, q, fills));
    }

    /// The timed jobs the timeline has passed (`done`) into the profile.
    pub(crate) fn fill_clock_collect(&mut self, done: u64) {
        if self.res.fill_clock.pending.is_empty() {
            return;
        }
        let (pool, period) = (self.res.fill_clock.pool, self.res.fill_clock.period_ns);
        let mut read = vec![];
        self.res.fill_clock.pending.retain(|&(serial, q, fills)| {
            if serial > done {
                return true;
            }
            let mut r = [0u64; 2];
            if unsafe { self.d.dev.get_query_pool_results(pool, q, &mut r, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                read.push((r[1].saturating_sub(r[0]), fills));
            }
            false
        });
        for (ticks, fills) in read {
            let d = std::time::Duration::from_nanos((ticks as f64 * period) as u64);
            for _ in 1..fills {
                self.pf_count("gpu: texture fills (detile + copies, GPU time)");
            }
            self.pf_add("gpu: texture fills (detile + copies, GPU time)", d);
        }
    }
}

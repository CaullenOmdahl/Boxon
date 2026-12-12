//! Frame pacing (hybrid sleep+spin limiter) and the ultrawide present rectangle. (HDR10 surface
//! selection moved to `hdr.rs`, #217; the raw `VKB_HDR10` toggle it read is gone: `BOXON_HDR`.)

#[derive(Default)]
pub(crate) struct FramePacer {
    last: Option<std::time::Instant>,
}

impl FramePacer {
    /// Hybrid sleep+spin frame limiter: sleeps until 1.5 ms before the target interval and
    /// spin-waits the tail for low-jitter frame pacing.
    ///
    /// // INVARIANT (#218): Round `1_000_000_000 / fps_limit` to the nearest nanosecond
    /// // (`60 Hz -> 16_666_667 ns`) so host `FramePacer` and guest `boxon-gpu-vk::frame` stay
    /// // phase-aligned without `16.667 ms` (`59.9988 Hz`) rounding drift.
    pub(crate) fn pace(&mut self, fps_limit: u32) {
        if fps_limit == 0 || fps_limit == u32::MAX {
            self.last = Some(std::time::Instant::now());
            return;
        }
        let f = u64::from(fps_limit);
        let interval = std::time::Duration::from_nanos((1_000_000_000 + f / 2) / f);
        if let Some(prev) = self.last {
            let target = prev + interval;
            let now = std::time::Instant::now();
            if target > now {
                let rem = target - now;
                let spin_margin = std::time::Duration::from_micros(1500);
                if rem > spin_margin {
                    std::thread::sleep(rem - spin_margin);
                }
                while std::time::Instant::now() < target {
                    std::hint::spin_loop();
                }
            }
        }
        self.last = Some(std::time::Instant::now());
    }
}

pub(crate) fn ultrawide_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::envc!("VKB_ULTRAWIDE").is_ok_and(|v| v == "1"))
}

/// Computes `(ox, oy, bw, bh)` destination rectangle in window pixels (`ew` x `eh`),
/// filling native ultrawide (>16:9) viewports when `ultrawide` is enabled or letterboxing 16:9.
pub(crate) fn present_rect(ew: u32, eh: u32, src_w: u32, src_h: u32, ultrawide: bool) -> (i32, i32, i32, i32) {
    if ultrawide && (ew as f32 / eh.max(1) as f32) > (16.0 / 9.0 + 0.05) {
        return (0, 0, ew as i32, eh as i32);
    }
    let (ww, wh) = (ew as f32, eh as f32);
    let s = (ww / src_w.max(1) as f32).min(wh / src_h.max(1) as f32);
    let (bw, bh) = (((src_w as f32 * s) as i32).max(1), ((src_h as f32 * s) as i32).max(1));
    let (ox, oy) = ((ww as i32 - bw) / 2, (wh as i32 - bh) / 2);
    (ox, oy, bw, bh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ultrawide_helper_matches_expected_modes() {
        let lb = present_rect(3440, 1440, 2560, 1440, false);
        assert_eq!(lb, (440, 0, 2560, 1440));
        let uw = present_rect(3440, 1440, 2560, 1440, true);
        assert_eq!(uw, (0, 0, 3440, 1440));
        assert_eq!(present_rect(2560, 1440, 2560, 1440, true), (0, 0, 2560, 1440));

    }

    #[test]
    fn hybrid_frame_pacer_caps_and_allows_uncapped() {
        let mut pacer = FramePacer::default();
        let t0 = std::time::Instant::now();
        pacer.pace(0);
        pacer.pace(0);
        assert!(t0.elapsed() < std::time::Duration::from_millis(5));

        pacer.pace(200);
        let t1 = std::time::Instant::now();
        pacer.pace(200);
        let dt = t1.elapsed();
        assert!(dt >= std::time::Duration::from_millis(4), "paced interval too short: {dt:?}");
    }
}

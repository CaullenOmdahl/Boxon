//! Frame-paced clock and draw-count telemetry shared across GPU backends and HLE input replay.

use std::sync::atomic::{AtomicU64, Ordering};

static PRESENTED_FRAMES: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME_DRAWS: AtomicU64 = AtomicU64::new(0);
static MAX_FRAME_DRAWS: AtomicU64 = AtomicU64::new(0);

/// Records a presented frame along with the number of host draws executed during that frame.
/// Returns the new total count of presented frames.
pub fn note_present(frame_draws: u64) -> u64 {
    LAST_FRAME_DRAWS.store(frame_draws, Ordering::Relaxed);
    MAX_FRAME_DRAWS.fetch_max(frame_draws, Ordering::Relaxed);
    PRESENTED_FRAMES.fetch_add(1, Ordering::AcqRel) + 1
}

/// Total frames presented across whichever GPU backend is active.
pub fn presented_frames() -> u64 {
    PRESENTED_FRAMES.load(Ordering::Acquire)
}

/// Host draws executed in the most recently presented frame.
pub fn last_frame_draws() -> u64 {
    LAST_FRAME_DRAWS.load(Ordering::Relaxed)
}

/// Maximum host draws observed in any single presented frame so far.
pub fn max_frame_draws() -> u64 {
    MAX_FRAME_DRAWS.load(Ordering::Relaxed)
}

/// Resets the shared frame counters (for isolated unit tests).
pub fn reset_for_test() {
    PRESENTED_FRAMES.store(0, Ordering::Release);
    LAST_FRAME_DRAWS.store(0, Ordering::Relaxed);
    MAX_FRAME_DRAWS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_present_tracks_frames_and_peak_draws() {
        reset_for_test();
        assert_eq!(presented_frames(), 0);
        assert_eq!(note_present(12), 1);
        assert_eq!(last_frame_draws(), 12);
        assert_eq!(max_frame_draws(), 12);

        assert_eq!(note_present(4), 2);
        assert_eq!(presented_frames(), 2);
        assert_eq!(last_frame_draws(), 4);
        assert_eq!(max_frame_draws(), 12);

        assert_eq!(note_present(400), 3);
        assert_eq!(max_frame_draws(), 400);
    }
}

//! Hotkeys while playing: the one place that maps keys to actions.
//!
//! The PE side's input poll thread (boxon-hle gameinput `Hub::poll`) sends every F1-F12 key that goes
//! down (`OP_LIVE_HOTKEY`, [`key`]): a key in the active window (any run, play or agent; the old KDE F9 global
//! shortcut was removed 2026-11-29), or a `BOXON_KEYS_FILE` line (`F9`). [`key`] only counts a request (an atomic add); the renderer takes it at its next
//! present ([`take`]), so nothing here runs on the title's threads.
//!
//! Actions:
//! - **F9 = mark** (f9cap, user 2026-11-29: "timestamp and capture a glitch while playing"): at the next
//!   present, one line in vk.log and log.txt (`vkback mark N: ...`: wall clock, run time, title present
//!   number); a screenshot of that frame as shown (`<VKB_LIVE_SHOT>-markN.png`), through the one
//!   screenshot path (present/shot.rs: the copy rides in the frame's own present submission, the
//!   `vkback-shot`/`vkback-shotio` threads convert and write it once a later present finds its fence
//!   done; rule 31: no wait, no file access on the renderer or present thread); and a RenderDoc capture
//!   of the next frame when its layer is loaded (live.rs).
//!   A mark that finds no free readback buffer gets no screenshot (said in its line).
//!
//! The overlay layer (the roadmap) can show marks later; new actions go into [`BINDINGS`].
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a hotkey does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Mark,
    ToggleOverlay,
    ToggleControlLegend,
}
const ACTIONS: usize = 3;

/// Key (Windows virtual-key code) -> action, with the key's name for the log.
pub const BINDINGS: &[(u32, Action, &str)] = &[
    (0x77, Action::ToggleControlLegend, "F8"),
    (0x78, Action::Mark, "F9"),
    (0x79, Action::ToggleOverlay, "F10"),
];

/// Requests per action not taken yet, and keys that came with no binding.
static PENDING: [AtomicU32; ACTIONS] = [AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0)];
static UNBOUND: AtomicU64 = AtomicU64::new(0);

/// A key went down (PE side, `OP_LIVE_HOTKEY`). Any thread; never waits.
pub fn key(vk: u32) {
    match BINDINGS.iter().find(|b| b.0 == vk) {
        Some(&(_, a, _)) => {
            PENDING[a as usize].fetch_add(1, Relaxed);
            match a {
                Action::ToggleOverlay => {
                    // INVARIANT (#515): F10 is a keyboard hotkey, so tag the toggle with
                    // keyboard origin so the Quick Menu immediately renders keycap hints.
                    crate::config_overlay::toggle_with_origin(true);
                }
                Action::ToggleControlLegend => {
                    crate::config_overlay::toggle_control_legend();
                }
                Action::Mark => {}
            }
        }
        None => {
            UNBOUND.fetch_add(1, Relaxed);
        }
    }
}

/// The requests for `a` since the last call (0: none).
pub fn take(a: Action) -> u32 {
    PENDING[a as usize].swap(0, Relaxed)
}

/// Keys pressed that have no action (for the mark line).
pub fn unbound() -> u64 {
    UNBOUND.load(Relaxed)
}

type Sink = Box<dyn Fn(&str) + Send + Sync>;
static SINK: OnceLock<Sink> = OnceLock::new();

/// Where the screenshot threads' lines go (vkback-unix: its `log_line`, vk.log and stderr).
pub fn set_sink(s: Sink) {
    let _ = SINK.set(s);
}

/// One line to vk.log (the screenshot threads, present/shot.rs; the `streambudget::report_line`
/// resolution line, residency.rs).
pub(crate) fn log(s: &str) {
    match SINK.get() {
        Some(f) => f(s),
        None => eprintln!("{s}"),
    }
}

/// At a present (live.rs): when F9 was pressed since the last one, the next mark's number and its line (wall
/// clock, time since the renderer's first mark check, title present `present`, time since that present
/// began, whether a RenderDoc capture starts). Several presses before one present make one mark.
pub fn mark_line(present: u64, frame_started: std::time::Instant, rdc: bool) -> Option<(u32, String)> {
    static MARKS: AtomicU32 = AtomicU32::new(0);
    static STARTED: OnceLock<std::time::Instant> = OnceLock::new();
    let started = *STARTED.get_or_init(std::time::Instant::now);
    let presses = take(Action::Mark);
    if presses == 0 {
        return None;
    }
    let n = MARKS.fetch_add(1, Relaxed) + 1;
    let line = format!(
        "vkback mark {n}: F9 at {} (renderer up {:.3} s), title present {present}, {:.1} ms into the frame; {}{}{}",
        wall_clock(),
        started.elapsed().as_secs_f64(),
        frame_started.elapsed().as_secs_f64() * 1e3,
        if rdc { "RenderDoc capture of this frame started" } else { "no RenderDoc capture (layer not loaded, or one under way)" },
        if presses > 1 { format!("; {presses} presses since the last present, one mark") } else { String::new() },
        match unbound() {
            0 => String::new(),
            u => format!("; F-keys without an action so far {u}"),
        },
    );
    Some((n, line))
}

/// The wall clock as local `HH:MM:SS.mmm` (what the user sees on the desktop clock).
pub fn wall_clock() -> String {
    #[cfg(unix)]
    {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let t = now.as_secs() as libc::time_t;
        // SAFETY: localtime_r writes only into `tm`.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        unsafe { libc::localtime_r(&t, &mut tm) };
        format!("{:02}:{:02}:{:02}.{:03}", tm.tm_hour, tm.tm_min, tm.tm_sec, now.subsec_millis())
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::SYSTEMTIME;
        use windows_sys::Win32::System::SystemInformation::GetLocalTime;
        let mut st: SYSTEMTIME = unsafe { std::mem::zeroed() };
        unsafe { GetLocalTime(&mut st) };
        format!("{:02}:{:02}:{:02}.{:03}", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f9_marks_and_other_keys_are_counted_unbound() {
        let before = unbound();
        take(Action::Mark);
        key(0x78);
        key(0x78);
        key(0x76);
        assert_eq!(take(Action::Mark), 2);
        assert_eq!(take(Action::Mark), 0);
        assert_eq!(unbound(), before + 1);
    }

    #[test]
    fn f8_toggles_control_legend_515() {
        let _guard = crate::config_overlay::tests::TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        crate::config_overlay::set_control_legend(false);
        take(Action::ToggleControlLegend);
        key(0x77);
        assert_eq!(take(Action::ToggleControlLegend), 1);
        assert!(crate::config_overlay::control_legend());
        key(0x77);
        assert!(!crate::config_overlay::control_legend());
    }

    #[test]
    fn every_action_has_one_key() {
        for (i, a) in BINDINGS.iter().enumerate() {
            assert!(BINDINGS[i + 1..].iter().all(|b| b.0 != a.0), "{} bound twice", a.2);
            assert!((a.1 as usize) < ACTIONS);
        }
    }

    #[test]
    fn f10_toggles_overlay() {
        let _guard = crate::config_overlay::tests::TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        crate::config_overlay::set_open(false);
        take(Action::ToggleOverlay);
        key(0x79);
        assert_eq!(take(Action::ToggleOverlay), 1);
        assert!(crate::config_overlay::is_open());
        key(0x79);
        assert!(!crate::config_overlay::is_open());
    }
}

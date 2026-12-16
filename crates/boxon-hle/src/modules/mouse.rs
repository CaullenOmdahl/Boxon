//! Raw Win32 mouse capture, airtight cursor lock/release, and ergonomic KB+M
//! hotkeys (`#515`).
//!
//! Ownership and dataflow:
//! * `lifecycle.rs` registers raw mouse input (`WM_INPUT`) on top-level title
//!   windows via [`register_raw_mouse`] and forwards mouse/focus/hotkey
//!   messages to [`handle_window_message`].
//! * Raw deltas accumulate tear-free in [`RAW_DELTAS`] (`AtomicPair`, 100 ms
//!   stale cutoff), wheel deltas in [`WHEEL_DELTAS`], and mouse buttons in
//!   [`MOUSE_BUTTONS`] (`MouseButtons`, hitch-safe 500 ms click-edge latch).
//! * `gameinput.rs`'s 8 ms poll thread drains one [`MouseSnapshot`] per tick via
//!   [`snapshot`] to feed both native `GameInputKindMouse` (`0x20`) and the
//!   virtual right-stick camera filter (`boxon_core::mouse_stick`).
//!
//! Threading:
//! * [`RAW_DELTAS`], [`WHEEL_DELTAS`], [`MOUSE_BUTTONS`], [`CURSOR_CAPTURED`],
//!   [`MANUAL_UNLOCK`], and [`SENSITIVITY_MILLI`] are lock-free atomics safe to
//!   access from the Win32 `window_proc` thread, the `gameinput` poll thread,
//!   and the crash/panic handler.
//! * `ClipCursor` / `ShowCursor` are Win32 UI calls; [`release_cursor`] is
//!   safe and idempotent to call from any exit path (`F10`, `F6`, `Alt+Tab` /
//!   `WM_KILLFOCUS`, `SC_CLOSE`, `end_title`, and crash/panic handlers).

use std::sync::{LazyLock, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Instant, SystemTime};

#[cfg(any(windows, test))]
use boxon_core::mouse_stick::{BTN_MOUSE1, BTN_MOUSE2};
#[cfg(windows)]
use boxon_core::mouse_stick::{BTN_MOUSE3, BTN_MOUSE4, BTN_MOUSE5};
use boxon_core::mouse_stick::{AtomicPair, MouseButtons, MouseStickConfig};

#[cfg(windows)]
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
#[cfg(windows)]
use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
#[cfg(windows)]
use windows_sys::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
    RegisterRawInputDevices,
};
#[cfg(windows)]
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

/// Per-poll snapshot drained from the Win32 raw mouse accumulators.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MouseSnapshot {
    /// Tear-free accumulated relative X counts since the previous poll.
    pub dx: i32,
    /// Tear-free accumulated relative Y counts since the previous poll.
    pub dy: i32,
    /// Accumulated horizontal wheel delta since the previous poll.
    pub wheel_x: i32,
    /// Accumulated vertical wheel delta since the previous poll.
    pub wheel_y: i32,
    /// Active + hitch-latched mouse buttons (`BTN_MOUSE1..BTN_MOUSE5`).
    pub buttons: u32,
    /// `true` while cursor is actively captured for camera look.
    pub captured: bool,
    /// Live sensitivity multiplier (adjustable via `[` / `]` hotkeys).
    pub sensitivity: f32,
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
static RAW_DELTAS: AtomicPair = AtomicPair::new();
static WHEEL_DELTAS: AtomicPair = AtomicPair::new();
static MOUSE_BUTTONS: MouseButtons = MouseButtons::new();
static CURSOR_CAPTURED: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static MANUAL_UNLOCK: AtomicBool = AtomicBool::new(false);
static SENSITIVITY_MILLI: AtomicU32 = AtomicU32::new(0);
static LAST_OVERLAY_CHECK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_OVERLAY_STAMP: Mutex<Option<(SystemTime, u64)>> = Mutex::new(None);

#[inline]
fn now_ms() -> u64 {
    EPOCH.elapsed().as_millis() as u64
}

/// Returns the active live sensitivity (initializing from `MouseStickConfig::from_env()`
/// on first read).
pub fn current_sensitivity() -> f32 {
    let raw = SENSITIVITY_MILLI.load(Ordering::Acquire);
    if raw != 0 {
        return raw as f32 / 1000.0;
    }
    let initial = MouseStickConfig::from_env().sensitivity;
    let milli = (initial * 1000.0).round().max(1.0) as u32;
    let _ = SENSITIVITY_MILLI.compare_exchange(0, milli, Ordering::AcqRel, Ordering::Acquire);
    milli as f32 / 1000.0
}

/// Steps live sensitivity by `-15%` or `+15%` and returns the new value.
pub fn step_live_sensitivity(increase: bool) -> f32 {
    let cur = current_sensitivity();
    let next = MouseStickConfig::step_sensitivity(cur, increase);
    let milli = (next * 1000.0).round().max(1.0) as u32;
    SENSITIVITY_MILLI.store(milli, Ordering::Release);
    let mut cfg = boxon_core::live_config::mouse_stick_config();
    cfg.sensitivity = next;
    boxon_core::live_config::apply_mouse_stick(cfg);
    next
}

/// Polls `~/.config/boxon/overlay.conf` at most once every 250 ms and applies any live
/// Quick Menu KB+M changes (`mouse_camera`, `mouse_sensitivity`, `mouse_ads_scale`,
/// `mouse_deadzone`, `mouse_curve`, `mouse_smoothing_ms`, `mouse_invert_y`, `sprint_mode`)
/// without requiring a restart (`#515`).
///
/// Returns `true` when `boxon_core::live_config::mouse_stick_config()` changed.
pub fn poll_live_overlay_config() -> bool {
    if cfg!(test) {
        return false;
    }
    let now = now_ms();
    let prev = LAST_OVERLAY_CHECK_MS.load(Ordering::Relaxed);
    if now.saturating_sub(prev) < 250 {
        return false;
    }
    if LAST_OVERLAY_CHECK_MS
        .compare_exchange(prev, now, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return false;
    }
    let Some(path) = boxon_core::live_config::overlay_conf_path() else {
        return false;
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return false;
    };
    let Ok(mtime) = meta.modified() else {
        return false;
    };
    let stamp = (mtime, meta.len());
    {
        let mut guard = LAST_OVERLAY_STAMP
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if *guard == Some(stamp) {
            return false;
        }
        *guard = Some(stamp);
    }
    let Ok(text) = std::fs::read_to_string(&path) else {
        return false;
    };
    let current = boxon_core::live_config::mouse_stick_config();
    let updated = boxon_core::live_config::parse_mouse_overlay_conf(&text, current);
    let mouse_changed = updated != current;
    if mouse_changed {
        // INVARIANT (#515): Keep `SENSITIVITY_MILLI` and `live_config` synchronized when Quick Menu
        // updates `overlay.conf`, and immediately release the cursor if `mouse_camera` turns off.
        let milli = (updated.sensitivity * 1000.0).round().max(1.0) as u32;
        SENSITIVITY_MILLI.store(milli, Ordering::Release);
        if !updated.enabled {
            release_cursor();
        }
        boxon_core::live_config::apply_mouse_stick(updated);
    }
    // INVARIANT (#540): Also reload `rumble_gain_db` from `overlay.conf` on the same poll tick so
    // mid-session Quick Menu Vibration mute/unmute updates `dualsense_output::Haptics::from_env()`.
    let cur_gain = boxon_core::live_config::haptics_gain_db();
    let new_gain = boxon_core::live_config::parse_haptics_overlay_conf(&text, cur_gain);
    let haptics_changed = (new_gain - cur_gain).abs() > 1e-4;
    if haptics_changed {
        boxon_core::live_config::apply_haptics_gain_db(new_gain);
    }
    mouse_changed || haptics_changed
}

/// Returns whether the cursor is currently captured for mouse camera look.
pub fn is_cursor_captured() -> bool {
    CURSOR_CAPTURED.load(Ordering::Acquire)
}

/// Drains one tear-free [`MouseSnapshot`] for the `gameinput` poll tick.
pub fn snapshot() -> MouseSnapshot {
    let now = now_ms();
    let (dx, dy) = RAW_DELTAS.drain(now);
    let (wheel_x, wheel_y) = WHEEL_DELTAS.drain(now);
    let buttons = MOUSE_BUTTONS.sample_and_drain(now);
    MouseSnapshot {
        dx,
        dy,
        wheel_x,
        wheel_y,
        buttons,
        captured: CURSOR_CAPTURED.load(Ordering::Acquire),
        sensitivity: current_sensitivity(),
    }
}

/// Immediately releases cursor clip/hide and clears all pending deltas and
/// button latches.
///
/// INVARIANT (#515): Must be called on `F10` / overlay open, `F6` manual
/// unlock, `WM_KILLFOCUS` / `Alt+Tab`, `SC_CLOSE`, `end_title`, and crash/panic
/// handlers so the desktop cursor is never trapped.
pub fn release_cursor() {
    let was_captured = CURSOR_CAPTURED.swap(false, Ordering::AcqRel);
    RAW_DELTAS.clear();
    WHEEL_DELTAS.clear();
    MOUSE_BUTTONS.clear();
    #[cfg(windows)]
    if was_captured {
        // SAFETY: `ClipCursor(null)` unclips unconditionally; `ShowCursor(1)`
        // restores visibility up to counter >= 0 (bounded loop avoids runaway).
        unsafe {
            wm::ClipCursor(std::ptr::null());
            for _ in 0..8 {
                if wm::ShowCursor(1) >= 0 {
                    break;
                }
            }
        }
    }
    #[cfg(not(windows))]
    let _ = was_captured;
}

/// Captures and hides the cursor inside `hwnd`'s client rectangle.
#[cfg(windows)]
fn capture_cursor(hwnd: HWND) {
    if hwnd.is_null() || boxon_core::live_config::is_overlay_open() {
        return;
    }
    if !boxon_core::live_config::mouse_stick_config().enabled {
        return;
    }
    let mut rect = RECT::default();
    // SAFETY: `hwnd` is a valid top-level window and `rect` is writable.
    unsafe {
        if wm::GetClientRect(hwnd, &mut rect) == 0 {
            return;
        }
        let mut tl = POINT {
            x: rect.left,
            y: rect.top,
        };
        let mut br = POINT {
            x: rect.right,
            y: rect.bottom,
        };
        if ClientToScreen(hwnd, &mut tl) == 0 || ClientToScreen(hwnd, &mut br) == 0 {
            return;
        }
        let clip = RECT {
            left: tl.x,
            top: tl.y,
            right: br.x,
            bottom: br.y,
        };
        wm::ClipCursor(&clip);
        if !CURSOR_CAPTURED.swap(true, Ordering::AcqRel) {
            for _ in 0..8 {
                if wm::ShowCursor(0) < 0 {
                    break;
                }
            }
        }
    }
}

/// Registers Win32 raw mouse input (`HID_USAGE_PAGE_GENERIC` / `MOUSE`) on
/// `hwnd` so `WM_INPUT` delivers unaccelerated relative counts.
#[cfg(windows)]
pub fn register_raw_mouse(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    let dev = RAWINPUTDEVICE {
        usUsagePage: 0x01, // HID_USAGE_PAGE_GENERIC
        usUsage: 0x02,     // HID_USAGE_GENERIC_MOUSE
        dwFlags: 0,        // focused foreground window only
        hwndTarget: hwnd,
    };
    // SAFETY: valid single-element `RAWINPUTDEVICE` descriptor.
    let ok = unsafe { RegisterRawInputDevices(&dev, 1, size_of::<RAWINPUTDEVICE>() as u32) };
    if ok == 0 {
        tracing::warn!("RegisterRawInputDevices(mouse) failed; raw mouse look unavailable");
    }
}

/// Raw mouse button flags from Win32 `RI_MOUSE_*`.
#[cfg(windows)]
const RI_MOUSE_LEFT_BUTTON_DOWN: u16 = 0x0001;
#[cfg(windows)]
const RI_MOUSE_LEFT_BUTTON_UP: u16 = 0x0002;
#[cfg(windows)]
const RI_MOUSE_RIGHT_BUTTON_DOWN: u16 = 0x0004;
#[cfg(windows)]
const RI_MOUSE_RIGHT_BUTTON_UP: u16 = 0x0008;
#[cfg(windows)]
const RI_MOUSE_MIDDLE_BUTTON_DOWN: u16 = 0x0010;
#[cfg(windows)]
const RI_MOUSE_MIDDLE_BUTTON_UP: u16 = 0x0020;
#[cfg(windows)]
const RI_MOUSE_BUTTON_4_DOWN: u16 = 0x0040;
#[cfg(windows)]
const RI_MOUSE_BUTTON_4_UP: u16 = 0x0080;
#[cfg(windows)]
const RI_MOUSE_BUTTON_5_DOWN: u16 = 0x0100;
#[cfg(windows)]
const RI_MOUSE_BUTTON_5_UP: u16 = 0x0200;
#[cfg(windows)]
const RI_MOUSE_WHEEL: u16 = 0x0400;
#[cfg(windows)]
const RI_MOUSE_HWHEEL: u16 = 0x0800;

/// Handles mouse capture, raw input, focus-loss release, `F6` manual cursor
/// toggle, and `[` / `]` live sensitivity hotkeys inside `lifecycle::window_proc`.
///
/// Returns `Some(lresult)` when the message was consumed and should not be
/// forwarded to the title's `window_proc`.
#[cfg(windows)]
pub fn handle_window_message(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> Option<LRESULT> {
    match message {
        wm::WM_KILLFOCUS | wm::WM_NCDESTROY => {
            release_cursor();
            None
        }
        wm::WM_ACTIVATEAPP if wparam == 0 => {
            release_cursor();
            None
        }
        wm::WM_LBUTTONDOWN => {
            if !boxon_core::live_config::is_overlay_open()
                && !MANUAL_UNLOCK.load(Ordering::Acquire)
                && !CURSOR_CAPTURED.load(Ordering::Acquire)
            {
                capture_cursor(hwnd);
            }
            None
        }
        wm::WM_KEYDOWN => {
            let is_repeat = (lparam & (1 << 30)) != 0;
            if is_repeat {
                return None;
            }
            // F6: manual cursor unlock/re-lock toggle (#515).
            if wparam == 0x75 {
                let unlocked = !MANUAL_UNLOCK.fetch_xor(true, Ordering::AcqRel);
                if unlocked {
                    release_cursor();
                    tracing::info!("mouse cursor unlocked (F6)");
                } else if !boxon_core::live_config::is_overlay_open() {
                    capture_cursor(hwnd);
                    tracing::info!("mouse cursor re-locked (F6)");
                }
                return Some(0);
            }
            // `[` (VK_OEM_4 = 0xDB) / `]` (VK_OEM_6 = 0xDD): live -15% / +15%
            // mouse sensitivity while captured and overlay is closed (#515).
            if (wparam == 0xDB || wparam == 0xDD)
                && CURSOR_CAPTURED.load(Ordering::Acquire)
                && !boxon_core::live_config::is_overlay_open()
            {
                let next = step_live_sensitivity(wparam == 0xDD);
                tracing::info!(sensitivity = next, "live mouse sensitivity adjusted");
                return Some(0);
            }
            None
        }
        wm::WM_INPUT => {
            if boxon_core::live_config::is_overlay_open() {
                return None;
            }
            let mut raw = RAWINPUT::default();
            let mut size = size_of::<RAWINPUT>() as u32;
            // SAFETY: `lparam` is the `HRAWINPUT` handle for `WM_INPUT`, `raw` is
            // sized for `RAWINPUT`, and `RAWINPUTHEADER` is exact.
            let copied = unsafe {
                GetRawInputData(
                    lparam as HRAWINPUT,
                    RID_INPUT,
                    (&raw mut raw).cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if copied == u32::MAX || raw.header.dwType != 0 {
                return None;
            }
            // SAFETY: `dwType == RIM_TYPEMOUSE (0)` guarantees the `mouse` union field.
            let m = unsafe { raw.data.mouse };
            let now = now_ms();
            // Only accumulate relative counts (MOUSE_MOVE_RELATIVE = bit 0 clear).
            if (m.usFlags & 0x01) == 0 && (m.lLastX != 0 || m.lLastY != 0) {
                RAW_DELTAS.add(m.lLastX, m.lLastY, now);
            }
            // SAFETY: `Anonymous` union fields are plain POD integers.
            let (flags, data) = unsafe {
                (
                    m.Anonymous.Anonymous.usButtonFlags,
                    m.Anonymous.Anonymous.usButtonData as i16,
                )
            };
            let mut down = 0u32;
            let mut up = 0u32;
            if flags & RI_MOUSE_LEFT_BUTTON_DOWN != 0 {
                down |= BTN_MOUSE1;
            }
            if flags & RI_MOUSE_LEFT_BUTTON_UP != 0 {
                up |= BTN_MOUSE1;
            }
            if flags & RI_MOUSE_RIGHT_BUTTON_DOWN != 0 {
                down |= BTN_MOUSE2;
            }
            if flags & RI_MOUSE_RIGHT_BUTTON_UP != 0 {
                up |= BTN_MOUSE2;
            }
            if flags & RI_MOUSE_MIDDLE_BUTTON_DOWN != 0 {
                down |= BTN_MOUSE3;
            }
            if flags & RI_MOUSE_MIDDLE_BUTTON_UP != 0 {
                up |= BTN_MOUSE3;
            }
            if flags & RI_MOUSE_BUTTON_4_DOWN != 0 {
                down |= BTN_MOUSE4;
            }
            if flags & RI_MOUSE_BUTTON_4_UP != 0 {
                up |= BTN_MOUSE4;
            }
            if flags & RI_MOUSE_BUTTON_5_DOWN != 0 {
                down |= BTN_MOUSE5;
            }
            if flags & RI_MOUSE_BUTTON_5_UP != 0 {
                up |= BTN_MOUSE5;
            }
            if down != 0 {
                MOUSE_BUTTONS.set_down(down, now);
            }
            if up != 0 {
                MOUSE_BUTTONS.set_up(up);
            }
            if flags & RI_MOUSE_WHEEL != 0 {
                WHEEL_DELTAS.add(0, i32::from(data), now);
            }
            if flags & RI_MOUSE_HWHEEL != 0 {
                WHEEL_DELTAS.add(i32::from(data), 0, now);
            }
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_cursor_clears_deltas_and_buttons_515() {
        let now = now_ms();
        RAW_DELTAS.add(12, -8, now);
        WHEEL_DELTAS.add(0, 120, now);
        MOUSE_BUTTONS.set_down(BTN_MOUSE1 | BTN_MOUSE2, now);
        CURSOR_CAPTURED.store(true, Ordering::Release);

        release_cursor();

        assert!(!is_cursor_captured());
        let snap = snapshot();
        assert_eq!(snap.dx, 0);
        assert_eq!(snap.dy, 0);
        assert_eq!(snap.wheel_x, 0);
        assert_eq!(snap.wheel_y, 0);
        assert_eq!(snap.buttons, 0);
    }

    #[test]
    fn live_sensitivity_steps_and_clamps_515() {
        SENSITIVITY_MILLI.store(1000, Ordering::Release);
        assert_eq!(step_live_sensitivity(true), 1.15);
        assert_eq!(step_live_sensitivity(false), 0.98);
        SENSITIVITY_MILLI.store(1000, Ordering::Release);
    }
}

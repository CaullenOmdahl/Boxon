//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first suspends it (its suspend
//! routines run, and it has a second to save) and then ends the process.
//! Closing the title's window does the same here; a new launch then starts
//! `boxon` again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

type Routine = extern "system" fn(quiesced: u8, context: *mut c_void);

/// Registration id, routine and context of each suspend routine.
static ROUTINES: Mutex<Vec<(usize, Routine, usize)>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<(usize, Routine, usize)>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    routines().push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("boxon.wndproc");

struct BorderlessState {
    hwnd: usize,
    active: bool,
    placement: wm::WINDOWPLACEMENT,
    style: u32,
    ex_style: u32,
    was_visible: bool,
    was_maximized: bool,
    restore_guard: Option<(RECT, std::time::Instant, i32, i32)>,
}

static TITLE_WINDOW: AtomicUsize = AtomicUsize::new(0);
static TITLE_WINDOWS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static TITLE_FULLSCREEN: Mutex<Option<BorderlessState>> = Mutex::new(None);

fn is_top_level_window(parent: HWND, style: u32) -> bool {
    parent.is_null() && (style & wm::WS_CHILD) == 0
}

fn is_top_level_hwnd(hwnd: HWND) -> bool {
    if hwnd.is_null() {
        return false;
    }
    // SAFETY: `hwnd` was validated non-null; `GetParent`/`GetWindowLongW` are safe queries.
    unsafe {
        let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
        wm::GetParent(hwnd).is_null() && (style & wm::WS_CHILD) == 0
    }
}

fn is_live_top_level_hwnd(hwnd: HWND) -> bool {
    if hwnd.is_null() {
        return false;
    }
    // SAFETY: `IsWindow` safely validates `hwnd` before `is_top_level_hwnd` queries it.
    unsafe { wm::IsWindow(hwnd) != 0 && is_top_level_hwnd(hwnd) }
}

fn window_has_caption(hwnd: usize) -> bool {
    if hwnd == 0 {
        return false;
    }
    if let Ok(guard) = TITLE_FULLSCREEN.lock()
        && let Some(state) = guard.as_ref()
        && state.hwnd == hwnd
        && state.active
    {
        return (state.style & wm::WS_CAPTION) != 0;
    }
    // SAFETY: `IsWindow` validates `hwnd` before querying `GWL_STYLE`.
    unsafe {
        let h = hwnd as HWND;
        wm::IsWindow(h) != 0 && ((wm::GetWindowLongW(h, wm::GWL_STYLE) as u32) & wm::WS_CAPTION) != 0
    }
}

fn register_title_window(hwnd: HWND) {
    let target = hwnd as usize;
    if target == 0 {
        return;
    }
    let mut windows = TITLE_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
    windows.retain(|&h| is_live_top_level_hwnd(h as HWND));
    if !windows.contains(&target) {
        windows.push(target);
    }
    let current = TITLE_WINDOW.load(Ordering::Acquire);
    let promote = current == 0
        || !is_live_top_level_hwnd(current as HWND)
        || (!window_has_caption(current) && window_has_caption(target));
    if promote {
        TITLE_WINDOW.store(target, Ordering::Release);
    }
}

fn unregister_title_window(hwnd: HWND) {
    let target = hwnd as usize;
    let mut windows = TITLE_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
    windows.retain(|&h| h != target && is_live_top_level_hwnd(h as HWND));
    if TITLE_WINDOW.load(Ordering::Acquire) == target {
        let next = windows
            .iter()
            .copied()
            .rev()
            .find(|&h| window_has_caption(h))
            .or_else(|| windows.last().copied())
            .unwrap_or(0);
        TITLE_WINDOW.store(next, Ordering::Release);
    }
}

fn resolve_title_window() -> usize {
    let current = TITLE_WINDOW.load(Ordering::Acquire);
    if current != 0 && is_live_top_level_hwnd(current as HWND) {
        return current;
    }
    let mut windows = TITLE_WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
    windows.retain(|&h| is_live_top_level_hwnd(h as HWND));
    let next = windows
        .iter()
        .copied()
        .rev()
        .find(|&h| window_has_caption(h))
        .or_else(|| windows.last().copied())
        .unwrap_or(0);
    TITLE_WINDOW.store(next, Ordering::Release);
    next
}

unsafe fn utf16_ptr_to_string(ptr: PCWSTR) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    // SAFETY: caller guarantees `ptr` points to a valid NUL-terminated UTF-16 string.
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
    }
}

fn to_wide_null(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn apply_dark_titlebar(hwnd: HWND) {
    use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
    let dark: i32 = 1;
    // SAFETY: `hwnd` is a valid top-level window handle and `dark` is a 4-byte `BOOL`.
    let hr = unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            (&raw const dark).cast(),
            size_of_val(&dark) as u32,
        )
    };
    if hr < 0 {
        // Fallback attribute 19 for pre-20H1 Windows 10 builds.
        // SAFETY: same as above with legacy DWM dark mode attribute id 19.
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                19,
                (&raw const dark).cast(),
                size_of_val(&dark) as u32,
            );
        }
    }
}

fn apply_window_icon(hwnd: HWND) {
    // SAFETY: queries current executable module and loads embedded icon resource ID 1 if linked.
    unsafe {
        let instance = GetModuleHandleW(std::ptr::null());
        if instance.is_null() {
            return;
        }
        let icon_res = 1usize as PCWSTR;
        let mut h_icon = wm::LoadImageW(
            instance,
            icon_res,
            wm::IMAGE_ICON,
            wm::GetSystemMetrics(wm::SM_CXICON),
            wm::GetSystemMetrics(wm::SM_CYICON),
            wm::LR_DEFAULTCOLOR,
        );
        if h_icon.is_null() {
            h_icon = wm::LoadIconW(instance, icon_res);
        }
        let h_icon_sm = wm::LoadImageW(
            instance,
            icon_res,
            wm::IMAGE_ICON,
            wm::GetSystemMetrics(wm::SM_CXSMICON),
            wm::GetSystemMetrics(wm::SM_CYSMICON),
            wm::LR_DEFAULTCOLOR,
        );
        if !h_icon.is_null() {
            wm::SendMessageW(
                hwnd,
                wm::WM_SETICON,
                wm::ICON_BIG as usize,
                h_icon as isize,
            );
        }
        let small = if !h_icon_sm.is_null() {
            h_icon_sm
        } else {
            h_icon
        };
        if !small.is_null() {
            wm::SendMessageW(
                hwnd,
                wm::WM_SETICON,
                wm::ICON_SMALL as usize,
                small as isize,
            );
        }
    }
}

fn toggle_title_borderless(hwnd: HWND) -> bool {
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    if !is_top_level_hwnd(hwnd) {
        return false;
    }
    let mut guard = TITLE_FULLSCREEN.lock().unwrap_or_else(|e| e.into_inner());
    let leaving = guard
        .as_ref()
        .is_some_and(|s| s.hwnd == hwnd as usize && s.active);
    if leaving {
        if let Some(state) = guard.as_mut() {
            // SAFETY: `hwnd` is a valid top-level window and `state` holds saved styles/placement.
            unsafe {
                if !state.was_visible {
                    let mut placement = state.placement;
                    let r = placement.rcNormalPosition;
                    if placement.showCmd != wm::SW_SHOWMAXIMIZED as u32
                        && !state.was_maximized
                        && r.right > r.left
                        && r.bottom > r.top
                    {
                        wm::SetWindowPos(
                            hwnd,
                            std::ptr::null_mut(),
                            r.left,
                            r.top,
                            r.right - r.left,
                            r.bottom - r.top,
                            wm::SWP_NOZORDER | wm::SWP_NOOWNERZORDER | wm::SWP_NOACTIVATE,
                        );
                    }
                    placement.showCmd = wm::SW_HIDE as u32;
                    wm::SetWindowLongW(hwnd, wm::GWL_STYLE, state.style as i32);
                    wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, state.ex_style as i32);
                    wm::SetWindowPlacement(hwnd, &placement);
                    wm::SetWindowPos(
                        hwnd,
                        std::ptr::null_mut(),
                        0,
                        0,
                        0,
                        0,
                        wm::SWP_NOMOVE
                            | wm::SWP_NOSIZE
                            | wm::SWP_NOZORDER
                            | wm::SWP_NOOWNERZORDER
                            | wm::SWP_FRAMECHANGED
                            | wm::SWP_NOACTIVATE,
                    );
                } else if state.was_maximized {
                    let mut placement = state.placement;
                    let r = placement.rcNormalPosition;
                    if r.right > r.left && r.bottom > r.top {
                        wm::SetWindowPos(
                            hwnd,
                            std::ptr::null_mut(),
                            r.left,
                            r.top,
                            r.right - r.left,
                            r.bottom - r.top,
                            wm::SWP_NOZORDER | wm::SWP_NOOWNERZORDER,
                        );
                    }
                    placement.showCmd = wm::SW_SHOWNORMAL as u32;
                    wm::SetWindowLongW(
                        hwnd,
                        wm::GWL_STYLE,
                        (state.style & !wm::WS_MAXIMIZE) as i32,
                    );
                    wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, state.ex_style as i32);
                    wm::SetWindowPlacement(hwnd, &placement);
                    wm::ShowWindow(hwnd, wm::SW_MAXIMIZE);
                    wm::SetWindowPos(
                        hwnd,
                        std::ptr::null_mut(),
                        0,
                        0,
                        0,
                        0,
                        wm::SWP_NOMOVE
                            | wm::SWP_NOSIZE
                            | wm::SWP_NOZORDER
                            | wm::SWP_NOOWNERZORDER
                            | wm::SWP_FRAMECHANGED,
                    );
                } else {
                    let r = state.placement.rcNormalPosition;
                    let has_rect = state.placement.showCmd != wm::SW_SHOWMAXIMIZED as u32
                        && r.right > r.left
                        && r.bottom > r.top;
                    if super::vk_hle::xmem::on_wine() {
                        let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
                        let mut mi = MONITORINFO {
                            cbSize: size_of::<MONITORINFO>() as u32,
                            ..std::mem::zeroed()
                        };
                        let (mon_w, mon_h) = if GetMonitorInfoW(mon, &mut mi) != 0 {
                            (
                                mi.rcMonitor.right - mi.rcMonitor.left,
                                mi.rcMonitor.bottom - mi.rcMonitor.top,
                            )
                        } else {
                            (
                                wm::GetSystemMetrics(wm::SM_CXSCREEN),
                                wm::GetSystemMetrics(wm::SM_CYSCREEN),
                            )
                        };
                        wm::SetWindowLongW(hwnd, wm::GWL_STYLE, state.style as i32);
                        wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, state.ex_style as i32);
                        wm::SetWindowPlacement(hwnd, &state.placement);
                        wm::SetWindowPos(
                            hwnd,
                            std::ptr::null_mut(),
                            0,
                            0,
                            0,
                            0,
                            wm::SWP_NOMOVE
                                | wm::SWP_NOSIZE
                                | wm::SWP_NOZORDER
                                | wm::SWP_NOOWNERZORDER
                                | wm::SWP_HIDEWINDOW,
                        );
                        if has_rect {
                            wm::SetWindowPos(
                                hwnd,
                                std::ptr::null_mut(),
                                r.left,
                                r.top,
                                r.right - r.left,
                                r.bottom - r.top,
                                wm::SWP_NOZORDER
                                    | wm::SWP_NOOWNERZORDER
                                    | wm::SWP_SHOWWINDOW
                                    | wm::SWP_FRAMECHANGED,
                            );
                            state.restore_guard = Some((
                                r,
                                std::time::Instant::now() + Duration::from_millis(750),
                                mon_w,
                                mon_h,
                            ));
                        } else {
                            wm::SetWindowPos(
                                hwnd,
                                std::ptr::null_mut(),
                                0,
                                0,
                                0,
                                0,
                                wm::SWP_NOMOVE
                                    | wm::SWP_NOSIZE
                                    | wm::SWP_NOZORDER
                                    | wm::SWP_NOOWNERZORDER
                                    | wm::SWP_SHOWWINDOW
                                    | wm::SWP_FRAMECHANGED,
                            );
                            state.restore_guard = None;
                        }
                    } else {
                        wm::SetWindowLongW(hwnd, wm::GWL_STYLE, state.style as i32);
                        wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, state.ex_style as i32);
                        if has_rect {
                            wm::SetWindowPos(
                                hwnd,
                                std::ptr::null_mut(),
                                r.left,
                                r.top,
                                r.right - r.left,
                                r.bottom - r.top,
                                wm::SWP_NOZORDER | wm::SWP_NOOWNERZORDER | wm::SWP_FRAMECHANGED,
                            );
                        } else {
                            wm::SetWindowPos(
                                hwnd,
                                std::ptr::null_mut(),
                                0,
                                0,
                                0,
                                0,
                                wm::SWP_NOMOVE
                                    | wm::SWP_NOSIZE
                                    | wm::SWP_NOZORDER
                                    | wm::SWP_NOOWNERZORDER
                                    | wm::SWP_FRAMECHANGED,
                            );
                        }
                        state.restore_guard = None;
                    }
                }
            }
            state.active = false;
        }
        boxon_core::live_config::set_borderless_state(false);
        return false;
    }

    // SAFETY: an all-zero `WINDOWPLACEMENT` is a valid value (plain integers and rectangles).
    let mut placement = wm::WINDOWPLACEMENT {
        length: size_of::<wm::WINDOWPLACEMENT>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    // SAFETY: `hwnd` is a live top-level window; `placement` and `mi` have `cbSize`/`length` initialized.
    let (style, ex_style, was_visible, was_maximized) = unsafe {
        wm::GetWindowPlacement(hwnd, &mut placement);
        let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
        let ex_style = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
        let was_visible = (style & wm::WS_VISIBLE) != 0;
        let was_maximized = (style & wm::WS_MAXIMIZE) != 0;
        let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let mut mi = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..std::mem::zeroed()
        };
        let rect = if GetMonitorInfoW(mon, &mut mi) != 0 {
            mi.rcMonitor
        } else {
            RECT {
                left: 0,
                top: 0,
                right: wm::GetSystemMetrics(wm::SM_CXSCREEN),
                bottom: wm::GetSystemMetrics(wm::SM_CYSCREEN),
            }
        };
        let borderless_style = (style
            & !(wm::WS_CAPTION
                | wm::WS_THICKFRAME
                | wm::WS_MINIMIZEBOX
                | wm::WS_MAXIMIZEBOX
                | wm::WS_SYSMENU
                | wm::WS_MAXIMIZE))
            | wm::WS_POPUP;
        let borderless_ex = ex_style
            & !(wm::WS_EX_DLGMODALFRAME
                | wm::WS_EX_WINDOWEDGE
                | wm::WS_EX_CLIENTEDGE
                | wm::WS_EX_STATICEDGE);
        wm::SetWindowLongW(hwnd, wm::GWL_STYLE, borderless_style as i32);
        wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, borderless_ex as i32);
        let (insert_after, swp_flags) = if was_visible {
            (wm::HWND_TOP, wm::SWP_NOOWNERZORDER | wm::SWP_FRAMECHANGED)
        } else {
            (
                std::ptr::null_mut(),
                wm::SWP_NOZORDER
                    | wm::SWP_NOOWNERZORDER
                    | wm::SWP_FRAMECHANGED
                    | wm::SWP_NOACTIVATE,
            )
        };
        if was_visible && super::vk_hle::xmem::on_wine() {
            wm::SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                0,
                0,
                0,
                0,
                wm::SWP_NOMOVE
                    | wm::SWP_NOSIZE
                    | wm::SWP_NOZORDER
                    | wm::SWP_NOOWNERZORDER
                    | wm::SWP_HIDEWINDOW,
            );
            wm::SetWindowPos(
                hwnd,
                insert_after,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
                swp_flags | wm::SWP_SHOWWINDOW,
            );
        } else {
            wm::SetWindowPos(
                hwnd,
                insert_after,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
                swp_flags,
            );
        }
        (style, ex_style, was_visible, was_maximized)
    };
    *guard = Some(BorderlessState {
        hwnd: hwnd as usize,
        active: true,
        placement,
        style,
        ex_style,
        was_visible,
        was_maximized,
        restore_guard: None,
    });
    boxon_core::live_config::set_borderless_state(true);
    true
}

fn title_fullscreen_hook() -> bool {
    let hwnd = resolve_title_window();
    if hwnd == 0 {
        return false;
    }
    toggle_title_borderless(hwnd as HWND)
}

fn setup_top_level_chrome(hwnd: HWND) {
    apply_dark_titlebar(hwnd);
    apply_window_icon(hwnd);
    register_title_window(hwnd);
    boxon_core::live_config::register_fullscreen_hook(title_fullscreen_hook);
    if let Ok(mode) = std::env::var("BOXON_WINDOW_MODE")
        && (mode.eq_ignore_ascii_case("fullscreen") || mode.eq_ignore_ascii_case("borderless"))
    {
        let _ = toggle_title_borderless(hwnd);
    }
}

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let top_level = is_top_level_window(parent, style);
    let formatted = top_level.then(|| {
        // SAFETY: `name` is either null or a valid UTF-16 C string from the caller.
        let raw = unsafe { utf16_ptr_to_string(name) };
        to_wide_null(&crate::format_boxon_caption(&raw))
    });
    let actual_name = formatted.as_ref().map_or(name, |w| w.as_ptr());
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (size fitted, top-level caption prefixed).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style,
            class,
            actual_name,
            style,
            x,
            y,
            width,
            height,
            parent,
            menu,
            instance,
            param,
        )
    };
    hook(hwnd);
    if !hwnd.is_null() && top_level {
        setup_top_level_chrome(hwnd);
        super::mouse::register_raw_mouse(hwnd);
        boxon_gpu_vk::title_window_made(hwnd as usize);
    }
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let top_level = is_top_level_window(parent, style);
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    if !hwnd.is_null() && top_level {
        let raw = if name.is_null() {
            String::new()
        } else {
            // SAFETY: caller guarantees `name` is a NUL-terminated ANSI string when non-null.
            unsafe { CStr::from_ptr(name.cast()) }
                .to_string_lossy()
                .into_owned()
        };
        let wide = to_wide_null(&crate::format_boxon_caption(&raw));
        // SAFETY: `hwnd` was just created and `wide` is NUL-terminated UTF-16.
        unsafe { wm::SetWindowTextW(hwnd, wide.as_ptr()) };
        setup_top_level_chrome(hwnd);
        super::mouse::register_raw_mouse(hwnd);
        boxon_gpu_vk::title_window_made(hwnd as usize);
    }
    hwnd
}

pub extern "system" fn SetWindowTextW(hwnd: HWND, text: PCWSTR) -> i32 {
    if is_top_level_hwnd(hwnd) {
        // SAFETY: `text` is either null or a valid UTF-16 C string from the caller.
        let raw = unsafe { utf16_ptr_to_string(text) };
        let wide = to_wide_null(&crate::format_boxon_caption(&raw));
        // SAFETY: `hwnd` and `wide` are valid.
        return unsafe { wm::SetWindowTextW(hwnd, wide.as_ptr()) };
    }
    // SAFETY: forwarded unchanged for non-top-level windows.
    unsafe { wm::SetWindowTextW(hwnd, text) }
}

pub extern "system" fn SetWindowTextA(hwnd: HWND, text: PCSTR) -> i32 {
    if is_top_level_hwnd(hwnd) {
        let raw = if text.is_null() {
            String::new()
        } else {
            // SAFETY: caller guarantees `text` is a NUL-terminated ANSI string when non-null.
            unsafe { CStr::from_ptr(text.cast()) }
                .to_string_lossy()
                .into_owned()
        };
        let wide = to_wide_null(&crate::format_boxon_caption(&raw));
        // SAFETY: `hwnd` and `wide` are valid.
        return unsafe { wm::SetWindowTextW(hwnd, wide.as_ptr()) };
    }
    // SAFETY: forwarded unchanged for non-top-level windows.
    unsafe { wm::SetWindowTextA(hwnd, text) }
}

/// Parses an explicit `WxH` window output size when running in `windowed` mode.
fn parse_windowed_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let (w, h) = (w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?);
    ((640..=7680).contains(&w) && (360..=4320).contains(&h)).then_some((w, h))
}

/// Resolves the requested windowed output size from `BOXON_WINDOW_MODE`, `BOXON_OUTPUT`,
/// and `overlay.conf` defaults. Only applies when `window_mode == "windowed"`.
fn requested_windowed_output_from(
    window_mode: Option<&str>,
    env_output: Option<&str>,
    overlay_output: Option<(u32, u32)>,
) -> Option<(i32, i32)> {
    if !window_mode.is_some_and(|m| m.trim().eq_ignore_ascii_case("windowed")) {
        return None;
    }
    let (w, h) = env_output
        .and_then(parse_windowed_output)
        .or_else(|| {
            overlay_output.filter(|&(w, h)| (640..=7680).contains(&w) && (360..=4320).contains(&h))
        })?;
    Some((w as i32, h as i32))
}

/// A console title sizes its window to its render target (e.g. 3840x2160 on
/// high-resolution consoles), which can exceed the host's screen.
/// In `windowed` mode, honors `BOXON_OUTPUT` (or `overlay.conf` `output_resolution`)
/// and fits + centers top-level windows inside the monitor's work area.
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    if !parent.is_null() || known == 0 {
        return (x, y, width, height);
    }
    let window_mode = boxon_core::env::var("BOXON_WINDOW_MODE");
    let env_output = boxon_core::env::var("BOXON_OUTPUT");
    let overlay_output = boxon_core::live_config::load_overlay_defaults().output_resolution;
    let override_size = (width >= 320 && height >= 200)
        .then(|| {
            requested_windowed_output_from(
                window_mode.as_deref(),
                env_output.as_deref(),
                overlay_output,
            )
        })
        .flatten();
    let (target_w, target_h) = override_size.unwrap_or((width, height));
    let fitted = fit_into(&area, target_w, target_h);
    if override_size.is_none() && fitted == (width, height) {
        return (x, y, width, height);
    }
    if fitted != (width, height) {
        tracing::info!(width, height, to = ?fitted, "title window fitted to the screen");
    }
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        super::mouse::release_cursor();
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar, which can cause
    // titles to stall or abort shortly after. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    if message == wm::WM_ENTERSIZEMOVE
        && let Ok(mut guard) = TITLE_FULLSCREEN.try_lock()
        && let Some(state) = guard.as_mut()
        && state.hwnd == hwnd as usize
    {
        state.restore_guard = None;
    }
    if message == wm::WM_WINDOWPOSCHANGING
        && lparam != 0
        && let Ok(mut guard) = TITLE_FULLSCREEN.try_lock()
        && let Some(state) = guard.as_mut()
        && state.hwnd == hwnd as usize
        && !state.active
        && let Some((r, deadline, mon_w, mon_h)) = state.restore_guard
    {
        if std::time::Instant::now() <= deadline {
            // SAFETY: `lparam` points to a valid `WINDOWPOS` for `WM_WINDOWPOSCHANGING`.
            let wp = unsafe { &mut *(lparam as *mut wm::WINDOWPOS) };
            if (wp.flags & wm::SWP_NOSIZE) == 0 && (wp.cx >= mon_w || wp.cy >= mon_h) {
                wp.x = r.left;
                wp.y = r.top;
                wp.cx = r.right - r.left;
                wp.cy = r.bottom - r.top;
            }
        } else {
            state.restore_guard = None;
        }
    }
    // Alt+Enter and F11 toggle borderless fullscreen on top-level title windows only.
    if is_top_level_hwnd(hwnd) && crate::is_fullscreen_hotkey(message, wparam, lparam) {
        TITLE_WINDOW.store(hwnd as usize, Ordering::Release);
        toggle_title_borderless(hwnd);
        return 0;
    }
    // INVARIANT (#514): Intercept non-repeat F10 (WM_SYSKEYDOWN / WM_KEYDOWN) directly in
    // window_proc (before overlay key swallowing so F10 also closes an open overlay) so quick
    // taps and Wine/Wayland syskey delivery never drop behind the 8 ms GetAsyncKeyState poll.
    // Record the timestamp so Hub::poll deduplicates the same press without double-toggling.
    if is_top_level_hwnd(hwnd) && crate::is_overlay_toggle_hotkey(message, wparam, lparam) {
        // INVARIANT (#515): release cursor immediately on F10 so opening the
        // Quick Menu never leaves the desktop cursor trapped.
        super::mouse::release_cursor();
        boxon_core::live_config::note_d3d12_f10_wndproc();
        boxon_gpu_vk::hotkey(0x79);
        return 0;
    }
    if is_top_level_hwnd(hwnd)
        && let Some(res) = super::mouse::handle_window_message(hwnd, message, wparam, lparam)
    {
        return res;
    }
    // Suppress the system beep when pressing Alt+Enter on a top-level title window.
    if is_top_level_hwnd(hwnd)
        && message == wm::WM_SYSCHAR
        && wparam == 0x0D
        && (lparam & (1 << 29)) != 0
    {
        return 0;
    }
    // INVARIANT (#394): Swallow Win32 key-down / char messages on the title window while the
    // overlay is open so titles that read keyboard input via WndProc do not react to overlay nav.
    if boxon_core::live_config::is_overlay_open() && crate::is_overlay_swallowed_key_msg(message) {
        return 0;
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
            unregister_title_window(hwnd);
            if let Ok(mut guard) = TITLE_FULLSCREEN.lock()
                && guard.as_ref().is_some_and(|s| s.hwnd == hwnd as usize)
            {
                if guard.as_ref().is_some_and(|s| s.active) {
                    boxon_core::live_config::set_borderless_state(false);
                }
                *guard = None;
            }
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    super::mouse::release_cursor();
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let suspend = routines().clone();
    tracing::info!(routines = suspend.len(), "{why}: suspending the title");
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        for (_, routine, context) in suspend {
            routine(1, context as *mut c_void);
        }
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("title did not finish suspending in time");
    });
}

/// Set in the environment of a relaunched `boxon`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "BOXON_RELAUNCHED_FROM";

/// Starts `boxon` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        // INVARIANT (#522): When `boxon.exe` has no attached console (e.g. launched headless from
        // `boxon-gui.exe`), apply `CREATE_NO_WINDOW` to `XLaunchNewGame` relaunches so they do
        // not pop open a blank console window; terminal-launched CLI runs keep inheriting stdout.
        {
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::System::Console::GetConsoleWindow;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            // SAFETY: `GetConsoleWindow` takes no arguments and returns null when detached.
            if unsafe { GetConsoleWindow() }.is_null() {
                command.creation_flags(CREATE_NO_WINDOW);
            }
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `boxon`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = boxon_core::env::var(RELAUNCHED_FROM)
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // INVARIANT (#513): Flip the process-ending flag *before* `before_process_end()` /
    // `unixgate::close()` so still-running title threads hitting refused `umem` calls or
    // shutdown-window exceptions park or exit `0` instead of emitting false `0x80000003`
    // crash reports.
    boxon_core::live_config::mark_shutting_down();
    super::before_process_end();
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

fn request_clean_quit() {
    // INVARIANT (#397): Route Quick Menu Quit through `end_title` so the title's registered
    // suspend routines flush any in-progress saves before process exit.
    end_title("Quick Menu quit", Box::new(|| {}));
}

pub(crate) fn module() -> HleModule {
    boxon_core::live_config::register_quit_hook(request_clean_quit);
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
            hle_export!(SetWindowTextW),
            hle_export!(SetWindowTextA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
        assert_eq!(
            requested_windowed_output_from(Some("windowed"), Some("1920x1080"), None),
            Some((1920, 1080))
        );
        assert_eq!(
            requested_windowed_output_from(Some("windowed"), None, Some((1280, 720))),
            Some((1280, 720))
        );
        assert_eq!(
            requested_windowed_output_from(Some("fullscreen"), Some("1920x1080"), None),
            None
        );
        assert_eq!(
            requested_windowed_output_from(Some("windowed"), Some("bad"), None),
            None
        );
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, recording as *const () as *mut c_void);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }

    static CHROME_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn title_chrome_captions_dark_mode_and_fullscreen_hotkeys() {
        let _guard = CHROME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Sample Title"),
            wm::WS_OVERLAPPEDWINDOW,
            0,
            0,
            640,
            360,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut buf = [0u16; 128];
        // SAFETY: `hwnd` is a valid top-level window created above.
        unsafe {
            let n = wm::GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            assert_eq!(
                String::from_utf16_lossy(&buf[..n as usize]),
                "Boxon — Sample Title"
            );

            assert_ne!(SetWindowTextW(hwnd, w!("Updated Title")), 0);
            let n = wm::GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            assert_eq!(
                String::from_utf16_lossy(&buf[..n as usize]),
                "Boxon — Updated Title"
            );

            // Alt+Enter enters borderless (`WS_POPUP`), suppresses `WM_SYSCHAR`, F11 exits.
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            assert!(boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            let style_after = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            assert_ne!(style_after & wm::WS_POPUP, 0);
            assert_eq!(style_after & wm::WS_CAPTION, 0);

            assert_eq!(wm::SendMessageW(hwnd, wm::WM_SYSCHAR, 0x0D, 1 << 29), 0);

            wm::SendMessageW(hwnd, wm::WM_KEYDOWN, 0x7A, 0);
            assert!(!boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            let style_restored = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            assert_ne!(style_restored & wm::WS_CAPTION, 0);

            wm::DestroyWindow(hwnd);
        }
    }

    #[cfg(windows)]
    #[test]
    fn child_windows_ignore_fullscreen_hotkeys_without_mutating_style_or_rect() {
        let _guard = CHROME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();
        let parent = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Parent Title"),
            wm::WS_OVERLAPPEDWINDOW,
            120,
            140,
            800,
            450,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!parent.is_null());

        let child = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Child Control"),
            wm::WS_CHILD | wm::WS_VISIBLE,
            14,
            20,
            120,
            30,
            parent,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!child.is_null());

        // SAFETY: `parent` and `child` are valid windows owned by this thread.
        unsafe {
            let parent_style_before = wm::GetWindowLongW(parent, wm::GWL_STYLE) as u32;
            let child_style_before = wm::GetWindowLongW(child, wm::GWL_STYLE) as u32;
            let child_ex_before = wm::GetWindowLongW(child, wm::GWL_EXSTYLE) as u32;
            let mut rect_before = RECT::default();
            assert_ne!(wm::GetWindowRect(child, &mut rect_before), 0);
            let borderless_before = boxon_core::live_config::overlay_d3d12_snapshot().borderless;

            wm::SendMessageW(child, wm::WM_KEYDOWN, 0x7A, 0);
            wm::SendMessageW(child, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);

            let child_style_after = wm::GetWindowLongW(child, wm::GWL_STYLE) as u32;
            let child_ex_after = wm::GetWindowLongW(child, wm::GWL_EXSTYLE) as u32;
            let mut rect_after = RECT::default();
            assert_ne!(wm::GetWindowRect(child, &mut rect_after), 0);

            assert_eq!(child_style_after, child_style_before);
            assert_eq!(child_ex_after, child_ex_before);
            assert_eq!(rect_after.left, rect_before.left);
            assert_eq!(rect_after.top, rect_before.top);
            assert_eq!(rect_after.right, rect_before.right);
            assert_eq!(rect_after.bottom, rect_before.bottom);
            assert_eq!(
                wm::GetWindowLongW(parent, wm::GWL_STYLE) as u32,
                parent_style_before
            );
            assert_eq!(
                boxon_core::live_config::overlay_d3d12_snapshot().borderless,
                borderless_before
            );

            wm::DestroyWindow(parent);
        }
    }

    #[cfg(windows)]
    #[test]
    fn secondary_popup_does_not_hijack_or_wipe_title_window() {
        let _guard = CHROME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();
        let main_hw = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Main Window"),
            wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE,
            100,
            100,
            640,
            360,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!main_hw.is_null());

        let helper_hw = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Helper Popup"),
            wm::WS_POPUP,
            10,
            10,
            120,
            60,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!helper_hw.is_null());

        // SAFETY: both windows were created by this thread above.
        unsafe {
            let helper_style_before = wm::GetWindowLongW(helper_hw, wm::GWL_STYLE) as u32;
            assert!(boxon_core::live_config::trigger_fullscreen_toggle());
            assert!(boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            assert_ne!(
                wm::GetWindowLongW(main_hw, wm::GWL_STYLE) as u32 & wm::WS_POPUP,
                0
            );
            assert_eq!(
                wm::GetWindowLongW(main_hw, wm::GWL_STYLE) as u32 & wm::WS_CAPTION,
                0
            );
            assert_eq!(
                wm::GetWindowLongW(helper_hw, wm::GWL_STYLE) as u32,
                helper_style_before
            );

            assert!(!boxon_core::live_config::trigger_fullscreen_toggle());
            assert!(!boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            assert_ne!(
                wm::GetWindowLongW(main_hw, wm::GWL_STYLE) as u32 & wm::WS_CAPTION,
                0
            );

            // Destroying the secondary WS_POPUP helper must NOT wipe TITLE_WINDOW.
            wm::DestroyWindow(helper_hw);

            assert!(boxon_core::live_config::trigger_fullscreen_toggle());
            assert!(boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            assert_ne!(
                wm::GetWindowLongW(main_hw, wm::GWL_STYLE) as u32 & wm::WS_POPUP,
                0
            );
            assert!(!boxon_core::live_config::trigger_fullscreen_toggle());
            assert!(!boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            assert_ne!(
                wm::GetWindowLongW(main_hw, wm::GWL_STYLE) as u32 & wm::WS_CAPTION,
                0
            );

            // Destroying the primary window promotes a surviving WS_CAPTION window.
            let second_hw = CreateWindowExW(
                0,
                w!("STATIC"),
                w!("Second Main"),
                wm::WS_OVERLAPPEDWINDOW,
                140,
                140,
                640,
                360,
                null,
                null,
                null,
                std::ptr::null(),
            );
            assert!(!second_hw.is_null());
            wm::DestroyWindow(main_hw);

            assert!(boxon_core::live_config::trigger_fullscreen_toggle());
            assert!(boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            assert_ne!(
                wm::GetWindowLongW(second_hw, wm::GWL_STYLE) as u32 & wm::WS_POPUP,
                0
            );
            assert!(!boxon_core::live_config::trigger_fullscreen_toggle());
            assert!(!boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            wm::DestroyWindow(second_hw);

            // Splash WS_POPUP created before main WS_OVERLAPPEDWINDOW yields to main and survives splash destroy.
            let splash = CreateWindowExW(
                0,
                w!("STATIC"),
                w!("Splash"),
                wm::WS_POPUP,
                0,
                0,
                200,
                100,
                null,
                null,
                null,
                std::ptr::null(),
            );
            assert!(!splash.is_null());
            let main_after_splash = CreateWindowExW(
                0,
                w!("STATIC"),
                w!("Main After Splash"),
                wm::WS_OVERLAPPEDWINDOW,
                50,
                50,
                640,
                360,
                null,
                null,
                null,
                std::ptr::null(),
            );
            assert!(!main_after_splash.is_null());
            wm::DestroyWindow(splash);
            assert!(boxon_core::live_config::trigger_fullscreen_toggle());
            assert_ne!(
                wm::GetWindowLongW(main_after_splash, wm::GWL_STYLE) as u32 & wm::WS_POPUP,
                0
            );
            assert!(!boxon_core::live_config::trigger_fullscreen_toggle());
            wm::DestroyWindow(main_after_splash);
        }
    }

    #[cfg(windows)]
    #[test]
    fn hidden_and_maximized_windows_round_trip_borderless_cleanly() {
        let _guard = CHROME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();

        // 1. Non-visible top-level window stays hidden across borderless round-trip.
        let hidden = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Hidden Title"),
            wm::WS_OVERLAPPEDWINDOW,
            100,
            100,
            640,
            360,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hidden.is_null());
        // SAFETY: `hidden` is a valid window owned by this thread.
        unsafe {
            let orig_style = wm::GetWindowLongW(hidden, wm::GWL_STYLE) as u32;
            assert_eq!(orig_style & wm::WS_VISIBLE, 0);
            let mut orig_rect = RECT::default();
            assert_ne!(wm::GetWindowRect(hidden, &mut orig_rect), 0);

            wm::SendMessageW(hidden, wm::WM_KEYDOWN, 0x7A, 0);
            let fs_style = wm::GetWindowLongW(hidden, wm::GWL_STYLE) as u32;
            assert_eq!(fs_style & wm::WS_VISIBLE, 0);
            assert_ne!(fs_style & wm::WS_POPUP, 0);

            wm::SendMessageW(hidden, wm::WM_KEYDOWN, 0x7A, 0);
            let rest_style = wm::GetWindowLongW(hidden, wm::GWL_STYLE) as u32;
            let mut rest_rect = RECT::default();
            assert_ne!(wm::GetWindowRect(hidden, &mut rest_rect), 0);
            assert_eq!(rest_style, orig_style);
            assert_eq!(
                (rest_rect.left, rest_rect.top, rest_rect.right, rest_rect.bottom),
                (orig_rect.left, orig_rect.top, orig_rect.right, orig_rect.bottom)
            );
            wm::DestroyWindow(hidden);
        }

        // 2. Maximized window strips WS_MAXIMIZE in borderless and restores maximized style & rect.
        let max_hw = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Maximized Title"),
            wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE,
            100,
            100,
            640,
            360,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!max_hw.is_null());
        // SAFETY: `max_hw` is a valid window owned by this thread.
        unsafe {
            wm::ShowWindow(max_hw, wm::SW_MAXIMIZE);
            let max_style = wm::GetWindowLongW(max_hw, wm::GWL_STYLE) as u32;
            assert_ne!(max_style & wm::WS_MAXIMIZE, 0);
            let mut max_rect = RECT::default();
            assert_ne!(wm::GetWindowRect(max_hw, &mut max_rect), 0);

            wm::SendMessageW(max_hw, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            let fs_style = wm::GetWindowLongW(max_hw, wm::GWL_STYLE) as u32;
            assert_eq!(fs_style & wm::WS_MAXIMIZE, 0);
            assert_ne!(fs_style & wm::WS_POPUP, 0);
            assert_eq!(fs_style & wm::WS_CAPTION, 0);

            wm::SendMessageW(max_hw, wm::WM_KEYDOWN, 0x7A, 0);
            let rest_style = wm::GetWindowLongW(max_hw, wm::GWL_STYLE) as u32;
            let mut rest_rect = RECT::default();
            assert_ne!(wm::GetWindowRect(max_hw, &mut rest_rect), 0);
            assert_eq!(rest_style, max_style);
            assert_eq!(
                (rest_rect.left, rest_rect.top, rest_rect.right, rest_rect.bottom),
                (max_rect.left, max_rect.top, max_rect.right, max_rect.bottom)
            );
            wm::DestroyWindow(max_hw);
        }
    }

    #[cfg(windows)]
    #[test]
    fn caption_normalization_via_window_apis_avoids_double_prefix() {
        let _guard = CHROME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Boxon — "),
            wm::WS_OVERLAPPEDWINDOW,
            0,
            0,
            320,
            240,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let read_title = |hw: HWND| -> String {
            let mut buf = [0u16; 128];
            // SAFETY: `hw` is a valid window created on this thread.
            let n = unsafe { wm::GetWindowTextW(hw, buf.as_mut_ptr(), buf.len() as i32) };
            String::from_utf16_lossy(&buf[..n.max(0) as usize])
        };
        assert_eq!(read_title(hwnd), "Boxon — Custom Software Runtime");
        assert_ne!(SetWindowTextW(hwnd, w!("Boxon —")), 0);
        assert_eq!(read_title(hwnd), "Boxon — Custom Software Runtime");
        assert_ne!(SetWindowTextW(hwnd, w!("Boxon - ")), 0);
        assert_eq!(read_title(hwnd), "Boxon — Custom Software Runtime");
        assert_ne!(SetWindowTextW(hwnd, w!("boxon — Foo")), 0);
        assert_eq!(read_title(hwnd), "Boxon — Foo");
        assert_ne!(SetWindowTextA(hwnd, c"Boxon - ".as_ptr().cast()), 0);
        assert_eq!(read_title(hwnd), "Boxon — Custom Software Runtime");
        assert_ne!(SetWindowTextA(hwnd, c"boxon - Bar".as_ptr().cast()), 0);
        assert_eq!(read_title(hwnd), "Boxon — Bar");
        // SAFETY: `hwnd` is owned by this thread.
        unsafe { wm::DestroyWindow(hwnd) };
    }

    #[cfg(windows)]
    #[test]
    fn mapped_message_pumping_window_exits_borderless_to_windowed_rect() {
        use windows_sys::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
        };
        let _guard = CHROME_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();
        let pump_messages = |duration_ms: u64| {
            let deadline = std::time::Instant::now() + Duration::from_millis(duration_ms);
            // SAFETY: message queue belongs to this thread.
            unsafe {
                let mut msg: wm::MSG = std::mem::zeroed();
                while std::time::Instant::now() < deadline {
                    while wm::PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, wm::PM_REMOVE) != 0
                    {
                        wm::TranslateMessage(&msg);
                        wm::DispatchMessageW(&msg);
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        };

        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("Mapped Exit Probe"),
            wm::WS_OVERLAPPEDWINDOW,
            120,
            177,
            800,
            450,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: `hwnd` is a valid top-level window created on this thread.
        unsafe {
            wm::ShowWindow(hwnd, wm::SW_SHOW);
            pump_messages(250);

            let orig_style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            let orig_ex_style = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
            let mut orig_rect = RECT::default();
            assert_ne!(wm::GetWindowRect(hwnd, &mut orig_rect), 0);
            let orig_w = orig_rect.right - orig_rect.left;
            let orig_h = orig_rect.bottom - orig_rect.top;
            assert!(orig_w > 0 && orig_h > 0);
            assert_ne!(orig_style & wm::WS_CAPTION, 0);

            let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            let mut mi = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..std::mem::zeroed()
            };
            assert_ne!(GetMonitorInfoW(mon, &mut mi), 0);
            let mon_w = mi.rcMonitor.right - mi.rcMonitor.left;
            let mon_h = mi.rcMonitor.bottom - mi.rcMonitor.top;
            assert!(orig_w < mon_w && orig_h < mon_h);

            // Enter fullscreen with Alt+Enter and pump WM events.
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            wm::SendMessageW(hwnd, wm::WM_SYSCHAR, 0x0D, 1 << 29);
            pump_messages(200);
            assert!(boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            let mut fs_rect = RECT::default();
            assert_ne!(wm::GetWindowRect(hwnd, &mut fs_rect), 0);
            assert_eq!(
                (fs_rect.left, fs_rect.top, fs_rect.right, fs_rect.bottom),
                (
                    mi.rcMonitor.left,
                    mi.rcMonitor.top,
                    mi.rcMonitor.right,
                    mi.rcMonitor.bottom
                )
            );

            // Exit fullscreen with F11 and pump WM events (~300ms).
            wm::SendMessageW(hwnd, wm::WM_KEYDOWN, 0x7A, 0);
            pump_messages(300);
            assert!(!boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            assert_eq!(wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32, orig_style);
            assert_eq!(
                wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32,
                orig_ex_style
            );
            let mut rest_rect = RECT::default();
            assert_ne!(wm::GetWindowRect(hwnd, &mut rest_rect), 0);
            let rest_w = rest_rect.right - rest_rect.left;
            let rest_h = rest_rect.bottom - rest_rect.top;
            assert_eq!((rest_rect.left, rest_w, rest_h), (orig_rect.left, orig_w, orig_h));
            assert!(rest_w < mon_w && rest_h < mon_h);
            assert!((rest_rect.top - orig_rect.top).abs() <= 64);

            // Second round-trip: F11 enter -> Alt+Enter exit while pumping messages.
            wm::SendMessageW(hwnd, wm::WM_KEYDOWN, 0x7A, 0);
            pump_messages(200);
            assert!(boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            wm::SendMessageW(hwnd, wm::WM_SYSCHAR, 0x0D, 1 << 29);
            pump_messages(300);
            assert!(!boxon_core::live_config::overlay_d3d12_snapshot().borderless);
            assert_eq!(wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32, orig_style);
            let mut rest2 = RECT::default();
            assert_ne!(wm::GetWindowRect(hwnd, &mut rest2), 0);
            let rest2_w = rest2.right - rest2.left;
            let rest2_h = rest2.bottom - rest2.top;
            assert_eq!((rest2.left, rest2_w, rest2_h), (orig_rect.left, orig_w, orig_h));
            assert!(rest2_w < mon_w && rest2_h < mon_h);
            assert!((rest2.top - rest_rect.top).abs() <= 64);

            wm::DestroyWindow(hwnd);
            pump_messages(50);
        }
    }
}

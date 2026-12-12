//! The few libxcb calls the presenter needs, loaded at run time (a process without libxcb still
//! loads us). xcb, not Xlib: an X error on an Xlib display goes to the process-wide error handler,
//! which in a Wine process is winex11's, and that one passes errors on displays it does not know
//! to Xlib's default handler, which exits the process (winex11 x11drv_main.c `error_handler`,
//! `ignore_error`). On an xcb connection an error is an event we read ourselves.
//!
//! The structs mirror xcb/xproto.h (libxcb 1.17) field for field; the tests decode real replies
//! and events from the X server.
use std::ffi::{c_char, c_int, c_void};

pub type Conn = c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cookie {
    pub sequence: u32,
}

/// `xcb_get_geometry_reply_t`.
#[repr(C)]
pub struct GeometryReply {
    pub response_type: u8,
    pub depth: u8,
    pub sequence: u16,
    pub length: u32,
    pub root: u32,
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
    pub border_width: u16,
    pub pad0: [u8; 2],
}

/// `xcb_generic_event_t`; also the head of every event and error.
#[repr(C)]
pub struct GenericEvent {
    pub response_type: u8,
    pub pad0: u8,
    pub sequence: u16,
    pub pad: [u32; 7],
    pub full_sequence: u32,
}

/// `xcb_generic_error_t` (response_type 0).
#[repr(C)]
pub struct GenericError {
    pub response_type: u8,
    pub error_code: u8,
    pub sequence: u16,
    pub resource_id: u32,
    pub minor_code: u16,
    pub major_code: u8,
    pub pad0: u8,
    pub pad: [u32; 5],
    pub full_sequence: u32,
}

/// `xcb_configure_notify_event_t`.
#[repr(C)]
pub struct ConfigureNotify {
    pub response_type: u8,
    pub pad0: u8,
    pub sequence: u16,
    pub event: u32,
    pub window: u32,
    pub above_sibling: u32,
    pub x: i16,
    pub y: i16,
    pub width: u16,
    pub height: u16,
    pub border_width: u16,
    pub override_redirect: u8,
    pub pad1: u8,
}

/// `xcb_destroy_notify_event_t`, `xcb_unmap_notify_event_t` and `xcb_map_notify_event_t` share
/// this head (event, then window).
#[repr(C)]
pub struct WindowNotify {
    pub response_type: u8,
    pub pad0: u8,
    pub sequence: u16,
    pub event: u32,
    pub window: u32,
}

pub const ERROR: u8 = 0;
pub const DESTROY_NOTIFY: u8 = 17;
pub const UNMAP_NOTIFY: u8 = 18;
pub const MAP_NOTIFY: u8 = 19;
pub const CONFIGURE_NOTIFY: u8 = 22;

pub const WINDOW_CLASS_INPUT_OUTPUT: u16 = 1;
pub const COPY_FROM_PARENT: u32 = 0;
pub const CW_BACK_PIXMAP: u32 = 1;
pub const CW_BORDER_PIXEL: u32 = 8;
pub const CW_BIT_GRAVITY: u32 = 16;
pub const CW_WIN_GRAVITY: u32 = 32;
pub const CW_BACKING_STORE: u32 = 64;
pub const CW_EVENT_MASK: u32 = 2048;
pub const GRAVITY_NORTH_WEST: u32 = 1;
pub const EVENT_MASK_STRUCTURE_NOTIFY: u32 = 0x20000;
pub const CONFIG_WINDOW_WIDTH: u16 = 4;
pub const CONFIG_WINDOW_HEIGHT: u16 = 8;

pub struct Xcb {
    pub connect: unsafe extern "C" fn(*const c_char, *mut c_int) -> *mut Conn,
    pub has_error: unsafe extern "C" fn(*mut Conn) -> c_int,
    pub disconnect: unsafe extern "C" fn(*mut Conn),
    pub generate_id: unsafe extern "C" fn(*mut Conn) -> u32,
    #[allow(clippy::type_complexity)]
    pub create_window: unsafe extern "C" fn(*mut Conn, u8, u32, u32, i16, i16, u16, u16, u16, u16, u32, u32, *const u32) -> Cookie,
    pub change_window_attributes: unsafe extern "C" fn(*mut Conn, u32, u32, *const u32) -> Cookie,
    pub configure_window: unsafe extern "C" fn(*mut Conn, u32, u16, *const u32) -> Cookie,
    pub map_window: unsafe extern "C" fn(*mut Conn, u32) -> Cookie,
    pub destroy_window: unsafe extern "C" fn(*mut Conn, u32) -> Cookie,
    pub get_geometry: unsafe extern "C" fn(*mut Conn, u32) -> Cookie,
    pub get_geometry_reply: unsafe extern "C" fn(*mut Conn, Cookie, *mut *mut GenericError) -> *mut GeometryReply,
    pub poll_for_event: unsafe extern "C" fn(*mut Conn) -> *mut GenericEvent,
    pub flush: unsafe extern "C" fn(*mut Conn) -> c_int,
    /// `xcb_get_setup` and `xcb_setup_roots_iterator`: the first screen's root window, for the HDR10
    /// display probe's throwaway window (`present/hdrprobe.rs`, #217).
    pub get_setup: unsafe extern "C" fn(*mut Conn) -> *const c_void,
    pub setup_roots_iterator: unsafe extern "C" fn(*const c_void) -> ScreenIter,
}

/// `xcb_screen_iterator_t` (`data` points at an `xcb_screen_t`, whose first field is the root).
#[repr(C)]
pub struct ScreenIter {
    pub data: *const u32,
    pub rem: c_int,
    pub index: c_int,
}

unsafe fn sym<T>(lib: *mut c_void, name: &[u8]) -> Result<T, String> {
    let p = unsafe { libc::dlsym(lib, name.as_ptr().cast()) };
    if p.is_null() {
        return Err(format!("libxcb: no {}", String::from_utf8_lossy(&name[..name.len() - 1])));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

impl Xcb {
    pub fn load() -> Result<&'static Xcb, String> {
        static XCB: std::sync::OnceLock<Result<Xcb, String>> = std::sync::OnceLock::new();
        XCB.get_or_init(|| unsafe {
            let lib = libc::dlopen(c"libxcb.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
            if lib.is_null() {
                return Err("libxcb.so.1 not found".into());
            }
            Ok(Xcb {
                connect: sym(lib, b"xcb_connect\0")?,
                has_error: sym(lib, b"xcb_connection_has_error\0")?,
                disconnect: sym(lib, b"xcb_disconnect\0")?,
                generate_id: sym(lib, b"xcb_generate_id\0")?,
                create_window: sym(lib, b"xcb_create_window\0")?,
                change_window_attributes: sym(lib, b"xcb_change_window_attributes\0")?,
                configure_window: sym(lib, b"xcb_configure_window\0")?,
                map_window: sym(lib, b"xcb_map_window\0")?,
                destroy_window: sym(lib, b"xcb_destroy_window\0")?,
                get_geometry: sym(lib, b"xcb_get_geometry\0")?,
                get_geometry_reply: sym(lib, b"xcb_get_geometry_reply\0")?,
                poll_for_event: sym(lib, b"xcb_poll_for_event\0")?,
                flush: sym(lib, b"xcb_flush\0")?,
                get_setup: sym(lib, b"xcb_get_setup\0")?,
                setup_roots_iterator: sym(lib, b"xcb_setup_roots_iterator\0")?,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
    }

    /// The first screen's root window (0 when the server lists none).
    pub fn root(&self, c: *mut Conn) -> u32 {
        unsafe {
            let it = (self.setup_roots_iterator)((self.get_setup)(c));
            if it.data.is_null() || it.rem <= 0 {
                0
            } else {
                *it.data
            }
        }
    }

    /// The window's size, or the X error code (9 = BadDrawable: it is gone; GetGeometry takes a drawable).
    pub fn size(&self, c: *mut Conn, window: u32) -> Result<(u32, u32), u8> {
        unsafe {
            let mut err: *mut GenericError = std::ptr::null_mut();
            let r = (self.get_geometry_reply)(c, (self.get_geometry)(c, window), &mut err);
            if r.is_null() {
                let code = if err.is_null() { 0 } else { (*err).error_code };
                libc::free(err.cast());
                return Err(code);
            }
            let s = (u32::from((*r).width), u32::from((*r).height));
            libc::free(r.cast());
            Ok(s)
        }
    }

    /// A child of `parent` covering it, as winex11 makes the client window for a Vulkan surface
    /// (window.c `create_client_window`: no event mask, so input goes on to the parent; north-west
    /// gravity, backing store NotUseful, border 0). Visual and depth are the parent's
    /// (CopyFromParent), and no background, so the server never paints over a frame.
    pub fn child(&self, c: *mut Conn, parent: u32, w: u32, h: u32) -> u32 {
        unsafe {
            let id = (self.generate_id)(c);
            // In bit order of the mask: back pixmap None, border pixel 0, gravities, NotUseful.
            let values = [0, 0, GRAVITY_NORTH_WEST, GRAVITY_NORTH_WEST, 0];
            let mask = CW_BACK_PIXMAP | CW_BORDER_PIXEL | CW_BIT_GRAVITY | CW_WIN_GRAVITY | CW_BACKING_STORE;
            (self.create_window)(c, 0, id, parent, 0, 0, w.clamp(1, 65535) as u16, h.clamp(1, 65535) as u16, 0, WINDOW_CLASS_INPUT_OUTPUT, COPY_FROM_PARENT, mask, values.as_ptr());
            id
        }
    }

    /// Our connection's event mask on someone else's window (each client has its own).
    pub fn watch(&self, c: *mut Conn, window: u32) {
        let values = [EVENT_MASK_STRUCTURE_NOTIFY];
        unsafe { (self.change_window_attributes)(c, window, CW_EVENT_MASK, values.as_ptr()) };
    }

    pub fn resize(&self, c: *mut Conn, window: u32, w: u32, h: u32) {
        let values = [w.clamp(1, 65535), h.clamp(1, 65535)];
        unsafe { (self.configure_window)(c, window, CONFIG_WINDOW_WIDTH | CONFIG_WINDOW_HEIGHT, values.as_ptr()) };
    }
}

/// What happened to the watched window, from the events read.
#[derive(Default, Debug, PartialEq)]
pub struct Seen {
    pub size: Option<(u32, u32)>,
    pub destroyed: bool,
    /// Some(false) after an unmap (minimised), Some(true) after a map.
    pub mapped: Option<bool>,
    /// X errors: (major request, error code).
    pub errors: Vec<(u8, u8)>,
}

/// Reads every queued event; only `window`'s structure events count.
pub fn drain(x: &Xcb, c: *mut Conn, window: u32) -> Seen {
    let mut seen = Seen::default();
    unsafe {
        loop {
            let e = (x.poll_for_event)(c);
            if e.is_null() {
                break;
            }
            match (*e).response_type & 0x7f {
                ERROR => {
                    let err = &*e.cast::<GenericError>();
                    seen.errors.push((err.major_code, err.error_code));
                }
                CONFIGURE_NOTIFY => {
                    let ev = &*e.cast::<ConfigureNotify>();
                    if ev.window == window {
                        seen.size = Some((u32::from(ev.width), u32::from(ev.height)));
                    }
                }
                k @ (DESTROY_NOTIFY | UNMAP_NOTIFY | MAP_NOTIFY) => {
                    let ev = &*e.cast::<WindowNotify>();
                    if ev.window == window {
                        match k {
                            DESTROY_NOTIFY => seen.destroyed = true,
                            UNMAP_NOTIFY => seen.mapped = Some(false),
                            _ => seen.mapped = Some(true),
                        }
                    }
                }
                _ => {}
            }
            libc::free(e.cast());
        }
    }
    seen
}

pub struct Host {
    x: &'static Xcb,
    conn: *mut Conn,
    parent32: u32,
    child: u32,
    x_errors: std::collections::HashMap<(u8, u8), u64>,
}

pub fn is_ready(parent: u64) -> bool {
    parent != 0
}

impl Host {
    pub fn open(parent: u64, log: &mut dyn FnMut(&str)) -> Result<(Host, u32, u32), String> {
        let x = Xcb::load()?;
        let parent32 = u32::try_from(parent).map_err(|_| format!("{parent:#x} is no X window id"))?;
        unsafe {
            // DISPLAY is Wine's own (the process's environment): the same server as the window.
            let conn = (x.connect)(std::ptr::null(), std::ptr::null_mut());
            if (x.has_error)(conn) != 0 {
                (x.disconnect)(conn);
                return Err("xcb_connect failed (DISPLAY?)".into());
            }
            let (w, h) = match x.size(conn, parent32) {
                Ok(s) => s,
                Err(code) => {
                    (x.disconnect)(conn);
                    return Err(format!("the game window cannot be read (X error {code})"));
                }
            };
            // Size changes and unmaps (minimise) of the game window come to us as events.
            x.watch(conn, parent32);
            let child = x.child(conn, parent32, w, h);
            (x.map_window)(conn, child);
            (x.flush)(conn);
            log(&format!("vkback live: presenting into the game window {parent:#x} ({w}x{h}) through our child window {child:#x}"));
            Ok((Host { x, conn, parent32, child, x_errors: Default::default() }, w, h))
        }
    }

    pub fn create_surface(&self, entry: &ash::Entry, instance: &ash::Instance) -> Result<ash::vk::SurfaceKHR, String> {
        let xs = ash::khr::xcb_surface::Instance::new(entry, instance);
        unsafe {
            xs.create_xcb_surface(&ash::vk::XcbSurfaceCreateInfoKHR::default().connection(self.conn.cast()).window(self.child), None)
        }
        .map_err(|e| format!("xcb surface: {e}"))
    }

    pub fn poll(&mut self, log: &mut dyn FnMut(&str)) -> Seen {
        let seen = drain(self.x, self.conn, self.parent32);
        for &e in &seen.errors {
            let n = self.x_errors.entry(e).or_default();
            *n += 1;
            if *n == 1 {
                log(&format!("vkback live: X error {} on request {} of our window connection (each kind logged once)", e.1, e.0));
            }
        }
        seen
    }

    pub fn resize(&self, w: u32, h: u32) {
        self.x.resize(self.conn, self.child, w, h);
        // The size must be the server's before the surface's extent is asked for (Mesa asks on
        // the same connection, so a round trip after the request is enough).
        let _ = self.x.size(self.conn, self.child);
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        unsafe {
            // Gone already if the game window was destroyed (an error event nobody reads then).
            (self.x.destroy_window)(self.conn, self.child);
            (self.x.flush)(self.conn);
            (self.x.disconnect)(self.conn);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_xproto() {
        assert_eq!(std::mem::size_of::<GeometryReply>(), 24);
        assert_eq!(std::mem::size_of::<GenericEvent>(), 36);
        assert_eq!(std::mem::size_of::<GenericError>(), 36);
        assert_eq!(std::mem::size_of::<ConfigureNotify>(), 28);
        assert_eq!(std::mem::offset_of!(ConfigureNotify, width), 20);
        assert_eq!(std::mem::offset_of!(GenericError, major_code), 10);
    }

    /// Against the running X server (skipped without DISPLAY): a window made, watched, resized and
    /// destroyed, its events and errors decoded from the server's own bytes. The window is never
    /// mapped, so nothing shows.
    #[test]
    fn real_events_decode() {
        if std::env::var_os("DISPLAY").is_none() {
            eprintln!("no DISPLAY: skipped");
            return;
        }
        let x = Xcb::load().unwrap();
        unsafe {
            let c = (x.connect)(std::ptr::null(), std::ptr::null_mut());
            assert_eq!((x.has_error)(c), 0);
            let root = x.root(c);
            assert_ne!(root, 0);
            // A top-level window's configure goes to the window manager (it redirects the root's
            // children); one level down, as Wine's whole window is ours, it does not.
            let top = x.child(c, root, 200, 100);
            let parent = x.child(c, top, 64, 32);
            x.watch(c, parent);
            assert_eq!(x.size(c, parent), Ok((64, 32)));
            let child = x.child(c, parent, 64, 32);
            assert_eq!(x.size(c, child), Ok((64, 32)));
            x.resize(c, parent, 123, 45);
            assert_eq!(x.size(c, parent), Ok((123, 45)));
            let seen = drain(x, c, parent);
            assert_eq!(seen.size, Some((123, 45)));
            (x.destroy_window)(c, parent);
            x.resize(c, child, 10, 10);
            assert_eq!(x.size(c, child), Err(9));
            let seen = drain(x, c, parent);
            assert!(seen.destroyed);
            // ConfigureWindow (12) on the child, gone with its parent: BadWindow (3).
            assert_eq!(seen.errors, vec![(12, 3)]);
            (x.destroy_window)(c, top);
            (x.disconnect)(c);
        }
    }
}

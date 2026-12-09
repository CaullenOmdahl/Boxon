//! XMP v1.0 (`xmp-c11-v1`) C11 host dispatch table and capability-scoped runtime services.
//!
//! ## Ownership, Threading, and Dataflow
//! Each loaded native guest plugin receives an immutable pointer to an [`XmpHostV1`] table backed
//! by a heap-pinned [`PinnedPluginContext`] allocation whose address remains stable for the entire
//! plugin and process-exit lifecycle. Service vtables returned by [`XmpHostV1::query_service`]
//! (`"xmp.config.v1"`, `"xmp.input.v1"`, `"xmp.display.v1"`, `"xmp.vfs.loose_file.v1"`, and
//! `"xmp.cosave.v1"`) are either static read-only tables or sub-structs inside the same pinned
//! allocation, allowing concurrent invocations from arbitrary guest or host threads without
//! reallocating or invalidating borrowed C string pointers.

#![warn(missing_docs)]
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;

use boxon_hle::modules::display::{HdrOverride, hdr_override, set_hdr_override};
use boxon_hle::modules::gameinput::{
    PadFilterCallback, is_input_captured, register_pad_filter, set_input_captured,
    unregister_pad_filter,
};
use boxon_plugins::{LockedPlugin, Permissions, guest_visible_path};
use tempfile::NamedTempFile;

/// Major version of the XMP C11 host ABI implemented by Boxon.
pub const XMP_ABI_MAJOR: u16 = 1;
/// Minor version of the XMP C11 host ABI implemented by Boxon.
pub const XMP_ABI_MINOR: u16 = 0;

static RUNNER_VERSION_CSTR: &CStr = match CStr::from_bytes_with_nul(
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes(),
) {
    Ok(s) => s,
    Err(_) => c"0.1.0",
};

/// Cross-platform audit log of VFS loose-file overlay directories mounted during this process.
static MOUNTED_OVERLAY_ROOTS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Registers `dir` as a highest-priority `G:` loose-file VFS overlay root.
pub fn register_vfs_overlay_dir(dir: &Path) {
    #[cfg(windows)]
    boxon_hle::modules::files::add_overlay_root(dir);

    let mut roots = MOUNTED_OVERLAY_ROOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    roots.retain(|existing| existing != dir);
    roots.push(dir.to_path_buf());
}

/// Returns a snapshot of VFS overlay directories registered so far in registration order.
#[cfg(test)]
pub(crate) fn mounted_overlay_roots() -> Vec<PathBuf> {
    MOUNTED_OVERLAY_ROOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Clears the recorded overlay root list (test helper).
#[cfg(test)]
pub(crate) fn clear_recorded_overlay_roots() {
    #[cfg(windows)]
    boxon_hle::modules::files::clear_overlay_roots();
    MOUNTED_OVERLAY_ROOTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// C11 v1.0 host table (`xmp-c11-v1`) passed to `xmp_plugin_init(const XmpHostV1* host)`.
#[repr(C)]
pub struct XmpHostV1 {
    /// Byte size of [`XmpHostV1`] (`size_of::<XmpHostV1>() as u32`).
    pub size: u32,
    /// Major ABI version (`1`).
    pub abi_major: u16,
    /// Minor ABI version (`0`).
    pub abi_minor: u16,
    /// Opaque per-plugin host context passed back to `log` and `query_service`.
    pub ctx: *mut c_void,
    /// NUL-terminated runner identifier (`"boxon"`).
    pub runner_name: *const c_char,
    /// NUL-terminated runner semantic version string.
    pub runner_version: *const c_char,
    /// NUL-terminated execution plane (`"guest"`).
    pub plane: *const c_char,
    /// NUL-terminated binary target ABI (`"pe-x86_64"`).
    pub target_abi: *const c_char,
    /// NUL-terminated active presentation/graphics API (`"vulkan"`).
    pub graphics_api: *const c_char,
    /// NUL-terminated canonical title identifier (e.g. `"00000001"`).
    pub title_id: *const c_char,
    /// NUL-terminated title build version string (`""` when unspecified).
    pub title_version: *const c_char,
    /// NUL-terminated guest-visible path to the plugin's read-only store directory.
    pub plugin_root_dir: *const c_char,
    /// NUL-terminated guest-visible path to the plugin's isolated writable data directory.
    pub plugin_data_dir: *const c_char,
    /// Structured logging callback (`level`: 0=trace, 1=debug, 2=info, 3=warn, >=4=error).
    pub log: extern "C" fn(ctx: *mut c_void, level: i32, msg: *const c_char),
    /// Capability-gated service lookup returning a `#[repr(C)]` service vtable or null.
    pub query_service: extern "C" fn(ctx: *mut c_void, service_name: *const c_char) -> *const c_void,
}

/// C11 service table for `"xmp.config.v1"` backed by `PluginLockfile` settings and keybinds.
#[repr(C)]
pub struct XmpConfigV1 {
    /// Byte size of [`XmpConfigV1`].
    pub size: u32,
    /// Reserved alignment padding (`0`).
    pub reserved: u32,
    /// Opaque per-plugin context pointer.
    pub ctx: *mut c_void,
    /// Reads boolean setting `key` into `*out_val`; returns `true` when present and boolean.
    pub get_bool: extern "C" fn(ctx: *mut c_void, key: *const c_char, out_val: *mut bool) -> bool,
    /// Reads 64-bit signed integer setting `key` into `*out_val`; returns `true` when present.
    pub get_i64: extern "C" fn(ctx: *mut c_void, key: *const c_char, out_val: *mut i64) -> bool,
    /// Reads 64-bit floating-point setting `key` into `*out_val`; returns `true` when present.
    pub get_f64: extern "C" fn(ctx: *mut c_void, key: *const c_char, out_val: *mut f64) -> bool,
    /// Reads string setting `key`, writing a borrowed NUL-terminated UTF-8 pointer to `*out_str`.
    pub get_string:
        extern "C" fn(ctx: *mut c_void, key: *const c_char, out_str: *mut *const c_char) -> bool,
    /// Reads effective keybind `action_id`, writing borrowed NUL-terminated chord strings into
    /// `*out_key` and (if non-null) `*out_gamepad`.
    pub get_keybind: extern "C" fn(
        ctx: *mut c_void,
        action_id: *const c_char,
        out_key: *mut *const c_char,
        out_gamepad: *mut *const c_char,
    ) -> bool,
}

/// C11 service table for `"xmp.input.v1"` bridged to `boxon_hle::modules::gameinput`.
#[repr(C)]
pub struct XmpInputV1 {
    /// Byte size of [`XmpInputV1`].
    pub size: u32,
    /// Reserved alignment padding (`0`).
    pub reserved: u32,
    /// Registers or replaces a pre-title gamepad state filter identified by `filter_id`.
    pub register_pad_filter:
        extern "C" fn(filter_id: u64, cb: Option<PadFilterCallback>, user: *mut c_void) -> bool,
    /// Unregisters the gamepad state filter identified by `filter_id`.
    pub unregister_pad_filter: extern "C" fn(filter_id: u64),
    /// Sets whether controller input is captured (masked from the title) by a plugin overlay.
    pub set_input_captured: extern "C" fn(captured: bool),
    /// Returns `true` when controller input is currently captured.
    pub is_input_captured: extern "C" fn() -> bool,
}

/// C11 service table for `"xmp.display.v1"` bridged to `boxon_hle::modules::display`.
#[repr(C)]
pub struct XmpDisplayV1 {
    /// Byte size of [`XmpDisplayV1`].
    pub size: u32,
    /// Reserved alignment padding (`0`).
    pub reserved: u32,
    /// Applies `HdrOverride` when `override_info` is non-null, or resets to default SDR when null.
    pub set_hdr_override: extern "C" fn(override_info: *const HdrOverride),
    /// Writes the active `HdrOverride` into `*out_info` (if non-null) and returns `true` if set.
    pub get_hdr_override: extern "C" fn(out_info: *mut HdrOverride) -> bool,
}

/// C11 service table for `"xmp.vfs.loose_file.v1"` bridged to `boxon_hle::modules::files`.
#[repr(C)]
pub struct XmpVfsLooseFileV1 {
    /// Byte size of [`XmpVfsLooseFileV1`].
    pub size: u32,
    /// Reserved alignment padding (`0`).
    pub reserved: u32,
    /// Registers a UTF-8 directory path as a highest-priority `G:` loose-file overlay root.
    pub add_overlay_root: extern "C" fn(utf8_root_path: *const c_char) -> bool,
}

/// C11 service table for `"xmp.cosave.v1"` reading and atomically writing `<data_dir>/cosave.bin`.
#[repr(C)]
pub struct XmpCosaveV1 {
    /// Byte size of [`XmpCosaveV1`].
    pub size: u32,
    /// Reserved alignment padding (`0`).
    pub reserved: u32,
    /// Opaque per-plugin context pointer.
    pub ctx: *mut c_void,
    /// Returns `true` if `<plugin_data_dir>/cosave.bin` currently exists on disk.
    pub exists: extern "C" fn(ctx: *mut c_void) -> bool,
    /// Reads `<plugin_data_dir>/cosave.bin` into `out_buf[..buf_cap]` and writes the total byte
    /// length into `*out_len` (pass `out_buf == null` and `buf_cap == 0` to query size).
    pub read: extern "C" fn(
        ctx: *mut c_void,
        out_buf: *mut u8,
        buf_cap: usize,
        out_len: *mut usize,
    ) -> bool,
    /// Atomically writes `data[..len]` to `<plugin_data_dir>/cosave.bin`.
    pub write: extern "C" fn(ctx: *mut c_void, data: *const u8, len: usize) -> bool,
}

static INPUT_SERVICE_V1: XmpInputV1 = XmpInputV1 {
    size: size_of::<XmpInputV1>() as u32,
    reserved: 0,
    register_pad_filter: svc_input_register_pad_filter,
    unregister_pad_filter: svc_input_unregister_pad_filter,
    set_input_captured: svc_input_set_captured,
    is_input_captured: svc_input_is_captured,
};

static DISPLAY_SERVICE_V1: XmpDisplayV1 = XmpDisplayV1 {
    size: size_of::<XmpDisplayV1>() as u32,
    reserved: 0,
    set_hdr_override: svc_display_set_hdr_override,
    get_hdr_override: svc_display_get_hdr_override,
};

static VFS_SERVICE_V1: XmpVfsLooseFileV1 = XmpVfsLooseFileV1 {
    size: size_of::<XmpVfsLooseFileV1>() as u32,
    reserved: 0,
    add_overlay_root: svc_vfs_add_overlay_root,
};

// SAFETY: `XmpInputV1`, `XmpDisplayV1`, and `XmpVfsLooseFileV1` hold only plain integer sizes and
// stateless `extern "C"` function pointers.
unsafe impl Sync for XmpInputV1 {}
// SAFETY: As above.
unsafe impl Sync for XmpDisplayV1 {}
// SAFETY: As above.
unsafe impl Sync for XmpVfsLooseFileV1 {}

struct PluginContextInner {
    plugin_id: String,
    permissions: Permissions,
    data_dir: PathBuf,
    title_id_c: CString,
    title_version_c: CString,
    root_dir_c: CString,
    data_dir_c: CString,
    settings: BTreeMap<String, serde_json::Value>,
    string_settings: BTreeMap<String, CString>,
    keybinds: BTreeMap<String, (CString, CString)>,
    host: XmpHostV1,
    config_svc: XmpConfigV1,
    cosave_svc: XmpCosaveV1,
}

/// Heap-pinned C11 host context owning an [`XmpHostV1`] table and its backing UTF-8 strings.
pub struct PinnedPluginContext {
    raw: *mut PluginContextInner,
}

// SAFETY: Once constructed, `PluginContextInner` is never mutated; all interior maps and `CString`s
// are read-only and all runtime bridges use thread-safe synchronization.
unsafe impl Send for PinnedPluginContext {}
// SAFETY: As above.
unsafe impl Sync for PinnedPluginContext {}

impl Drop for PinnedPluginContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was allocated once via `Box::into_raw` in `PinnedPluginContext::new`.
            unsafe { drop(Box::from_raw(self.raw)) };
            self.raw = ptr::null_mut();
        }
    }
}

fn sanitize_cstring(raw: &str) -> CString {
    if let Ok(cs) = CString::new(raw) {
        cs
    } else {
        let cleaned: Vec<u8> = raw.bytes().filter(|&b| b != 0).collect();
        CString::new(cleaned).expect("NUL bytes filtered")
    }
}

impl PinnedPluginContext {
    /// Builds a heap-pinned [`PinnedPluginContext`] for `plugin` under `title_id` and `title_version`.
    pub fn new(plugin: &LockedPlugin, title_id: &str, title_version: Option<&str>) -> Self {
        let guest_root = plugin.guest_install_dir();
        let guest_data = plugin.guest_data_dir();
        let mut string_settings = BTreeMap::new();
        for (k, v) in &plugin.settings {
            if let Some(s) = v.as_str() {
                string_settings.insert(k.clone(), sanitize_cstring(s));
            }
        }
        let mut keybinds = BTreeMap::new();
        for kb in &plugin.keybinds {
            let key_c = sanitize_cstring(&kb.key);
            let gp_c = sanitize_cstring(kb.chord_gamepad.as_deref().unwrap_or(""));
            keybinds.insert(kb.id.clone(), (key_c, gp_c));
        }

        let boxed = Box::new(PluginContextInner {
            plugin_id: plugin.id.clone(),
            permissions: plugin.permissions.clone(),
            data_dir: guest_data.clone(),
            title_id_c: sanitize_cstring(title_id),
            title_version_c: sanitize_cstring(title_version.unwrap_or("")),
            root_dir_c: sanitize_cstring(&guest_root.to_string_lossy()),
            data_dir_c: sanitize_cstring(&guest_data.to_string_lossy()),
            settings: plugin.settings.clone(),
            string_settings,
            keybinds,
            host: XmpHostV1 {
                size: size_of::<XmpHostV1>() as u32,
                abi_major: XMP_ABI_MAJOR,
                abi_minor: XMP_ABI_MINOR,
                ctx: ptr::null_mut(),
                runner_name: c"boxon".as_ptr(),
                runner_version: RUNNER_VERSION_CSTR.as_ptr(),
                plane: c"guest".as_ptr(),
                target_abi: c"pe-x86_64".as_ptr(),
                graphics_api: c"vulkan".as_ptr(),
                title_id: ptr::null(),
                title_version: ptr::null(),
                plugin_root_dir: ptr::null(),
                plugin_data_dir: ptr::null(),
                log: host_log,
                query_service: host_query_service,
            },
            config_svc: XmpConfigV1 {
                size: size_of::<XmpConfigV1>() as u32,
                reserved: 0,
                ctx: ptr::null_mut(),
                get_bool: svc_config_get_bool,
                get_i64: svc_config_get_i64,
                get_f64: svc_config_get_f64,
                get_string: svc_config_get_string,
                get_keybind: svc_config_get_keybind,
            },
            cosave_svc: XmpCosaveV1 {
                size: size_of::<XmpCosaveV1>() as u32,
                reserved: 0,
                ctx: ptr::null_mut(),
                exists: svc_cosave_exists,
                read: svc_cosave_read,
                write: svc_cosave_write,
            },
        });

        let raw = Box::into_raw(boxed);
        let ctx_void = raw.cast::<c_void>();
        // SAFETY: `raw` is uniquely owned here prior to exposing any shared pointer; raw field
        // writes bind stable self-pointers without creating an aliasing `&mut` after publication.
        unsafe {
            (*raw).host.ctx = ctx_void;
            (*raw).host.title_id = (*raw).title_id_c.as_ptr();
            (*raw).host.title_version = (*raw).title_version_c.as_ptr();
            (*raw).host.plugin_root_dir = (*raw).root_dir_c.as_ptr();
            (*raw).host.plugin_data_dir = (*raw).data_dir_c.as_ptr();
            (*raw).config_svc.ctx = ctx_void;
            (*raw).cosave_svc.ctx = ctx_void;
        }
        Self { raw }
    }

    /// Returns a stable `*const XmpHostV1` pointer valid for the lifetime of this context.
    pub fn host_ptr(&self) -> *const XmpHostV1 {
        // SAFETY: `self.raw` is non-null and immutable while `self` is alive.
        unsafe { &raw const (*self.raw).host }
    }
}

fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller across the C11 ABI passes a NUL-terminated string pointer.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

fn inner_ref<'a>(ctx: *mut c_void) -> Option<&'a PluginContextInner> {
    if ctx.is_null() {
        return None;
    }
    // SAFETY: `ctx` was initialized from `Box::into_raw` on `PluginContextInner` and is read-only.
    Some(unsafe { &*ctx.cast::<PluginContextInner>() })
}

extern "C" fn host_log(ctx: *mut c_void, level: i32, msg: *const c_char) {
    let plugin_id = inner_ref(ctx).map_or("unknown", |c| c.plugin_id.as_str());
    let text = if msg.is_null() {
        return;
    } else {
        // SAFETY: C11 ABI requires `msg` to be NUL-terminated.
        unsafe { CStr::from_ptr(msg) }.to_string_lossy()
    };
    match level {
        ..=0 => tracing::trace!(plugin = %plugin_id, "{text}"),
        1 => tracing::debug!(plugin = %plugin_id, "{text}"),
        2 => tracing::info!(plugin = %plugin_id, "{text}"),
        3 => tracing::warn!(plugin = %plugin_id, "{text}"),
        _ => tracing::error!(plugin = %plugin_id, "{text}"),
    }
}

fn gate_service(allowed: bool, plugin_id: &str, svc: &str, perm: &str, p: *const c_void) -> *const c_void {
    if allowed {
        p
    } else {
        tracing::warn!(plugin = %plugin_id, "denied '{svc}': missing permissions.{perm}");
        ptr::null()
    }
}

extern "C" fn host_query_service(ctx: *mut c_void, service_name: *const c_char) -> *const c_void {
    let (Some(inner), Some(name)) = (inner_ref(ctx), cstr_to_str(service_name)) else {
        return ptr::null();
    };
    let id = &inner.plugin_id;
    let p = &inner.permissions;
    match name {
        "xmp.config.v1" => (&raw const inner.config_svc).cast::<c_void>(),
        "xmp.input.v1" => gate_service(
            p.input_capture || p.overlay_ui,
            id,
            name,
            "input_capture",
            (&raw const INPUT_SERVICE_V1).cast::<c_void>(),
        ),
        "xmp.display.v1" => gate_service(
            p.display_hdr,
            id,
            name,
            "display_hdr",
            (&raw const DISPLAY_SERVICE_V1).cast::<c_void>(),
        ),
        "xmp.vfs.loose_file.v1" => gate_service(
            p.vfs_loose_file,
            id,
            name,
            "vfs_loose_file",
            (&raw const VFS_SERVICE_V1).cast::<c_void>(),
        ),
        "xmp.cosave.v1" => gate_service(
            p.save_mutation,
            id,
            name,
            "save_mutation",
            (&raw const inner.cosave_svc).cast::<c_void>(),
        ),
        _ => ptr::null(),
    }
}

fn write_setting<T>(
    ctx: *mut c_void,
    key: *const c_char,
    out_val: *mut T,
    extract: impl FnOnce(&PluginContextInner, &str) -> Option<T>,
) -> bool {
    let (Some(inner), Some(k)) = (inner_ref(ctx), cstr_to_str(key)) else {
        return false;
    };
    if out_val.is_null() {
        return false;
    }
    let Some(val) = extract(inner, k) else {
        return false;
    };
    // SAFETY: `out_val` was checked non-null and points to caller-owned storage.
    unsafe { out_val.write(val) };
    true
}

extern "C" fn svc_config_get_bool(ctx: *mut c_void, key: *const c_char, out_val: *mut bool) -> bool {
    write_setting(ctx, key, out_val, |i, k| i.settings.get(k).and_then(serde_json::Value::as_bool))
}

extern "C" fn svc_config_get_i64(ctx: *mut c_void, key: *const c_char, out_val: *mut i64) -> bool {
    write_setting(ctx, key, out_val, |i, k| i.settings.get(k).and_then(serde_json::Value::as_i64))
}

extern "C" fn svc_config_get_f64(ctx: *mut c_void, key: *const c_char, out_val: *mut f64) -> bool {
    write_setting(ctx, key, out_val, |i, k| i.settings.get(k).and_then(serde_json::Value::as_f64))
}

extern "C" fn svc_config_get_string(
    ctx: *mut c_void,
    key: *const c_char,
    out_str: *mut *const c_char,
) -> bool {
    write_setting(ctx, key, out_str, |i, k| {
        i.string_settings.get(k).map(|cs| cs.as_ptr())
    })
}

extern "C" fn svc_config_get_keybind(
    ctx: *mut c_void,
    action_id: *const c_char,
    out_key: *mut *const c_char,
    out_gamepad: *mut *const c_char,
) -> bool {
    let (Some(inner), Some(action)) = (inner_ref(ctx), cstr_to_str(action_id)) else {
        return false;
    };
    if out_key.is_null() {
        return false;
    }
    let Some((kb_c, gp_c)) = inner.keybinds.get(action) else {
        return false;
    };
    // SAFETY: `out_key` is non-null and `out_gamepad` is checked before writing.
    unsafe {
        out_key.write(kb_c.as_ptr());
        if !out_gamepad.is_null() {
            out_gamepad.write(gp_c.as_ptr());
        }
    }
    true
}

extern "C" fn svc_input_register_pad_filter(
    filter_id: u64,
    cb: Option<PadFilterCallback>,
    user: *mut c_void,
) -> bool {
    let Some(callback) = cb else {
        return false;
    };
    register_pad_filter(filter_id, callback, user as usize);
    true
}

extern "C" fn svc_input_unregister_pad_filter(filter_id: u64) {
    unregister_pad_filter(filter_id);
}

extern "C" fn svc_input_set_captured(captured: bool) {
    set_input_captured(captured);
}

extern "C" fn svc_input_is_captured() -> bool {
    is_input_captured()
}

extern "C" fn svc_display_set_hdr_override(override_info: *const HdrOverride) {
    if override_info.is_null() {
        set_hdr_override(None);
    } else {
        // SAFETY: Non-null `override_info` points to a caller-supplied `#[repr(C)] HdrOverride`.
        let copy = unsafe { override_info.read() };
        set_hdr_override(Some(copy));
    }
}

extern "C" fn svc_display_get_hdr_override(out_info: *mut HdrOverride) -> bool {
    match hdr_override() {
        Some(active) => {
            if !out_info.is_null() {
                // SAFETY: Non-null `out_info` points to caller-allocated `HdrOverride` storage.
                unsafe { out_info.write(active) };
            }
            true
        }
        None => false,
    }
}

extern "C" fn svc_vfs_add_overlay_root(utf8_root_path: *const c_char) -> bool {
    let Some(raw) = cstr_to_str(utf8_root_path).map(str::trim) else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let visible = guest_visible_path(Path::new(raw));
    register_vfs_overlay_dir(&visible);
    true
}

fn cosave_path(inner: &PluginContextInner) -> PathBuf {
    inner.data_dir.join("cosave.bin")
}

extern "C" fn svc_cosave_exists(ctx: *mut c_void) -> bool {
    inner_ref(ctx).is_some_and(|inner| cosave_path(inner).is_file())
}

extern "C" fn svc_cosave_read(
    ctx: *mut c_void,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> bool {
    let Some(inner) = inner_ref(ctx) else {
        return false;
    };
    let Ok(bytes) = std::fs::read(cosave_path(inner)) else {
        if !out_len.is_null() {
            // SAFETY: `out_len` was checked non-null.
            unsafe { out_len.write(0) };
        }
        return false;
    };
    if !out_len.is_null() {
        // SAFETY: `out_len` was checked non-null.
        unsafe { out_len.write(bytes.len()) };
    }
    if out_buf.is_null() {
        return buf_cap == 0;
    }
    if buf_cap < bytes.len() {
        return false;
    }
    if !bytes.is_empty() {
        // SAFETY: `out_buf` is non-null with at least `bytes.len()` writable capacity.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len()) };
    }
    true
}

extern "C" fn svc_cosave_write(ctx: *mut c_void, data: *const u8, len: usize) -> bool {
    let Some(inner) = inner_ref(ctx) else {
        return false;
    };
    if len > 0 && data.is_null() {
        return false;
    }
    let slice: &[u8] = if len == 0 {
        &[]
    } else {
        // SAFETY: `data` is non-null and valid for `len` bytes per the C11 caller contract.
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    if std::fs::create_dir_all(&inner.data_dir).is_err() {
        return false;
    }
    let Ok(mut tmp) = NamedTempFile::new_in(&inner.data_dir) else {
        return false;
    };
    if tmp.write_all(slice).is_err() || tmp.flush().is_err() {
        return false;
    }
    tmp.persist(cosave_path(inner)).is_ok()
}

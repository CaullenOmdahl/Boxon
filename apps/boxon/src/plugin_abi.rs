//! XMP v1.0 (`xmp-c11-v1`) C11 host dispatch table and capability-scoped runtime services.
//!
//! ## Ownership, Threading, and Dataflow
//! Each loaded native guest plugin receives an immutable pointer to an [`XmpHostV1`] table backed
//! by a heap-pinned [`PinnedPluginContext`] allocation whose address remains stable for the entire
//! plugin and process-exit lifecycle. Service vtables returned by [`XmpHostV1::query_service`]
//! (`"xmp.config.v1"`, `"xmp.input.v1"`, `"xmp.display.v1"`, `"xmp.vfs.loose_file.v1"`, and
//! `"xmp.cosave.v1"`) reside inside the same pinned allocation and match `include/xmp_abi.h` and
//! `include/xmp_services.h` byte-for-byte across Win64 PE (`pe-x86_64`) and Linux ELF
//! (`elf-x86_64`), allowing concurrent invocations from guest or host threads without reallocating
//! or invalidating borrowed [`XmpStr`] pointers.

#![warn(missing_docs)]
#![cfg_attr(not(windows), allow(dead_code))]

use std::{
    cmp::Reverse, collections::BTreeMap,
    ffi::{CStr, CString, c_char, c_void}, io::Write,
    mem::{align_of, offset_of, size_of}, path::{Path, PathBuf}, ptr,
    sync::{Mutex, atomic::{AtomicU32, AtomicU64, Ordering}},
};
use boxon_hle::modules::display::{HdrOverride, hdr_override, set_hdr_override};
use boxon_hle::modules::gameinput::{PluginPadState, register_pad_filter, set_input_captured, unregister_pad_filter};
use boxon_plugins::{LockedPlugin, Permissions};
use tempfile::NamedTempFile;

/// Major version of the XMP C11 host ABI implemented by Boxon (`XMP_ABI_MAJOR`).
pub const XMP_ABI_MAJOR: u16 = 1;
/// Minor version of the XMP C11 host ABI implemented by Boxon (`XMP_ABI_MINOR`).
pub const XMP_ABI_MINOR: u16 = 0;
/// Fixed-width 32-bit status code returned across all XMP ABI boundaries (`xmp_status_t`).
pub type XmpStatus = i32;
/// Operation completed successfully (`XMP_OK`).
pub const XMP_OK: XmpStatus = 0;
/// Null pointer, malformed UTF-8, or invalid parameter value (`XMP_ERR_INVALID_ARG`).
pub const XMP_ERR_INVALID_ARG: XmpStatus = -1;
/// Requested ABI major/minor version is incompatible with the host (`XMP_ERR_ABI_MISMATCH`).
pub const XMP_ERR_ABI_MISMATCH: XmpStatus = -2;
/// Requested service or operation is not supported by this runner (`XMP_ERR_NOT_SUPPORTED`).
pub const XMP_ERR_NOT_SUPPORTED: XmpStatus = -3;
/// Conflicting patch, hook, or state mutation (`XMP_ERR_CONFLICT`).
pub const XMP_ERR_CONFLICT: XmpStatus = -4;
/// Callback or API invoked from a thread violating guest affinity (`XMP_ERR_WRONG_THREAD`).
pub const XMP_ERR_WRONG_THREAD: XmpStatus = -5;
/// Target offset or range exceeds mapped image bounds (`XMP_ERR_OUT_OF_BOUNDS`).
pub const XMP_ERR_OUT_OF_BOUNDS: XmpStatus = -6;
/// Unexpected internal host or I/O failure (`XMP_ERR_INTERNAL`).
pub const XMP_ERR_INTERNAL: XmpStatus = -7;
/// Plugin manifest lacks the required capability permission (`XMP_ERR_PERMISSION_DENIED`).
pub const XMP_ERR_PERMISSION_DENIED: XmpStatus = -8;
/// Requested setting, keybind, handle, file, or co-save record does not exist (`XMP_ERR_NOT_FOUND`).
pub const XMP_ERR_NOT_FOUND: XmpStatus = -9;
/// Caller-provided output buffer is smaller than required (`XMP_ERR_BUFFER_TOO_SMALL`).
pub const XMP_ERR_BUFFER_TOO_SMALL: XmpStatus = -10;

/// Non-owning UTF-8 byte slice (`xmp_str_t`); host strings guarantee `data[len] == '\0'`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XmpStr {
    /// Pointer to UTF-8 bytes (NUL-terminated at `data[len]` when host-supplied).
    pub data: *const c_char,
    /// Byte length excluding any trailing NUL terminator.
    pub len: usize,
}
impl XmpStr {
    /// Constructs a NUL-terminated [`XmpStr`] from a static [`CStr`].
    pub const fn from_static_cstr(s: &'static CStr) -> Self {
        Self { data: s.as_ptr(), len: s.to_bytes().len() }
    }
    const fn null() -> Self { Self { data: ptr::null(), len: 0 } }
    fn from_cstring(s: &CString) -> Self { Self { data: s.as_ptr(), len: s.as_bytes().len() } }
}

/// Opaque 64-bit resource or registration handle (`xmp_handle_t`; `id == 0` is invalid/null).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct XmpHandle {
    /// Non-zero opaque identifier (`0` represents `XMP_HANDLE_NULL_ID`).
    pub id: u64,
}
pub(crate) const XMP_HANDLE_NULL: XmpHandle = XmpHandle { id: 0 };

type QueryServiceFn = extern "C" fn(*mut c_void, *const c_char, u16, u16, *mut *const c_void) -> XmpStatus;
/// C11 v1.0 host context table (`xmp_host_v1_t`) passed to `xmp_plugin_init(const xmp_host_v1_t*)`.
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
    /// Runner identifier (`"boxon"`).
    pub runner_name: XmpStr,
    /// Runner semantic version string.
    pub runner_version: XmpStr,
    /// Execution plane (`"guest"`).
    pub plane: XmpStr,
    /// Binary target ABI (`"pe-x86_64"`).
    pub target_abi: XmpStr,
    /// Active presentation/graphics API (`"vulkan"`).
    pub graphics_api: XmpStr,
    /// Canonical 8-hex-digit title identifier (e.g. `"00000001"`).
    pub title_id: XmpStr,
    /// Title build version string (`""` when unspecified).
    pub title_version: XmpStr,
    /// Guest-visible path to the plugin's read-only store directory.
    pub plugin_root_dir: XmpStr,
    /// Guest-visible path to the plugin's isolated writable data directory.
    pub plugin_data_dir: XmpStr,
    /// Structured logging callback (`level`: `0=trace, 1=debug, 2=info, 3=warn, >=4=error`).
    pub log: extern "C" fn(ctx: *mut c_void, level: i32, message: XmpStr),
    /// Capability-gated service lookup writing a `#[repr(C)]` vtable pointer to `*out_vtable`.
    pub query_service: QueryServiceFn,
}

/// Resolved keyboard virtual-key + modifier chord and gamepad button chord (`xmp_keybind_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XmpKeybind {
    /// Win32 Virtual-Key code (`VK_*`, or `0` if unbound).
    pub key_code: u32,
    /// Bitmask of `XMP_KEYMOD_*` modifier flags.
    pub modifiers: u32,
    /// Bitmask of `XMP_PAD_*` gamepad chord buttons (`0` if unbound).
    pub pad_chord_mask: u32,
    /// Reserved zero-initialized field (`0`).
    pub reserved: u32,
}

type GetStringFn = extern "C" fn(*mut c_void, *const c_char, *mut c_char, usize, *mut usize) -> XmpStatus;
/// C11 service vtable for `"xmp.config.v1"` (`xmp_config_service_v1_t`).
#[repr(C)]
pub struct XmpConfigV1 {
    /// Byte size of [`XmpConfigV1`].
    pub size: u32,
    /// Service major version (`1`).
    pub version_major: u16,
    /// Service minor version (`0`).
    pub version_minor: u16,
    /// Opaque per-plugin context pointer.
    pub ctx: *mut c_void,
    /// Reads boolean setting `key` into `*out_value`.
    pub get_bool: extern "C" fn(*mut c_void, *const c_char, *mut bool) -> XmpStatus,
    /// Reads 64-bit signed integer setting `key` into `*out_value`.
    pub get_i64: extern "C" fn(*mut c_void, *const c_char, *mut i64) -> XmpStatus,
    /// Reads 64-bit floating-point setting `key` into `*out_value`.
    pub get_f64: extern "C" fn(*mut c_void, *const c_char, *mut f64) -> XmpStatus,
    /// Copies NUL-terminated UTF-8 string setting `key` into `out_buf[..buf_cap]`, writing byte len to `*out_len`.
    pub get_string: GetStringFn,
    /// Reads effective keybind `keybind_id` into `*out_binding`.
    pub get_keybind: extern "C" fn(*mut c_void, *const c_char, *mut XmpKeybind) -> XmpStatus,
}

/// Mutable controller state passed to `xmp.input.v1` pad filter callbacks (`xmp_pad_state_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XmpPadState {
    /// Monotonically increasing controller state packet sequence counter.
    pub packet_number: u32,
    /// Bitmask of `XMP_PAD_*` button flags.
    pub buttons: u32,
    /// Left analog trigger normalized to `[0.0, 1.0]`.
    pub left_trigger: f32,
    /// Right analog trigger normalized to `[0.0, 1.0]`.
    pub right_trigger: f32,
    /// Left thumbstick X axis normalized to `[-1.0, 1.0]`.
    pub thumb_lx: f32,
    /// Left thumbstick Y axis normalized to `[-1.0, 1.0]`.
    pub thumb_ly: f32,
    /// Right thumbstick X axis normalized to `[-1.0, 1.0]`.
    pub thumb_rx: f32,
    /// Right thumbstick Y axis normalized to `[-1.0, 1.0]`.
    pub thumb_ry: f32,
}

/// Synchronous gamepad filter callback signature (`xmp_pad_filter_cb_t`).
pub type XmpPadFilterCb = extern "C" fn(controller_index: u32, inout_state: *mut XmpPadState, user_data: *mut c_void);
type RegisterPadFilterFn = extern "C" fn(*mut c_void, i32, Option<XmpPadFilterCb>, *mut c_void, *mut XmpHandle) -> XmpStatus;
/// C11 service vtable for `"xmp.input.v1"` (`xmp_input_service_v1_t`).
#[repr(C)]
pub struct XmpInputV1 {
    /// Byte size of [`XmpInputV1`].
    pub size: u32,
    /// Service major version (`1`).
    pub version_major: u16,
    /// Service minor version (`0`).
    pub version_minor: u16,
    /// Opaque per-plugin context pointer.
    pub ctx: *mut c_void,
    /// Registers a priority-ordered gamepad state filter and writes its handle to `*out_handle`.
    pub register_pad_filter: RegisterPadFilterFn,
    /// Unregisters a previously registered gamepad state filter handle.
    pub unregister_pad_filter: extern "C" fn(*mut c_void, XmpHandle) -> XmpStatus,
    /// Sets whether controller input is captured (masked from the title) by an active plugin UI.
    pub set_input_captured: extern "C" fn(*mut c_void, bool) -> XmpStatus,
}

/// Swapchain HDR and tone-map luminance override parameters (`xmp_hdr_config_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XmpHdrConfig {
    /// Whether HDR output is enabled (`true`) or forced to SDR (`false`).
    pub enabled: bool,
    /// Reserved alignment bytes (`[0; 3]`).
    pub reserved: [u8; 3],
    /// Peak display luminance in nits.
    pub max_luminance: f32,
    /// Minimum black-level luminance in nits.
    pub min_luminance: f32,
    /// Maximum full-frame luminance in nits.
    pub max_full_frame_luminance: f32,
}

/// Active swapchain/output display characteristics (`xmp_display_info_t`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct XmpDisplayInfo {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Nominal refresh rate in Hz.
    pub refresh_hz: f32,
    /// Whether the runner/display pipeline supports HDR overrides.
    pub hdr_supported: bool,
    /// Whether HDR output is currently active.
    pub hdr_active: bool,
    /// Reserved alignment bytes (`[0; 2]`).
    pub reserved: [u8; 2],
    /// Native or overridden peak luminance in nits.
    pub native_max_luminance: f32,
}

/// C11 service vtable for `"xmp.display.v1"` (`xmp_display_service_v1_t`).
#[repr(C)]
pub struct XmpDisplayV1 {
    /// Byte size of [`XmpDisplayV1`].
    pub size: u32,
    /// Service major version (`1`).
    pub version_major: u16,
    /// Service minor version (`0`).
    pub version_minor: u16,
    /// Opaque per-plugin context pointer.
    pub ctx: *mut c_void,
    /// Applies an HDR luminance configuration override.
    pub set_hdr_override: extern "C" fn(*mut c_void, *const XmpHdrConfig) -> XmpStatus,
    /// Queries current output resolution, refresh rate, and HDR state into `*out_info`.
    pub get_display_info: extern "C" fn(*mut c_void, *mut XmpDisplayInfo) -> XmpStatus,
}

type VfsRuleFn = extern "C" fn(*mut c_void, *const c_char, *const c_char, i32, *mut XmpHandle) -> XmpStatus;
/// C11 service vtable for `"xmp.vfs.loose_file.v1"` (`xmp_vfs_loose_file_service_v1_t`).
#[repr(C)]
pub struct XmpVfsLooseFileV1 {
    /// Byte size of [`XmpVfsLooseFileV1`].
    pub size: u32,
    /// Service major version (`1`).
    pub version_major: u16,
    /// Service minor version (`0`).
    pub version_minor: u16,
    /// Opaque per-plugin context pointer.
    pub ctx: *mut c_void,
    /// Mounts `host_dir_path` onto `G:` under `virtual_prefix` with `priority`.
    pub mount_overlay_dir: VfsRuleFn,
    /// Redirects a single virtual `G:` file path to `replacement_host_path` with `priority`.
    pub redirect_file: VfsRuleFn,
    /// Unmounts a previously registered overlay directory or single-file redirection rule.
    pub unmount: extern "C" fn(*mut c_void, XmpHandle) -> XmpStatus,
}

type ReadBlobFn = extern "C" fn(*mut c_void, *const c_char, *const c_char, *mut u8, usize, *mut usize) -> XmpStatus;
type WriteBlobFn = extern "C" fn(*mut c_void, *const c_char, *const c_char, *const u8, usize) -> XmpStatus;
/// C11 service vtable for `"xmp.cosave.v1"` (`xmp_cosave_service_v1_t`).
#[repr(C)]
pub struct XmpCosaveV1 {
    /// Byte size of [`XmpCosaveV1`].
    pub size: u32,
    /// Service major version (`1`).
    pub version_major: u16,
    /// Service minor version (`0`).
    pub version_minor: u16,
    /// Opaque per-plugin context pointer.
    pub ctx: *mut c_void,
    /// Reads `<data_dir>/cosave/<slot>__<key>.bin` into `out_buf[..buf_cap]`, writing byte len to `*out_len`.
    pub read_blob: ReadBlobFn,
    /// Atomically persists `data[..data_len]` to `<data_dir>/cosave/<slot>__<key>.bin`.
    pub write_blob: WriteBlobFn,
}

const _: () = {
    assert!(size_of::<XmpStr>() == 16 && align_of::<XmpStr>() == 8 && size_of::<XmpHandle>() == 8);
    assert!(size_of::<XmpHostV1>() == 176 && align_of::<XmpHostV1>() == 8);
    assert!(offset_of!(XmpHostV1, ctx) == 8 && offset_of!(XmpHostV1, runner_name) == 16);
    assert!(offset_of!(XmpHostV1, plugin_data_dir) == 144 && offset_of!(XmpHostV1, log) == 160);
    assert!(offset_of!(XmpHostV1, query_service) == 168 && size_of::<XmpKeybind>() == 16);
    assert!(size_of::<XmpConfigV1>() == 56 && size_of::<XmpPadState>() == 32);
    assert!(size_of::<XmpInputV1>() == 40 && size_of::<XmpHdrConfig>() == 16);
    assert!(size_of::<XmpDisplayInfo>() == 20 && size_of::<XmpDisplayV1>() == 32);
    assert!(size_of::<XmpVfsLooseFileV1>() == 40 && size_of::<XmpCosaveV1>() == 32);
};

static RUNNER_VERSION_CSTR: &CStr = match CStr::from_bytes_with_nul(concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes()) {
    Ok(s) => s, Err(_) => c"0.1.0",
};
const XMP_BRIDGE_FILTER_ID: u64 = 0x584D_505F_5041_4431;
pub(crate) static NEXT_HANDLE_ID: AtomicU64 = AtomicU64::new(1);
static PAD_PACKET_SEQ: AtomicU32 = AtomicU32::new(1);
#[derive(Clone, Copy)]
struct XmpPadFilterEntry { id: u64, priority: i32, cb: XmpPadFilterCb, user_data: usize }
static XMP_PAD_FILTERS: Mutex<Vec<XmpPadFilterEntry>> = Mutex::new(Vec::new());
/// Registers `dir` as a `G:` loose-file VFS overlay root (`priority = 0`).
pub fn register_vfs_overlay_dir(dir: &Path) { crate::plugin_host::vfs_register_static_root(dir); }
pub(crate) fn clear_all_pad_filters() {
    XMP_PAD_FILTERS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    unregister_pad_filter(XMP_BRIDGE_FILTER_ID);
}
struct PluginContextInner {
    plugin_id: String, permissions: Permissions, data_dir: PathBuf,
    title_id_c: CString, title_version_c: CString, root_dir_c: CString, data_dir_c: CString,
    settings: BTreeMap<String, serde_json::Value>, keybinds: BTreeMap<String, XmpKeybind>,
    host: XmpHostV1, config_svc: XmpConfigV1, input_svc: XmpInputV1,
    display_svc: XmpDisplayV1, vfs_svc: XmpVfsLooseFileV1, cosave_svc: XmpCosaveV1,
}
/// Heap-pinned C11 host context owning an [`XmpHostV1`] table, service vtables, and UTF-8 strings.
pub struct PinnedPluginContext { raw: *mut PluginContextInner }
// SAFETY: `PluginContextInner` fields are immutable after publication; shared state uses Mutex/Atomics.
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
    CString::new(raw).unwrap_or_else(|_| CString::new(raw.bytes().filter(|&b| b != 0).collect::<Vec<_>>()).expect("NULs"))
}
impl PinnedPluginContext {
    /// Builds a heap-pinned [`PinnedPluginContext`] for `plugin` under `title_id` and `title_version`.
    pub fn new(plugin: &LockedPlugin, title_id: &str, title_version: Option<&str>) -> Self {
        let (guest_root, guest_data) = (plugin.guest_install_dir(), plugin.guest_data_dir());
        let keybinds = plugin.keybinds.iter()
            .map(|kb| (kb.id.clone(), crate::plugin_host::parse_xmp_keybind(&kb.key, kb.chord_gamepad.as_deref())))
            .collect();
        let nc = ptr::null_mut();
        let raw = Box::into_raw(Box::new(PluginContextInner {
            plugin_id: plugin.id.clone(), permissions: plugin.permissions.clone(), data_dir: guest_data.clone(),
            title_id_c: sanitize_cstring(title_id), title_version_c: sanitize_cstring(title_version.unwrap_or("")),
            root_dir_c: sanitize_cstring(&guest_root.to_string_lossy()), data_dir_c: sanitize_cstring(&guest_data.to_string_lossy()),
            settings: plugin.settings.clone(), keybinds,
            host: XmpHostV1 {
                size: size_of::<XmpHostV1>() as u32, abi_major: XMP_ABI_MAJOR, abi_minor: XMP_ABI_MINOR, ctx: nc,
                runner_name: XmpStr::from_static_cstr(c"boxon"), runner_version: XmpStr::from_static_cstr(RUNNER_VERSION_CSTR),
                plane: XmpStr::from_static_cstr(c"guest"), target_abi: XmpStr::from_static_cstr(c"pe-x86_64"),
                graphics_api: XmpStr::from_static_cstr(c"vulkan"), title_id: XmpStr::null(), title_version: XmpStr::null(),
                plugin_root_dir: XmpStr::null(), plugin_data_dir: XmpStr::null(), log: host_log, query_service: host_query_service,
            },
            config_svc: XmpConfigV1 { size: size_of::<XmpConfigV1>() as u32, version_major: 1, version_minor: 0, ctx: nc,
                get_bool: svc_config_get_bool, get_i64: svc_config_get_i64, get_f64: svc_config_get_f64,
                get_string: svc_config_get_string, get_keybind: svc_config_get_keybind },
            input_svc: XmpInputV1 { size: size_of::<XmpInputV1>() as u32, version_major: 1, version_minor: 0, ctx: nc,
                register_pad_filter: svc_input_register_pad_filter, unregister_pad_filter: svc_input_unregister_pad_filter,
                set_input_captured: svc_input_set_captured },
            display_svc: XmpDisplayV1 { size: size_of::<XmpDisplayV1>() as u32, version_major: 1, version_minor: 0, ctx: nc,
                set_hdr_override: svc_display_set_hdr_override, get_display_info: svc_display_get_display_info },
            vfs_svc: XmpVfsLooseFileV1 { size: size_of::<XmpVfsLooseFileV1>() as u32, version_major: 1, version_minor: 0, ctx: nc,
                mount_overlay_dir: svc_vfs_mount_overlay_dir, redirect_file: svc_vfs_redirect_file, unmount: svc_vfs_unmount },
            cosave_svc: XmpCosaveV1 { size: size_of::<XmpCosaveV1>() as u32, version_major: 1, version_minor: 0, ctx: nc,
                read_blob: svc_cosave_read_blob, write_blob: svc_cosave_write_blob },
        }));
        let cv = raw.cast::<c_void>();
        // SAFETY: `raw` is uniquely owned prior to publication; raw field writes bind stable self-pointers.
        unsafe {
            (*raw).host.ctx = cv;
            (*raw).host.title_id = XmpStr::from_cstring(&(*raw).title_id_c);
            (*raw).host.title_version = XmpStr::from_cstring(&(*raw).title_version_c);
            (*raw).host.plugin_root_dir = XmpStr::from_cstring(&(*raw).root_dir_c);
            (*raw).host.plugin_data_dir = XmpStr::from_cstring(&(*raw).data_dir_c);
            ((*raw).config_svc.ctx, (*raw).input_svc.ctx, (*raw).display_svc.ctx) = (cv, cv, cv);
            ((*raw).vfs_svc.ctx, (*raw).cosave_svc.ctx) = (cv, cv);
        }
        Self { raw }
    }
    /// Returns a stable `*const XmpHostV1` pointer valid for the lifetime of this context.
    pub fn host_ptr(&self) -> *const XmpHostV1 {
        // SAFETY: `self.raw` is non-null and immutable while `self` is alive.
        unsafe { &raw const (*self.raw).host }
    }
}

pub(crate) fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() { return None; }
    // SAFETY: C11 ABI requires `ptr` to reference a NUL-terminated string.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}
fn inner_ref<'a>(ctx: *mut c_void) -> Option<&'a PluginContextInner> {
    // SAFETY: Non-null `ctx` was created via `Box::into_raw` on `PluginContextInner` and is read-only.
    (!ctx.is_null()).then(|| unsafe { &*ctx.cast::<PluginContextInner>() })
}
pub(crate) fn write_if_nonnull<T>(out: *mut T, val: T) {
    // SAFETY: Checked non-null caller output slot.
    if !out.is_null() { unsafe { out.write(val) }; }
}

extern "C" fn host_log(ctx: *mut c_void, level: i32, message: XmpStr) {
    if message.data.is_null() { return; }
    let plugin_id = inner_ref(ctx).map_or("unknown", |c| c.plugin_id.as_str());
    // SAFETY: Non-null `message.data` is valid for `message.len` bytes across the C11 call.
    let bytes = if message.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(message.data.cast::<u8>(), message.len) } };
    let text = String::from_utf8_lossy(bytes);
    match level {
        ..=0 => tracing::trace!(plugin = %plugin_id, "{text}"),
        1 => tracing::debug!(plugin = %plugin_id, "{text}"),
        2 => tracing::info!(plugin = %plugin_id, "{text}"),
        3 => tracing::warn!(plugin = %plugin_id, "{text}"),
        _ => tracing::error!(plugin = %plugin_id, "{text}"),
    }
}

extern "C" fn host_query_service(
    ctx: *mut c_void, service_id: *const c_char, min_major: u16, min_minor: u16, out_vtable: *mut *const c_void,
) -> XmpStatus {
    write_if_nonnull(out_vtable, ptr::null());
    let (Some(inner), Some(name)) = (inner_ref(ctx), cstr_to_str(service_id)) else { return XMP_ERR_INVALID_ARG };
    if out_vtable.is_null() { return XMP_ERR_INVALID_ARG; }
    let p = &inner.permissions;
    let (allowed, perm, vtable_ptr): (bool, &str, *const c_void) = match name {
        "xmp.config.v1" => (true, "", (&raw const inner.config_svc).cast()),
        "xmp.input.v1" => (p.input_capture || p.overlay_ui, "input_capture", (&raw const inner.input_svc).cast()),
        "xmp.display.v1" => (p.display_hdr, "display_hdr", (&raw const inner.display_svc).cast()),
        "xmp.vfs.loose_file.v1" => (p.vfs_loose_file, "vfs_loose_file", (&raw const inner.vfs_svc).cast()),
        "xmp.cosave.v1" => (p.save_mutation, "save_mutation", (&raw const inner.cosave_svc).cast()),
        _ => return XMP_ERR_NOT_SUPPORTED,
    };
    if min_major != 1 || min_minor > 0 { return XMP_ERR_ABI_MISMATCH; }
    if !allowed {
        tracing::warn!(plugin = %inner.plugin_id, "denied '{name}': missing permissions.{perm}");
        return XMP_ERR_PERMISSION_DENIED;
    }
    write_if_nonnull(out_vtable, vtable_ptr);
    XMP_OK
}

fn read_scalar_setting<T>(
    ctx: *mut c_void, key: *const c_char, out_val: *mut T, extract: impl FnOnce(&serde_json::Value) -> Option<T>,
) -> XmpStatus {
    let (Some(inner), Some(k)) = (inner_ref(ctx), cstr_to_str(key)) else { return XMP_ERR_INVALID_ARG };
    if out_val.is_null() { return XMP_ERR_INVALID_ARG; }
    let Some(val) = inner.settings.get(k).and_then(extract) else { return XMP_ERR_NOT_FOUND };
    write_if_nonnull(out_val, val);
    XMP_OK
}
extern "C" fn svc_config_get_bool(ctx: *mut c_void, key: *const c_char, out: *mut bool) -> XmpStatus {
    read_scalar_setting(ctx, key, out, serde_json::Value::as_bool)
}
extern "C" fn svc_config_get_i64(ctx: *mut c_void, key: *const c_char, out: *mut i64) -> XmpStatus {
    read_scalar_setting(ctx, key, out, serde_json::Value::as_i64)
}
extern "C" fn svc_config_get_f64(ctx: *mut c_void, key: *const c_char, out: *mut f64) -> XmpStatus {
    read_scalar_setting(ctx, key, out, serde_json::Value::as_f64)
}

fn copy_to_caller_buf(bytes: &[u8], out_buf: *mut u8, buf_cap: usize, out_len: *mut usize, nul_term: bool) -> XmpStatus {
    write_if_nonnull(out_len, bytes.len());
    if out_buf.is_null() { return XMP_OK; }
    let needed = bytes.len() + usize::from(nul_term);
    if buf_cap < needed { return XMP_ERR_BUFFER_TOO_SMALL; }
    // SAFETY: `out_buf` is non-null with at least `needed` writable bytes.
    unsafe {
        if !bytes.is_empty() { ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len()); }
        if nul_term { out_buf.add(bytes.len()).write(0); }
    }
    XMP_OK
}
extern "C" fn svc_config_get_string(
    ctx: *mut c_void, key: *const c_char, out_buf: *mut c_char, buf_cap: usize, out_len: *mut usize,
) -> XmpStatus {
    let (Some(inner), Some(k)) = (inner_ref(ctx), cstr_to_str(key)) else { return XMP_ERR_INVALID_ARG };
    if out_buf.is_null() && (buf_cap != 0 || out_len.is_null()) { return XMP_ERR_INVALID_ARG; }
    let Some(val) = inner.settings.get(k).and_then(serde_json::Value::as_str) else { return XMP_ERR_NOT_FOUND };
    copy_to_caller_buf(val.as_bytes(), out_buf.cast::<u8>(), buf_cap, out_len, true)
}
extern "C" fn svc_config_get_keybind(ctx: *mut c_void, keybind_id: *const c_char, out_binding: *mut XmpKeybind) -> XmpStatus {
    let (Some(inner), Some(id)) = (inner_ref(ctx), cstr_to_str(keybind_id)) else { return XMP_ERR_INVALID_ARG };
    if out_binding.is_null() { return XMP_ERR_INVALID_ARG; }
    let Some(&binding) = inner.keybinds.get(id) else { return XMP_ERR_NOT_FOUND };
    write_if_nonnull(out_binding, binding);
    XMP_OK
}

const GDK_XMP_BUTTON_MAP: [(u32, u32); 14] = [
    (0x0001, 1 << 4), (0x0002, 1 << 5), (0x0004, 1 << 12), (0x0008, 1 << 13),
    (0x0010, 1 << 14), (0x0020, 1 << 15), (0x0040, 1 << 0), (0x0080, 1 << 1),
    (0x0100, 1 << 2), (0x0200, 1 << 3), (0x0400, 1 << 8), (0x0800, 1 << 9),
    (0x1000, 1 << 6), (0x2000, 1 << 7),
];
pub(crate) fn map_pad_buttons(bits: u32, to_xmp: bool) -> u32 {
    GDK_XMP_BUTTON_MAP.iter().fold(0u32, |acc, &(g, x)| {
        let (src, dst) = if to_xmp { (g, x) } else { (x, g) };
        if bits & src != 0 { acc | dst } else { acc }
    })
}

pub(crate) extern "C" fn bridge_gameinput_pad_filter(_user: *mut c_void, state: *mut PluginPadState) {
    if state.is_null() { return; }
    let snapshot = XMP_PAD_FILTERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if snapshot.is_empty() { return; }
    // SAFETY: Non-null `state` points to caller-owned `PluginPadState` inside `gameinput`.
    let src = unsafe { *state };
    let mut xmp = XmpPadState {
        packet_number: PAD_PACKET_SEQ.fetch_add(1, Ordering::Relaxed),
        buttons: map_pad_buttons(src.buttons, true),
        left_trigger: src.left_trigger, right_trigger: src.right_trigger,
        thumb_lx: src.left_thumb_x, thumb_ly: src.left_thumb_y,
        thumb_rx: src.right_thumb_x, thumb_ry: src.right_thumb_y,
    };
    for entry in snapshot { (entry.cb)(0, &raw mut xmp, entry.user_data as *mut c_void); }
    write_if_nonnull(state, PluginPadState {
        buttons: map_pad_buttons(xmp.buttons, false),
        left_trigger: xmp.left_trigger, right_trigger: xmp.right_trigger,
        left_thumb_x: xmp.thumb_lx, left_thumb_y: xmp.thumb_ly,
        right_thumb_x: xmp.thumb_rx, right_thumb_y: xmp.thumb_ry,
    });
}
extern "C" fn svc_input_register_pad_filter(
    ctx: *mut c_void, priority: i32, callback: Option<XmpPadFilterCb>, user_data: *mut c_void, out_handle: *mut XmpHandle,
) -> XmpStatus {
    write_if_nonnull(out_handle, XMP_HANDLE_NULL);
    let (Some(_), Some(cb)) = (inner_ref(ctx), callback) else { return XMP_ERR_INVALID_ARG };
    if out_handle.is_null() { return XMP_ERR_INVALID_ARG; }
    let id = NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
    let mut filters = XMP_PAD_FILTERS.lock().unwrap_or_else(|e| e.into_inner());
    filters.push(XmpPadFilterEntry { id, priority, cb, user_data: user_data as usize });
    filters.sort_by_key(|e| (Reverse(e.priority), e.id));
    drop(filters);
    register_pad_filter(XMP_BRIDGE_FILTER_ID, bridge_gameinput_pad_filter, 0);
    write_if_nonnull(out_handle, XmpHandle { id });
    XMP_OK
}
extern "C" fn svc_input_unregister_pad_filter(ctx: *mut c_void, handle: XmpHandle) -> XmpStatus {
    if inner_ref(ctx).is_none() || handle.id == 0 { return XMP_ERR_INVALID_ARG; }
    let mut filters = XMP_PAD_FILTERS.lock().unwrap_or_else(|e| e.into_inner());
    let before = filters.len();
    filters.retain(|e| e.id != handle.id);
    let (removed, empty) = (filters.len() != before, filters.is_empty());
    drop(filters);
    if !removed { return XMP_ERR_NOT_FOUND; }
    if empty { unregister_pad_filter(XMP_BRIDGE_FILTER_ID); }
    XMP_OK
}
extern "C" fn svc_input_set_captured(ctx: *mut c_void, captured: bool) -> XmpStatus {
    if inner_ref(ctx).is_none() { return XMP_ERR_INVALID_ARG; }
    set_input_captured(captured);
    XMP_OK
}

extern "C" fn svc_display_set_hdr_override(ctx: *mut c_void, cfg: *const XmpHdrConfig) -> XmpStatus {
    if inner_ref(ctx).is_none() || cfg.is_null() { return XMP_ERR_INVALID_ARG; }
    // SAFETY: Non-null `cfg` points to a caller-supplied `#[repr(C)] XmpHdrConfig`.
    let c = unsafe { *cfg };
    set_hdr_override(Some(HdrOverride {
        enabled: c.enabled, min_tone_map_luminance: c.min_luminance,
        max_tone_map_luminance: c.max_luminance, max_full_frame_tone_map_luminance: c.max_full_frame_luminance,
    }));
    XMP_OK
}
extern "C" fn svc_display_get_display_info(ctx: *mut c_void, out: *mut XmpDisplayInfo) -> XmpStatus {
    if inner_ref(ctx).is_none() || out.is_null() { return XMP_ERR_INVALID_ARG; }
    let (width, height) = boxon_loader::resolution::asked_output(None).unwrap_or((1920, 1080));
    let ov = hdr_override();
    let hdr_active = ov.is_some_and(|o| o.enabled);
    let native_max_luminance = ov.filter(|o| o.enabled && o.max_tone_map_luminance > 0.0).map_or(80.0, |o| o.max_tone_map_luminance);
    write_if_nonnull(out, XmpDisplayInfo {
        width, height, refresh_hz: 60.0, hdr_supported: true, hdr_active, reserved: [0; 2], native_max_luminance,
    });
    XMP_OK
}

extern "C" fn svc_vfs_mount_overlay_dir(
    ctx: *mut c_void, virtual_prefix: *const c_char, host_dir_path: *const c_char, priority: i32, out_mount: *mut XmpHandle,
) -> XmpStatus {
    write_if_nonnull(out_mount, XMP_HANDLE_NULL);
    if inner_ref(ctx).is_none() { return XMP_ERR_INVALID_ARG; }
    crate::plugin_host::vfs_mount_dynamic(virtual_prefix, host_dir_path, priority, out_mount, false)
}
extern "C" fn svc_vfs_redirect_file(
    ctx: *mut c_void, virtual_path: *const c_char, replacement_host_path: *const c_char, priority: i32, out_rule: *mut XmpHandle,
) -> XmpStatus {
    write_if_nonnull(out_rule, XMP_HANDLE_NULL);
    if inner_ref(ctx).is_none() { return XMP_ERR_INVALID_ARG; }
    crate::plugin_host::vfs_mount_dynamic(virtual_path, replacement_host_path, priority, out_rule, true)
}
extern "C" fn svc_vfs_unmount(ctx: *mut c_void, handle: XmpHandle) -> XmpStatus {
    if inner_ref(ctx).is_none() || handle.id == 0 { return XMP_ERR_INVALID_ARG; }
    crate::plugin_host::vfs_unmount_dynamic(handle)
}

fn sanitize_cosave_token(raw: *const c_char) -> Option<String> {
    let s = cstr_to_str(raw)?.trim();
    if s.is_empty() || s == "." || s == ".." || s.contains(['/', '\\']) { return None; }
    let out: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' }).collect();
    (!out.trim_matches(['.', '_']).is_empty()).then_some(out)
}
fn cosave_blob_path(inner: &PluginContextInner, slot: &str, key: &str) -> PathBuf {
    inner.data_dir.join("cosave").join(format!("{slot}__{key}.bin"))
}
extern "C" fn svc_cosave_read_blob(
    ctx: *mut c_void, slot_id: *const c_char, record_key: *const c_char, out_buf: *mut u8, buf_cap: usize, out_len: *mut usize,
) -> XmpStatus {
    let (Some(inner), Some(slot), Some(key)) = (inner_ref(ctx), sanitize_cosave_token(slot_id), sanitize_cosave_token(record_key)) else {
        return XMP_ERR_INVALID_ARG;
    };
    if out_buf.is_null() && (buf_cap != 0 || out_len.is_null()) { return XMP_ERR_INVALID_ARG; }
    match std::fs::read(cosave_blob_path(inner, &slot, &key)) {
        Ok(bytes) => copy_to_caller_buf(&bytes, out_buf, buf_cap, out_len, false),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            write_if_nonnull(out_len, 0);
            XMP_ERR_NOT_FOUND
        }
        Err(_) => XMP_ERR_INTERNAL,
    }
}
extern "C" fn svc_cosave_write_blob(
    ctx: *mut c_void, slot_id: *const c_char, record_key: *const c_char, data: *const u8, data_len: usize,
) -> XmpStatus {
    let (Some(inner), Some(slot), Some(key)) = (inner_ref(ctx), sanitize_cosave_token(slot_id), sanitize_cosave_token(record_key)) else {
        return XMP_ERR_INVALID_ARG;
    };
    if !inner.permissions.save_mutation { return XMP_ERR_PERMISSION_DENIED; }
    if data_len > 0 && data.is_null() { return XMP_ERR_INVALID_ARG; }
    // SAFETY: `data` is non-null and valid for `data_len` bytes per the C11 caller contract.
    let slice: &[u8] = if data_len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(data, data_len) } };
    let cosave_dir = inner.data_dir.join("cosave");
    if std::fs::create_dir_all(&cosave_dir).is_err() { return XMP_ERR_INTERNAL; }
    let Ok(mut tmp) = NamedTempFile::new_in(&cosave_dir) else { return XMP_ERR_INTERNAL };
    if tmp.write_all(slice).is_err() || tmp.flush().is_err() { return XMP_ERR_INTERNAL; }
    if tmp.persist(cosave_blob_path(inner, &slot, &key)).is_ok() { XMP_OK } else { XMP_ERR_INTERNAL }
}

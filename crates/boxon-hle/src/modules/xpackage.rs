//! XPackage: the title's own installation, complete and launchable, with
//! every chunk ready; no other package (content, add-ons) is installed.
//! The package is the folder of the title's executable (`G:` to the title).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use boxon_formats::xvc::{XvcError, XvcPackage};

use super::xasync::{self, AsyncBlock};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, put_string, text, token,
};
use crate::runtime;

pub const PROVIDER: Guid = Guid::new(
    0xaf40_6016,
    0xe850,
    0x4aa8,
    [0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e],
);

/// As 2026 GDK targets ask for it. Its slots up to 0xd0 take the
/// arguments the public API lists in the same order; 0x110 uninstalls a
/// package, 0x128/0x130 mount one with UI, 0x138 enumerates packages.
pub const IID_2026: Guid = Guid::new(
    0x0b9d_556e,
    0xab70,
    0x43f4,
    [0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40],
);

pub static OBJECT: Object = Object::new("package", &VTABLE);
pub const INTERFACES: &[Interface] = &[
    (PROVIDER, PROVIDER, &OBJECT),
    (PROVIDER, IID_2026, &OBJECT),
];

/// The documented "could not resolve an identifier for the package".
pub const NO_PACKAGE: HRESULT = 0x8924_5208_u32 as i32;

/// Our installation's identifier: the title id in hex (titles keep it in 33
/// bytes and hand it back to us).
pub fn identifier() -> String {
    format!("{:08X}", runtime::title().id)
}

fn is_ours(id: *const c_char) -> bool {
    text(id).is_some_and(|id| id == identifier())
}

/// Bytes in the package folder, counted once.
fn package_bytes() -> u64 {
    fn size(dir: &Path) -> u64 {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return 0;
        };
        entries
            .flatten()
            .map(|e| match e.metadata() {
                Ok(m) if m.is_dir() => size(&e.path()),
                Ok(m) => m.len(),
                Err(_) => 0,
            })
            .sum()
    }
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let exe = runtime::main_image().and_then(runtime::image_path);
        exe.as_deref().and_then(Path::parent).map_or(0, size)
    })
}

type This = *const Object;

extern "system" fn current_identifier(_: This, size: usize, buffer: *mut u8) -> HRESULT {
    put_string(&identifier(), size, buffer, std::ptr::null_mut())
}

extern "system" fn is_packaged(_: This) -> bool {
    true
}

/// Installation monitors all watch the same finished installation, so the
/// handle is a fixed address.
static MONITOR: u8 = 0;
fn monitor() -> *const c_void {
    (&raw const MONITOR).cast()
}

extern "system" fn create_monitor(
    _: This,
    id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
    _interval_ms: u32,
    _queue: *const c_void,
    out: *mut *const c_void,
) -> HRESULT {
    if !is_ours(id) {
        return NO_PACKAGE;
    }
    put(out, monitor())
}
extern "system" fn close_monitor(_: This, _: *const c_void) {}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub total_bytes: u64,
    pub installed_bytes: u64,
    pub launch_bytes: u64,
    pub launchable: bool,
    pub completed: bool,
}

extern "system" fn progress(_: This, _: *const c_void, out: *mut Progress) {
    let bytes = package_bytes();
    put(
        out,
        Progress {
            total_bytes: bytes,
            installed_bytes: bytes,
            launch_bytes: bytes,
            launchable: true,
            completed: true,
        },
    );
}

/// The installation is complete, so progress never changes.
extern "system" fn register_progress(
    _: This,
    _monitor: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    put(out, token())
}

/// 0: ready.
// shortcut: every selector counts as installed, including ones the
// package's layout does not have (the console answers those with an
// invalid-selector error); typical titles ask only about their own
// chunks, which a full install has.
extern "system" fn find_availability(
    _: This,
    id: *const c_char,
    _selector_count: u32,
    _selectors: *const c_void,
    out: *mut u32,
) -> HRESULT {
    if !is_ours(id) {
        return NO_PACKAGE;
    }
    put(out, 0)
}

extern "system" fn change_order(
    _: This,
    id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
) -> HRESULT {
    if is_ours(id) { S_OK } else { NO_PACKAGE }
}

static INSTALL: u8 = 0;

/// Everything is installed: done at once, the result is a monitor.
extern "system" fn install_chunks_async(
    _: This,
    id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
    _interval_ms: u32,
    _suppress_confirmation: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    let result = if is_ours(id) {
        Ok(xasync::bytes(monitor()))
    } else {
        Err(NO_PACKAGE)
    };
    xasync::finished_with(block, (&raw const INSTALL).cast(), result)
}
extern "system" fn install_chunks_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut *const c_void,
) -> HRESULT {
    xasync::result(block, (&raw const INSTALL).cast(), out)
}

/// Nothing to download.
extern "system" fn estimate_download(
    _: This,
    id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
    bytes: *mut u64,
    confirm: *mut bool,
) -> HRESULT {
    if !is_ours(id) {
        return NO_PACKAGE;
    }
    if !confirm.is_null() {
        // SAFETY: checked non-null.
        unsafe { confirm.write(false) };
    }
    put(bytes, 0)
}

// shortcut: accepted but nothing is removed (the package folder is the
// user's), so the chunks stay ready; the chunk manager
// would then see them still installed.
extern "system" fn uninstall_chunks(
    _: This,
    id: *const c_char,
    _count: u32,
    _selectors: *const c_void,
) -> HRESULT {
    if is_ours(id) { S_OK } else { NO_PACKAGE }
}

#[derive(Debug)]
enum MountTarget {
    Xvc(XvcPackage),
    HostDir(PathBuf),
}

#[derive(Debug)]
struct ActiveMount {
    id: String,
    mount_path: String,
    target: MountTarget,
}

#[derive(Default)]
struct MountRegistry {
    next_id: usize,
    by_pkg: BTreeMap<String, usize>,
    by_handle: BTreeMap<usize, ActiveMount>,
}

static MOUNTS: Mutex<MountRegistry> = Mutex::new(MountRegistry {
    next_id: 0x4D4E_0001,
    by_pkg: BTreeMap::new(),
    by_handle: BTreeMap::new(),
});

fn mounts_lock() -> std::sync::MutexGuard<'static, MountRegistry> {
    MOUNTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Registers a read-only virtual package (`XVC1`) for `XPackageMountAsync` + VFS reads.
pub fn register_xvc_mount(id: &str, path: &Path) -> Result<usize, XvcError> {
    let pkg = XvcPackage::open_file(path)?;
    let mut reg = mounts_lock();
    if let Some(old) = reg.by_pkg.remove(id) {
        reg.by_handle.remove(&old);
    }
    let handle = reg.next_id;
    reg.next_id += 1;
    let mount_path = format!("vfs://{id}/");
    reg.by_pkg.insert(id.to_owned(), handle);
    reg.by_handle.insert(
        handle,
        ActiveMount {
            id: id.to_owned(),
            mount_path,
            target: MountTarget::Xvc(pkg),
        },
    );
    Ok(handle)
}

/// Registers an existing host directory as an `XPackageMountAsync` target without duplicating assets.
pub fn register_host_dir_mount(id: &str, dir: &Path) -> std::io::Result<usize> {
    if !dir.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "host mount target is not a directory",
        ));
    }
    let mut reg = mounts_lock();
    if let Some(old) = reg.by_pkg.remove(id) {
        reg.by_handle.remove(&old);
    }
    let handle = reg.next_id;
    reg.next_id += 1;
    let mount_path = dir.to_string_lossy().into_owned();
    reg.by_pkg.insert(id.to_owned(), handle);
    reg.by_handle.insert(
        handle,
        ActiveMount {
            id: id.to_owned(),
            mount_path,
            target: MountTarget::HostDir(dir.to_path_buf()),
        },
    );
    Ok(handle)
}

pub fn unregister_mount(id: &str) {
    let mut reg = mounts_lock();
    if let Some(handle) = reg.by_pkg.remove(id) {
        reg.by_handle.remove(&handle);
    }
}

/// Reads an asset from a mounted `XPackageMount` handle.
pub fn read_mounted_file(handle: *const c_void, rel_path: &str) -> Result<Vec<u8>, XvcError> {
    let reg = mounts_lock();
    let entry = reg
        .by_handle
        .get(&(handle as usize))
        .ok_or(XvcError::Io("invalid mount handle".to_owned()))?;
    match &entry.target {
        MountTarget::Xvc(pkg) => pkg
            .read(rel_path)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| XvcError::Io(format!("missing virtual entry: {rel_path}"))),
        MountTarget::HostDir(root) => {
            let norm = boxon_formats::xvc::normalize_virtual_path(rel_path)?;
            std::fs::read(root.join(norm)).map_err(|e| XvcError::Io(e.to_string()))
        }
    }
}

/// Writes an asset on a mounted handle; strictly refused on read-only virtual packages.
pub fn write_mounted_file(
    handle: *const c_void,
    _rel_path: &str,
    _data: &[u8],
) -> Result<(), XvcError> {
    let reg = mounts_lock();
    let entry = reg
        .by_handle
        .get(&(handle as usize))
        .ok_or(XvcError::Io("invalid mount handle".to_owned()))?;
    match &entry.target {
        MountTarget::Xvc(_) => Err(XvcError::ReadOnly),
        MountTarget::HostDir(_) => Err(XvcError::ReadOnly),
    }
}

extern "system" fn mount_path_size(
    _: This,
    mount: *const c_void,
    out_size: *mut usize,
) -> HRESULT {
    let reg = mounts_lock();
    let Some(active) = reg.by_handle.get(&(mount as usize)) else {
        return xasync::E_INVALIDARG;
    };
    put(out_size, active.mount_path.len() + 1)
}

extern "system" fn mount_path(
    _: This,
    mount: *const c_void,
    size: usize,
    buffer: *mut u8,
) -> HRESULT {
    let reg = mounts_lock();
    let Some(active) = reg.by_handle.get(&(mount as usize)) else {
        return xasync::E_INVALIDARG;
    };
    put_string(&active.mount_path, size, buffer, std::ptr::null_mut())
}

extern "system" fn close_mount(_: This, mount: *const c_void) {
    let mut reg = mounts_lock();
    if let Some(removed) = reg.by_handle.remove(&(mount as usize)) {
        reg.by_pkg.remove(&removed.id);
    }
}

/// Only other packages are uninstalled this way, and none is installed.
extern "system" fn uninstall_package(_: This, id: *const c_char) -> bool {
    tracing::info!(
        id = text(id).unwrap_or_default(),
        "package uninstall refused"
    );
    false
}

static MOUNT: u8 = 0;

extern "system" fn mount_async(_: This, id: *const c_char, block: *mut AsyncBlock) -> HRESULT {
    let Some(name) = text(id) else {
        return xasync::E_INVALIDARG;
    };
    let handle = mounts_lock().by_pkg.get(&name).copied();
    let result = match handle {
        Some(h) => Ok(xasync::bytes(h as *const c_void)),
        None => {
            tracing::info!(id = %name, "package mount: not installed");
            Err(NO_PACKAGE)
        }
    };
    xasync::finished_with(block, (&raw const MOUNT).cast(), result)
}
extern "system" fn mount_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut *const c_void,
) -> HRESULT {
    xasync::result(block, (&raw const MOUNT).cast(), out)
}

/// Titles enumerate content packages (kind 1); there are none.
// shortcut: the game kind (0) also lists nothing, not this installation;
// target titles typically enumerate only content (kind 1).
extern "system" fn enumerate(
    _: This,
    kind: u32,
    _scope: u32,
    _context: *mut c_void,
    _callback: *const c_void,
) -> HRESULT {
    tracing::debug!(kind, "packages enumerated: none");
    S_OK
}

static VTABLE: Methods<40> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    current_identifier as *const (),    // 0x18
    is_packaged as *const (),           // 0x20
    create_monitor as *const (),        // 0x28
    close_monitor as *const (),         // 0x30
    progress as *const (),              // 0x38
    missing::<8> as *const (),          // 0x40 update a monitor
    register_progress as *const (),     // 0x48
    missing::<10> as *const (),         // 0x50 unregister it
    missing::<11> as *const (),         // 0x58 user locale
    find_availability as *const (),     // 0x60
    missing::<13> as *const (),         // 0x68 enumerate chunk availability
    change_order as *const (),          // 0x70
    missing::<15> as *const (),         // 0x78 install chunks
    install_chunks_async as *const (),  // 0x80
    install_chunks_result as *const (), // 0x88
    estimate_download as *const (),     // 0x90
    uninstall_chunks as *const (),      // 0x98
    missing::<20> as *const (),         // 0xa0
    missing::<21> as *const (),         // 0xa8
    missing::<22> as *const (),         // 0xb0
    missing::<23> as *const (),         // 0xb8 mount (deprecated)
    mount_path_size as *const (),       // 0xc0 mount path size
    mount_path as *const (),            // 0xc8
    close_mount as *const (),           // 0xd0
    missing::<27> as *const (),         // 0xd8
    missing::<28> as *const (),         // 0xe0 enumerate packages (older)
    missing::<29> as *const (),         // 0xe8
    missing::<30> as *const (),         // 0xf0
    missing::<31> as *const (),         // 0xf8
    missing::<32> as *const (),         // 0x100
    missing::<33> as *const (),         // 0x108
    uninstall_package as *const (),     // 0x110
    missing::<35> as *const (),         // 0x118
    missing::<36> as *const (),         // 0x120
    mount_async as *const (),           // 0x128
    mount_result as *const (),          // 0x130
    enumerate as *const (),             // 0x138
]);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::method;

    #[test]
    fn the_installation_is_complete_and_alone() {
        let _title = runtime::TITLE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let this: This = &OBJECT;
        type Id = extern "system" fn(This, usize, *mut u8) -> HRESULT;
        let mut id = [0u8; 33];
        assert_eq!(method::<Id>(&OBJECT, 0x18)(this, 33, id.as_mut_ptr()), S_OK);
        let len = id.iter().position(|&b| b == 0).unwrap();
        assert_eq!(std::str::from_utf8(&id[..len]).unwrap(), identifier());
        assert!(method::<extern "system" fn(This) -> bool>(&OBJECT, 0x20)(
            this
        ));

        type Find =
            extern "system" fn(This, *const c_char, u32, *const c_void, *mut u32) -> HRESULT;
        let mut availability = 9;
        let ours = format!("{}\0", identifier());
        let find = method::<Find>(&OBJECT, 0x60);
        let none = std::ptr::null();
        assert_eq!(
            find(this, ours.as_ptr().cast(), 0, none, &mut availability),
            S_OK
        );
        assert_eq!(availability, 0, "ready");
        assert_eq!(
            find(this, c"dlc".as_ptr(), 0, none, &mut availability),
            NO_PACKAGE
        );

        type Progress_ = extern "system" fn(This, *const c_void, *mut Progress);
        let mut p = Progress {
            total_bytes: 1,
            installed_bytes: 0,
            launch_bytes: 0,
            launchable: false,
            completed: false,
        };
        method::<Progress_>(&OBJECT, 0x38)(this, monitor(), &mut p);
        assert!(p.completed && p.launchable && p.installed_bytes == p.total_bytes);

        type Mount = extern "system" fn(This, *const c_char, *mut AsyncBlock) -> HRESULT;
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            method::<Mount>(&OBJECT, 0x128)(this, c"dlc".as_ptr(), &mut block),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut block, true), NO_PACKAGE);
    }

    #[test]
    fn xvc_vfs_readonly_mount_and_xpackage_mount() {
        let _td = tempfile::tempdir().unwrap();
        let xvc_path = match std::env::var_os("BOXON_TEST_XVC") {
            Some(p) => PathBuf::from(p),
            None => {
                let p = _td.path().join("pkg_xvc.bin");
                let cfg = b"<Game configVersion=\"0\"><Identity Name=\"VfsTest\" Publisher=\"CN=Test\" Version=\"1.0.0.0\"/><TitleId>45450001</TitleId><ExecutableList><Executable Name=\"app.exe\"/></ExecutableList><ShellVisuals DefaultDisplayName=\"VFS Test\"/></Game>";
                std::fs::write(
                    &p,
                    boxon_formats::xvc::build(&[
                        ("MicrosoftGame.config", cfg),
                        ("hello.txt", b"scarlett-vfs-payload"),
                    ]),
                )
                .unwrap();
                p
            }
        };

        let pkg_id = "test_xvc_pkg_45450001";
        register_xvc_mount(pkg_id, &xvc_path).unwrap();

        let this: This = &OBJECT;
        type MountAsyncFn = extern "system" fn(This, *const c_char, *mut AsyncBlock) -> HRESULT;
        type MountResultFn = extern "system" fn(This, *mut AsyncBlock, *mut *const c_void) -> HRESULT;
        type MountSizeFn = extern "system" fn(This, *const c_void, *mut usize) -> HRESULT;
        type MountPathFn = extern "system" fn(This, *const c_void, usize, *mut u8) -> HRESULT;
        type CloseMountFn = extern "system" fn(This, *const c_void);

        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let c_id = std::ffi::CString::new(pkg_id).unwrap();
        assert_eq!(
            method::<MountAsyncFn>(&OBJECT, 0x128)(this, c_id.as_ptr(), &mut block),
            S_OK
        );
        assert_eq!(xasync::XAsyncGetStatus(&mut block, true), S_OK);
        let mut handle: *const c_void = std::ptr::null();
        assert_eq!(
            method::<MountResultFn>(&OBJECT, 0x130)(this, &mut block, &mut handle),
            S_OK
        );
        assert!(!handle.is_null());

        let mut needed = 0usize;
        assert_eq!(
            method::<MountSizeFn>(&OBJECT, 0xc0)(this, handle, &mut needed),
            S_OK
        );
        let mut path_buf = vec![0u8; needed];
        assert_eq!(
            method::<MountPathFn>(&OBJECT, 0xc8)(this, handle, path_buf.len(), path_buf.as_mut_ptr()),
            S_OK
        );
        let path_str = std::str::from_utf8(&path_buf[..needed - 1]).unwrap();
        assert!(path_str.starts_with("vfs://"));

        // Verify MicrosoftGame.config inside the XVC mount parses cleanly.
        let manifest_bytes = read_mounted_file(handle, "MicrosoftGame.config").unwrap();
        let manifest =
            boxon_formats::manifest::GameManifest::parse(std::str::from_utf8(&manifest_bytes).unwrap());
        assert_ne!(manifest.title_id, 0);
        // Verify read-only write refusal.
        assert_eq!(
            write_mounted_file(handle, "hello.txt", b"deny"),
            Err(XvcError::ReadOnly)
        );

        method::<CloseMountFn>(&OBJECT, 0xd0)(this, handle);
        unregister_mount(pkg_id);
    }
}

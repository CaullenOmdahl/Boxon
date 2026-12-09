//! Guest `.xmp` plugin host: `plugins.lock.json` loading, provenance reporting, pre-loader `G:`
//! VFS overlays, two-phase pristine PE patching, Win32 guest DLL loading, and reverse shutdown.
//!
//! ## Ownership, Threading, and Dataflow
//! 1. **Boot Provenance (`load_plan`):** Reads the optional `--plugin-plan` lockfile on the main
//!    setup thread before title files open and always prints `VANILLA` or `MODDED` provenance.
//! 2. **Pre-Loader (`apply_pre_loader`):** Registers `vfs_loose` / `vfs_overlay` directories with
//!    `boxon_hle::modules::files::add_overlay_root` right after `G:` is mounted.
//! 3. **Post-Loader (`apply_post_loader`):** While single-threaded before `spawn_main`, resolves
//!    all `patch` TOMLs against the pristine `[0..image_size)` RVA image, checks cross-plugin
//!    interval conflicts and `< image_size` bounds, commits via `boxon_loader::CodeWrite`, and
//!    loads guest PE64 DLLs (`AddDllDirectory` + `LoadLibraryExW`), registering `[base, base+size)`
//!    with `boxon_loader::register_plugin_module` and invoking `xmp_plugin_init` (`XmpHostV1`).
//! 4. **Exit (`shutdown_all`):** Poison-safe process-wide registry invokes `xmp_plugin_shutdown`
//!    in reverse load order via `before_threads_end` while keeping pinned [`XmpHostV1`] tables
//!    alive through process termination.

#![warn(missing_docs)]
#![cfg_attr(not(windows), allow(dead_code))]

use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::Ordering;

#[cfg(windows)]
use anyhow::bail;
use anyhow::{Context, Result, ensure};
use boxon_pe::ImageInfo;
#[cfg(windows)]
use boxon_plugins::EntrypointPlane;
use boxon_plugins::{
    EntrypointKind, LockedEntrypoint, PatchFile, PluginLockfile, PluginState, ResolvedPatch,
    SCHEMA_VERSION_V1, check_patch_intervals, guest_visible_path,
};
#[cfg(any(windows, test))]
use boxon_plugins::PluginAbi;
use tempfile::TempDir;

pub use crate::plugin_abi::{
    PinnedPluginContext, XMP_ABI_MAJOR, XMP_ABI_MINOR, XMP_ERR_ABI_MISMATCH,
    XMP_ERR_BUFFER_TOO_SMALL, XMP_ERR_CONFLICT, XMP_ERR_INTERNAL, XMP_ERR_INVALID_ARG,
    XMP_ERR_NOT_FOUND, XMP_ERR_NOT_SUPPORTED, XMP_ERR_OUT_OF_BOUNDS, XMP_ERR_PERMISSION_DENIED,
    XMP_ERR_WRONG_THREAD, XMP_OK, XmpConfigV1, XmpCosaveV1, XmpDisplayInfo, XmpDisplayV1,
    XmpHandle, XmpHdrConfig, XmpHostV1, XmpInputV1, XmpKeybind, XmpPadFilterCb, XmpPadState,
    XmpStatus, XmpStr, XmpVfsLooseFileV1, register_vfs_overlay_dir,
};

/// C11 plugin shutdown callback signature (`void xmp_plugin_shutdown(void)`).
pub type PluginShutdownFn = unsafe extern "C" fn();

#[cfg(windows)]
type PluginInitFn = unsafe extern "C" fn(host: *const XmpHostV1) -> i32;

struct ActivePluginRecord {
    id: String,
    shutdown: Option<PluginShutdownFn>,
    context: PinnedPluginContext,
}

static ACTIVE_PLUGINS: Mutex<Vec<ActivePluginRecord>> = Mutex::new(Vec::new());
static RETIRED_CONTEXTS: Mutex<Vec<PinnedPluginContext>> = Mutex::new(Vec::new());

/// Parsed launch-time plugin execution plan produced from `--plugin-plan`.
#[derive(Debug, Clone, Default)]
pub struct PluginPlan {
    lockfile: Option<PluginLockfile>,
}

impl PluginPlan {
    /// Returns the underlying [`PluginLockfile`], if `--plugin-plan` was provided.
    pub fn lockfile(&self) -> Option<&PluginLockfile> {
        self.lockfile.as_ref()
    }

    /// Returns `true` when at least one plugin is active (`MODDED`).
    pub fn is_modded(&self) -> bool {
        self.lockfile
            .as_ref()
            .is_some_and(|l| l.plugin_state == PluginState::Modded && !l.plugins.is_empty())
    }

    /// Returns `true` when any active plugin in the plan declares a declarative `patch` entrypoint.
    pub fn has_patches(&self) -> bool {
        self.lockfile.as_ref().is_some_and(|lock| {
            lock.plugin_state == PluginState::Modded
                && lock
                    .plugins
                    .iter()
                    .flat_map(|p| &p.entrypoints)
                    .any(is_patch_entrypoint)
        })
    }
}

/// Formats the deterministic boot provenance line for `lockfile`.
pub fn format_provenance_line(lockfile: Option<&PluginLockfile>) -> String {
    match lockfile {
        Some(lock) if lock.plugin_state == PluginState::Modded && !lock.plugins.is_empty() => {
            format!(
                "plugins        MODDED ({} active, state={})",
                lock.plugins.len(),
                lock.state_sha256
            )
        }
        _ => "plugins        VANILLA".to_owned(),
    }
}

/// Loads `plugins.lock.json` from `plan_path` (if given) and prints boot provenance to stdout.
pub fn load_plan(plan_path: Option<&Path>) -> Result<PluginPlan> {
    let Some(raw_path) = plan_path else {
        println!("{}", format_provenance_line(None));
        return Ok(PluginPlan { lockfile: None });
    };

    let visible = resolve_readable_path(raw_path);
    let text = std::fs::read_to_string(&visible)
        .with_context(|| format!("reading plugin plan {}", visible.display()))?;
    let lock = PluginLockfile::from_json_str(&text)
        .with_context(|| format!("parsing plugin plan {}", visible.display()))?;
    ensure!(
        lock.schema_version.trim() == SCHEMA_VERSION_V1,
        "unsupported plugin lockfile schema_version '{}' in {} (expected '{SCHEMA_VERSION_V1}')",
        lock.schema_version,
        visible.display()
    );

    println!("{}", format_provenance_line(Some(&lock)));
    for warning in &lock.keybind_warnings {
        let claimants: Vec<String> = warning
            .claimants
            .iter()
            .map(|c| format!("{}:{}", c.plugin_id, c.action_id))
            .collect();
        tracing::warn!(
            input = %warning.input_kind,
            binding = %warning.binding,
            claimants = %claimants.join(", "),
            "plugin keybind collision"
        );
    }

    Ok(PluginPlan {
        lockfile: Some(lock),
    })
}

/// Pre-loader lifecycle hook: mounts all `vfs_loose` / `vfs_overlay` entrypoints onto `G:` before
/// any title files are opened.
pub fn apply_pre_loader(plan: &PluginPlan) -> Result<usize> {
    if !plan.is_modded() {
        return Ok(0);
    }
    let lock = plan.lockfile.as_ref().expect("checked modded");
    let mut mounted = 0usize;
    for plugin in &lock.plugins {
        for ep in &plugin.entrypoints {
            if !is_vfs_overlay_entrypoint(ep) {
                continue;
            }
            let guest_path = resolve_readable_path(&ep.resolved_path);
            let overlay_dir = if guest_path.is_file() {
                guest_path
                    .parent()
                    .unwrap_or(guest_path.as_path())
                    .to_path_buf()
            } else {
                guest_path
            };
            ensure!(
                overlay_dir.is_dir(),
                "plugin '{}' VFS overlay directory does not exist: {}",
                plugin.id,
                overlay_dir.display()
            );
            register_vfs_overlay_dir(&overlay_dir);
            mounted += 1;
        }
    }
    if mounted > 0 {
        println!("plugin vfs     {mounted} overlay root(s) mounted on G:");
    }
    Ok(mounted)
}

/// Reconstructs a 1:1 RVA-indexed `[0..info.size_of_image)` pristine buffer from on-disk PE bytes.
///
/// Scanning this buffer gives exact RVA offsets unaffected by ASLR rebasing, `boxon_loader::prepare`
/// header edits, or subsequent runtime hooks, without touching uncommitted inter-section pages.
pub fn build_pristine_rva_image(original: &[u8], info: &ImageInfo) -> Vec<u8> {
    let image_size = info.size_of_image as usize;
    let mut mapped = vec![0u8; image_size];
    let header_size = boxon_pe::layout::optional_header_offset(original)
        .and_then(|opt| boxon_pe::layout::read_u32(original, opt + 60))
        .map(|n| n as usize)
        .unwrap_or(0)
        .min(original.len())
        .min(image_size);
    mapped[..header_size].copy_from_slice(&original[..header_size]);

    for sec in &info.sections {
        let raw_len = if sec.virtual_size == 0 {
            sec.file_size as usize
        } else {
            sec.file_size.min(sec.virtual_size) as usize
        };
        let rva = sec.rva as usize;
        let file_off = sec.file_offset as usize;
        if rva < image_size && file_off < original.len() {
            let copy_len = raw_len
                .min(image_size - rva)
                .min(original.len() - file_off);
            mapped[rva..rva + copy_len].copy_from_slice(&original[file_off..file_off + copy_len]);
        }
    }
    mapped
}

/// Extracts `SizeOfImage` from an in-memory or on-disk PE32/PE32+ DOS + NT optional header slice.
pub fn pe_size_of_image(header_bytes: &[u8]) -> Option<usize> {
    if header_bytes.get(0..2)? != b"MZ" {
        return None;
    }
    let sig_off =
        boxon_pe::layout::read_u32(header_bytes, boxon_pe::layout::DOS_E_LFANEW)? as usize;
    if header_bytes.get(sig_off..sig_off + 4)? != b"PE\0\0" {
        return None;
    }
    let opt = boxon_pe::layout::optional_header_offset(header_bytes)?;
    let size = boxon_pe::layout::read_u32(header_bytes, opt.checked_add(56)?)? as usize;
    (size > 0).then_some(size)
}

/// Phase-1 & Phase-2 declarative patch resolver: parses all `patch` TOMLs in `plan`, resolves AOB
/// and RVA targets against `pristine_rva`, checks cross-plugin interval conflicts, and verifies
/// every `[rva, rva + write.len())` stays strictly within `image_size`.
pub fn resolve_declarative_patches(
    plan: &PluginPlan,
    pristine_rva: &[u8],
    image_size: usize,
) -> Result<Vec<ResolvedPatch>> {
    if !plan.has_patches() {
        return Ok(Vec::new());
    }
    ensure!(
        pristine_rva.len() >= image_size,
        "pristine RVA snapshot ({:#x} bytes) is smaller than mapped image_size ({image_size:#x})",
        pristine_rva.len()
    );
    let pristine_slice = &pristine_rva[..image_size];
    let lock = plan.lockfile.as_ref().expect("checked has_patches");
    let mut queued = Vec::new();

    for plugin in &lock.plugins {
        for ep in plugin.entrypoints.iter().filter(|ep| is_patch_entrypoint(ep)) {
            let patch_path = resolve_readable_path(&ep.resolved_path);
            let raw_toml = std::fs::read_to_string(&patch_path)
                .with_context(|| format!("reading declarative patch '{}' for '{}'", patch_path.display(), plugin.id))?;
            let patch_file = PatchFile::from_toml_str(&raw_toml)
                .with_context(|| format!("parsing declarative patch '{}' for '{}'", patch_path.display(), plugin.id))?;
            let resolved = patch_file
                .resolve_against(&plugin.id, pristine_slice)
                .with_context(|| format!("resolving declarative patch '{}' for '{}'", patch_path.display(), plugin.id))?;
            queued.extend(resolved);
        }
    }
    check_patch_intervals(&queued)?;
    ensure_patches_within_image(&queued, image_size)?;
    Ok(queued)
}

/// Ensures every resolved patch interval `[start, end)` lies strictly inside `[0, image_size)`,
/// preventing out-of-image writes from reaching `umem` write-watched title heaps.
pub fn ensure_patches_within_image(patches: &[ResolvedPatch], image_size: usize) -> Result<()> {
    for p in patches {
        ensure!(
            !p.write.is_empty()
                && p.start.checked_add(p.write.len()) == Some(p.end)
                && p.start < image_size
                && p.end <= image_size,
            "patch '{}::{}' interval [{:#x}..{:#x}) exceeds mapped image_size {image_size:#x}",
            p.plugin_id, p.patch_name, p.start, p.end
        );
    }
    Ok(())
}

/// Post-loader lifecycle hook on Windows: commits resolved declarative patches via
/// `boxon_loader::CodeWrite` and loads/initializes native guest PE64 plugin DLLs.
#[cfg(windows)]
pub fn apply_post_loader(
    plan: &PluginPlan, image: &boxon_loader::LoadedImage, pristine_rva: Option<&[u8]>, fallback_title_id: u32,
) -> Result<()> {
    if !plan.is_modded() { return Ok(()); }
    let image_size = image.info().size_of_image as usize;
    if plan.has_patches() {
        let pristine = pristine_rva.context("missing pristine PE RVA snapshot required for declarative plugin patches")?;
        let patches = resolve_declarative_patches(plan, pristine, image_size)?;
        for patch in &patches {
            // SAFETY: Single-threaded main loader prior to `spawn_main`; `patch.start..patch.end` is `< image_size`.
            if let boxon_loader::CodeWrite::Refused(reason) = unsafe { image.write_code(patch.start, &patch.write) }? {
                bail!("loader refused declarative patch '{}::{}' at RVA {:#x}..{:#x}: {reason}", patch.plugin_id, patch.patch_name, patch.start, patch.end);
            }
        }
        if !patches.is_empty() { println!("plugin patches {} declarative patch(es) applied", patches.len()); }
    }

    let lock = plan.lockfile.as_ref().expect("checked modded");
    let effective_title_id = if lock.title_id.trim().is_empty() {
        format!("{fallback_title_id:08X}")
    } else {
        lock.title_id.clone()
    };

    if let Err(err) = load_native_guest_plugins(lock, &effective_title_id) {
        shutdown_all();
        return Err(err);
    }
    Ok(())
}

#[cfg(windows)]
fn load_native_guest_plugins(lock: &PluginLockfile, title_id: &str) -> Result<()> {
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::{
        AddDllDirectory, GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_USER_DIRS,
        LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };

    let mut loaded_count = 0usize;
    for plugin in &lock.plugins {
        let native_eps: Vec<&LockedEntrypoint> = plugin
            .entrypoints
            .iter()
            .filter(|ep| is_native_guest_entrypoint(ep))
            .collect();
        if native_eps.is_empty() {
            continue;
        }

        let guest_data = plugin.guest_data_dir();
        std::fs::create_dir_all(&guest_data).with_context(|| {
            format!(
                "creating plugin data directory '{}' for '{}'",
                guest_data.display(),
                plugin.id
            )
        })?;

        let root_dir = normalize_win32_path(&plugin.guest_install_dir());
        let root_wide = encode_win32_wide(&root_dir);
        // SAFETY: `root_wide` is a valid NUL-terminated UTF-16 absolute directory path.
        unsafe {
            let _ = AddDllDirectory(root_wide.as_ptr());
        }

        for ep in native_eps {
            let dll_path = normalize_win32_path(&resolve_readable_path(&ep.resolved_path));
            if let Some(parent) = dll_path.parent()
                && parent != root_dir
            {
                let parent_wide = encode_win32_wide(parent);
                // SAFETY: `parent_wide` is a valid NUL-terminated UTF-16 directory path.
                unsafe {
                    let _ = AddDllDirectory(parent_wide.as_ptr());
                }
            }

            let dll_wide = encode_win32_wide(&dll_path);
            let search_flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
                | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
                | LOAD_LIBRARY_SEARCH_USER_DIRS;
            // SAFETY: `dll_wide` is a valid NUL-terminated UTF-16 path; `hfile` is reserved null.
            let mut hmod = unsafe { LoadLibraryExW(dll_wide.as_ptr(), null_mut(), search_flags) };
            if hmod.is_null() {
                // SAFETY: Fallback search mode for Wine/Win32 configurations requiring altered search path.
                hmod = unsafe {
                    LoadLibraryExW(dll_wide.as_ptr(), null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH)
                };
            }
            if hmod.is_null() {
                // SAFETY: Reads thread-local Win32 error code immediately after failed `LoadLibraryExW`.
                let code = unsafe { GetLastError() };
                bail!(
                    "failed loading guest plugin DLL '{}' for '{}' (Win32 error {code})",
                    dll_path.display(),
                    plugin.id
                );
            }

            let module_base = hmod as usize;
            // SAFETY: A freshly loaded PE64 `HMODULE` maps its committed PE header page at `module_base`.
            let header_page = unsafe { std::slice::from_raw_parts(module_base as *const u8, 0x1000) };
            let module_size = pe_size_of_image(header_page)
                .or_else(|| std::fs::read(&dll_path).ok().and_then(|b| pe_size_of_image(&b)))
                .unwrap_or(0x1000);
            boxon_loader::register_plugin_module(&plugin.id, module_base, module_size);

            let context =
                PinnedPluginContext::new(plugin, title_id, lock.game_version.as_deref());
            let mut shutdown_fn: Option<PluginShutdownFn> = None;

            match &ep.abi {
                PluginAbi::XmpC11V1 => {
                    // SAFETY: `hmod` is valid and `c"xmp_plugin_init"` is NUL-terminated ASCII.
                    let init_sym =
                        unsafe { GetProcAddress(hmod, c"xmp_plugin_init".as_ptr().cast()) };
                    let Some(raw_init) = init_sym else {
                        bail!(
                            "plugin '{}' (abi xmp-c11-v1) is missing export 'xmp_plugin_init'",
                            plugin.id
                        );
                    };
                    // SAFETY: `xmp-c11-v1` specifies `int32_t xmp_plugin_init(const XmpHostV1*)`.
                    let init_fn: PluginInitFn = unsafe { std::mem::transmute(raw_init) };
                    // SAFETY: `hmod` is valid and `c"xmp_plugin_shutdown"` is NUL-terminated ASCII.
                    shutdown_fn = unsafe {
                        GetProcAddress(hmod, c"xmp_plugin_shutdown".as_ptr().cast())
                            .map(|f| std::mem::transmute::<_, PluginShutdownFn>(f))
                    };
                    // SAFETY: `context.host_ptr()` points to a heap-pinned `XmpHostV1`.
                    let rc = unsafe { init_fn(context.host_ptr()) };
                    ensure!(
                        rc == 0,
                        "plugin '{}' xmp_plugin_init failed with status {rc}",
                        plugin.id
                    );
                }
                PluginAbi::ViseV1_1 => {
                    // SAFETY: `hmod` is valid and `c"vise_plugin_init"` is NUL-terminated ASCII.
                    let init_sym =
                        unsafe { GetProcAddress(hmod, c"vise_plugin_init".as_ptr().cast()) };
                    let Some(raw_init) = init_sym else {
                        bail!(
                            "plugin '{}' (abi vise-v1.1) is missing export 'vise_plugin_init'",
                            plugin.id
                        );
                    };
                    // SAFETY: `vise-v1.1` init receives the C11 host table pointer and returns `i32`.
                    let init_fn: PluginInitFn = unsafe { std::mem::transmute(raw_init) };
                    // SAFETY: `hmod` is valid and `c"vise_plugin_shutdown"` is NUL-terminated ASCII.
                    shutdown_fn = unsafe {
                        GetProcAddress(hmod, c"vise_plugin_shutdown".as_ptr().cast())
                            .map(|f| std::mem::transmute::<_, PluginShutdownFn>(f))
                    };
                    // SAFETY: `context.host_ptr()` points to a heap-pinned `XmpHostV1`.
                    let rc = unsafe { init_fn(context.host_ptr()) };
                    ensure!(
                        rc == 0,
                        "plugin '{}' vise_plugin_init failed with status {rc}",
                        plugin.id
                    );
                }
                PluginAbi::RawPeDll | PluginAbi::None | PluginAbi::Custom(_) => {}
            }

            record_active_plugin(plugin.id.clone(), shutdown_fn, context);
            loaded_count += 1;
            println!(
                "plugin dll     {} ({}) at {module_base:#x} (+{module_size:#x})",
                plugin.id,
                ep.abi.as_str()
            );
        }
    }
    if loaded_count > 0 {
        tracing::info!(loaded_count, "native guest plugins initialized");
    }
    Ok(())
}

fn record_active_plugin(
    id: String,
    shutdown: Option<PluginShutdownFn>,
    context: PinnedPluginContext,
) {
    ACTIVE_PLUGINS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(ActivePluginRecord {
            id,
            shutdown,
            context,
        });
}

/// Invokes `xmp_plugin_shutdown` on all initialized plugins in reverse load order.
///
/// Idempotent: taking the active list once guarantees each plugin shuts down at most once even if
/// both normal exit and `before_threads_end` invoke [`shutdown_all`]. Pinned [`XmpHostV1`] tables
/// are retained in `RETIRED_CONTEXTS` so late background threads never observe dangling pointers.
pub fn shutdown_all() {
    let records = {
        let mut active = ACTIVE_PLUGINS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *active)
    };
    if records.is_empty() {
        return;
    }
    let mut retired = Vec::with_capacity(records.len());
    for record in records.into_iter().rev() {
        if let Some(shutdown_fn) = record.shutdown {
            tracing::info!(plugin = %record.id, "shutting down guest plugin");
            // SAFETY: Resolved from a loaded plugin module that remains mapped in this process.
            unsafe { shutdown_fn() };
        }
        retired.push(record.context);
    }
    crate::plugin_abi::clear_all_pad_filters();
    boxon_hle::modules::gameinput::set_input_captured(false);
    RETIRED_CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(retired);
}

struct VfsMountEntry { id: u64, seq: u64, priority: i32, root: PathBuf, _staging: Option<TempDir> }
static VFS_MOUNTS: Mutex<Vec<VfsMountEntry>> = Mutex::new(Vec::new());

fn sync_vfs_mounts_locked(mounts: &mut [VfsMountEntry]) {
    mounts.sort_by_key(|m| (m.priority, m.seq));
    #[cfg(windows)]
    {
        boxon_hle::modules::files::clear_overlay_roots();
        for m in mounts.iter() {
            boxon_hle::modules::files::add_overlay_root(&m.root);
        }
    }
}

pub(crate) fn vfs_register_static_root(dir: &Path) {
    let mut mounts = VFS_MOUNTS.lock().unwrap_or_else(|e| e.into_inner());
    mounts.retain(|existing| existing.id != 0 || existing.root != dir);
    let seq = crate::plugin_abi::NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
    mounts.push(VfsMountEntry { id: 0, seq, priority: 0, root: dir.to_path_buf(), _staging: None });
    sync_vfs_mounts_locked(&mut mounts);
}

fn parse_g_virtual_segments(raw: &str) -> Option<Vec<&str>> {
    let rest = match raw.trim().split_once(':') {
        Some((drive, tail)) if drive.eq_ignore_ascii_case("g") => tail,
        Some(_) => return None,
        None => raw.trim(),
    };
    let mut segs = Vec::new();
    for part in rest.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => return None,
            other => segs.push(other),
        }
    }
    Some(segs)
}

fn stage_file_link(src: &Path, dst: &Path) -> bool {
    if let Some(parent) = dst.parent() && std::fs::create_dir_all(parent).is_err() {
        return false;
    }
    std::fs::hard_link(src, dst).or_else(|_| std::fs::copy(src, dst).map(|_| ())).is_ok()
}

pub(crate) fn vfs_mount_dynamic(
    vpath_c: *const c_char, hpath_c: *const c_char, priority: i32, out_handle: *mut XmpHandle, single_file: bool,
) -> XmpStatus {
    let (Some(vpath), Some(hpath)) = (crate::plugin_abi::cstr_to_str(vpath_c), crate::plugin_abi::cstr_to_str(hpath_c).map(str::trim)) else {
        return XMP_ERR_INVALID_ARG;
    };
    if out_handle.is_null() || hpath.is_empty() { return XMP_ERR_INVALID_ARG; }
    let Some(segs) = parse_g_virtual_segments(vpath).filter(|s| !single_file || !s.is_empty()) else {
        return XMP_ERR_INVALID_ARG;
    };
    let src = resolve_readable_path(Path::new(hpath));
    if (single_file && !src.is_file()) || (!single_file && !src.is_dir()) { return XMP_ERR_NOT_FOUND; }
    let (root, staging) = if !single_file && segs.is_empty() {
        (src, None)
    } else {
        let Ok(tmp) = TempDir::new() else { return XMP_ERR_INTERNAL };
        let dst = segs.into_iter().fold(tmp.path().to_path_buf(), |p, s| p.join(s));
        if single_file {
            if !stage_file_link(&src, &dst) { return XMP_ERR_INTERNAL; }
        } else {
            for entry in walkdir::WalkDir::new(&src).into_iter().flatten() {
                if entry.file_type().is_file()
                    && let Ok(rel) = entry.path().strip_prefix(&src)
                    && !stage_file_link(entry.path(), &dst.join(rel))
                {
                    return XMP_ERR_INTERNAL;
                }
            }
        }
        (tmp.path().to_path_buf(), Some(tmp))
    };
    let id = crate::plugin_abi::NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed);
    let mut mounts = VFS_MOUNTS.lock().unwrap_or_else(|e| e.into_inner());
    mounts.push(VfsMountEntry { id, seq: id, priority, root, _staging: staging });
    sync_vfs_mounts_locked(&mut mounts);
    crate::plugin_abi::write_if_nonnull(out_handle, XmpHandle { id });
    XMP_OK
}

pub(crate) fn vfs_unmount_dynamic(handle: XmpHandle) -> XmpStatus {
    let mut mounts = VFS_MOUNTS.lock().unwrap_or_else(|e| e.into_inner());
    let before = mounts.len();
    mounts.retain(|m| m.id != handle.id);
    if mounts.len() == before { return XMP_ERR_NOT_FOUND; }
    sync_vfs_mounts_locked(&mut mounts);
    XMP_OK
}

#[cfg(test)]
pub(crate) fn mounted_overlay_roots() -> Vec<PathBuf> {
    VFS_MOUNTS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|m| m.root.clone()).collect()
}

#[cfg(test)]
pub(crate) fn clear_recorded_overlay_roots() {
    let mut mounts = VFS_MOUNTS.lock().unwrap_or_else(|e| e.into_inner());
    mounts.clear();
    sync_vfs_mounts_locked(&mut mounts);
}

const VK_TABLE: &[(&str, u32)] = &[
    ("BACKSPACE", 0x08), ("BACK", 0x08), ("TAB", 0x09), ("ENTER", 0x0D), ("RETURN", 0x0D),
    ("PAUSE", 0x13), ("CAPSLOCK", 0x14), ("CAPS", 0x14), ("ESC", 0x1B), ("ESCAPE", 0x1B),
    ("SPACE", 0x20), ("SPACEBAR", 0x20), ("PAGEUP", 0x21), ("PGUP", 0x21), ("PAGEDOWN", 0x22),
    ("PGDN", 0x22), ("END", 0x23), ("HOME", 0x24), ("LEFT", 0x25), ("ARROWLEFT", 0x25),
    ("UP", 0x26), ("ARROWUP", 0x26), ("RIGHT", 0x27), ("ARROWRIGHT", 0x27), ("DOWN", 0x28),
    ("ARROWDOWN", 0x28), ("PRINTSCREEN", 0x2C), ("PRTSC", 0x2C), ("INSERT", 0x2D), ("INS", 0x2D),
    ("DELETE", 0x2E), ("DEL", 0x2E), ("SEMICOLON", 0xBA), (";", 0xBA), ("EQUALS", 0xBB),
    ("PLUS", 0xBB), ("=", 0xBB), ("COMMA", 0xBC), (",", 0xBC), ("MINUS", 0xBD), ("-", 0xBD),
    ("PERIOD", 0xBE), (".", 0xBE), ("SLASH", 0xBF), ("/", 0xBF), ("TILDE", 0xC0), ("GRAVE", 0xC0),
    ("BACKQUOTE", 0xC0), ("`", 0xC0), ("~", 0xC0), ("LBRACKET", 0xDB), ("[", 0xDB),
    ("BACKSLASH", 0xDC), ("\\", 0xDC), ("RBRACKET", 0xDD), ("]", 0xDD), ("QUOTE", 0xDE),
    ("APOSTROPHE", 0xDE), ("'", 0xDE),
];

const PAD_TOKEN_TABLE: &[(&str, u32)] = &[
    ("DPADUP", 1 << 0), ("UP", 1 << 0), ("DPADDOWN", 1 << 1), ("DOWN", 1 << 1),
    ("DPADLEFT", 1 << 2), ("LEFT", 1 << 2), ("DPADRIGHT", 1 << 3), ("RIGHT", 1 << 3),
    ("START", 1 << 4), ("MENU", 1 << 4), ("BACK", 1 << 5), ("VIEW", 1 << 5), ("SELECT", 1 << 5),
    ("LTHUMB", 1 << 6), ("L3", 1 << 6), ("LS", 1 << 6), ("LEFTSTICK", 1 << 6), ("LEFTTHUMB", 1 << 6),
    ("RTHUMB", 1 << 7), ("R3", 1 << 7), ("RS", 1 << 7), ("RIGHTSTICK", 1 << 7), ("RIGHTTHUMB", 1 << 7),
    ("LB", 1 << 8), ("L1", 1 << 8), ("LEFTSHOULDER", 1 << 8), ("LEFTBUMPER", 1 << 8),
    ("RB", 1 << 9), ("R1", 1 << 9), ("RIGHTSHOULDER", 1 << 9), ("RIGHTBUMPER", 1 << 9),
    ("GUIDE", 1 << 10), ("HOME", 1 << 10),
    ("A", 1 << 12), ("CROSS", 1 << 12), ("B", 1 << 13), ("CIRCLE", 1 << 13),
    ("X", 1 << 14), ("SQUARE", 1 << 14), ("Y", 1 << 15), ("TRIANGLE", 1 << 15),
];

fn parse_win32_vk(upper: &str) -> Option<u32> {
    if let [b] = upper.as_bytes() && (b.is_ascii_uppercase() || b.is_ascii_digit()) {
        return Some(u32::from(*b));
    }
    if let Some(n) = upper.strip_prefix('F').and_then(|s| s.parse::<u32>().ok()) && (1..=24).contains(&n) {
        return Some(0x70 + n - 1);
    }
    if let Some(hex) = upper.strip_prefix("0X") { return u32::from_str_radix(hex, 16).ok(); }
    if let Some(d) = upper.strip_prefix("NUMPAD").or_else(|| upper.strip_prefix("NUM")).and_then(|s| s.parse::<u32>().ok()) && d <= 9 {
        return Some(0x60 + d);
    }
    VK_TABLE.iter().find_map(|&(k, vk)| (k == upper).then_some(vk))
}

pub(crate) fn parse_xmp_keybind(key_chord: &str, gamepad_chord: Option<&str>) -> XmpKeybind {
    let (mut modifiers, mut key_code, mut pad_chord_mask) = (0u32, 0u32, 0u32);
    for tok in key_chord.split('+').map(str::trim).filter(|s| !s.is_empty()) {
        let up = tok.to_ascii_uppercase();
        match up.as_str() {
            "SHIFT" | "LSHIFT" | "RSHIFT" => modifiers |= 1 << 0,
            "CTRL" | "CONTROL" | "LCTRL" | "RCTRL" => modifiers |= 1 << 1,
            "ALT" | "MENU" | "LALT" | "RALT" => modifiers |= 1 << 2,
            "SUPER" | "WIN" | "META" | "CMD" | "LWIN" | "RWIN" => modifiers |= 1 << 3,
            _ => if let Some(vk) = parse_win32_vk(&up) { key_code = vk; },
        }
    }
    for tok in gamepad_chord.unwrap_or("").split('+').map(str::trim).filter(|s| !s.is_empty()) {
        let norm: String = tok.chars().filter(|c| !matches!(c, '_' | '-' | ' ')).map(|c| c.to_ascii_uppercase()).collect();
        if let Some(&bit) = PAD_TOKEN_TABLE.iter().find_map(|(k, b)| (*k == norm).then_some(b)) {
            pad_chord_mask |= bit;
        }
    }
    XmpKeybind { key_code, modifiers, pad_chord_mask, reserved: 0 }
}

fn resolve_readable_path(path: &Path) -> PathBuf {
    let visible = guest_visible_path(path);
    if !visible.exists() && path.exists() { path.to_path_buf() } else { visible }
}
#[cfg(windows)]
fn normalize_win32_path(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    PathBuf::from(abs.to_string_lossy().replace('/', "\\"))
}
#[cfg(windows)]
fn encode_win32_wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0u16]).collect()
}
fn is_vfs_overlay_entrypoint(ep: &LockedEntrypoint) -> bool {
    matches!(&ep.kind, EntrypointKind::VfsLoose)
        || matches!(&ep.kind, EntrypointKind::Custom(s) if s.eq_ignore_ascii_case("vfs_overlay") || s.eq_ignore_ascii_case("vfs_loose_file"))
}
fn is_patch_entrypoint(ep: &LockedEntrypoint) -> bool {
    matches!(&ep.kind, EntrypointKind::Patch)
        || matches!(&ep.kind, EntrypointKind::Custom(s) if s.eq_ignore_ascii_case("patch_toml") || s.eq_ignore_ascii_case("toml_patch") || s.eq_ignore_ascii_case("declarative_patch"))
}
#[cfg(windows)]
fn is_native_guest_entrypoint(ep: &LockedEntrypoint) -> bool {
    ep.plane == EntrypointPlane::Guest
        && (matches!(&ep.kind, EntrypointKind::Native)
            || !matches!(&ep.abi, PluginAbi::None)
            || matches!(&ep.kind, EntrypointKind::Custom(s) if s.eq_ignore_ascii_case("native_guest") || s.eq_ignore_ascii_case("vise_asi") || s.eq_ignore_ascii_case("raw_pe_dll")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::ffi::{CStr, c_void};
    use std::ptr;

    use boxon_hle::modules::display::{HdrOverride, hdr_override, set_hdr_override};
    use boxon_hle::modules::gameinput::{PluginPadState, is_input_captured, set_input_captured};
    use boxon_plugins::{
        CompatStatus, EffectiveKeybind, EntrypointPlane, LoadStage, LockedPlugin, Permissions,
    };

    static TEST_SERIAL_LOCK: Mutex<()> = Mutex::new(());
    static SHUTDOWN_LOG: Mutex<Vec<u32>> = Mutex::new(Vec::new());

    fn sample_locked_plugin(
        id: &str,
        root: &Path,
        data: &Path,
        permissions: Permissions,
        entrypoints: Vec<LockedEntrypoint>,
    ) -> LockedPlugin {
        let mut settings = BTreeMap::new();
        settings.insert("enabled_hud".to_owned(), serde_json::json!(true));
        settings.insert("max_distance".to_owned(), serde_json::json!(250));
        settings.insert("fov".to_owned(), serde_json::json!(95.5));
        settings.insert("label".to_owned(), serde_json::json!("synthetic-camera"));

        let keybinds = vec![EffectiveKeybind {
            id: "toggle_overlay".to_owned(),
            label: "Toggle Overlay".to_owned(),
            key: "F4".to_owned(),
            default_key: "F4".to_owned(),
            chord_gamepad: Some("L3+R3".to_owned()),
            default_chord_gamepad: Some("L3+R3".to_owned()),
            description: None,
        }];

        LockedPlugin {
            id: id.to_owned(),
            name: id.to_owned(),
            version: "1.0.0".parse().unwrap(),
            stage: LoadStage::PostLoader,
            compat_status: CompatStatus::Compatible,
            install_dir: root.to_path_buf(),
            data_dir: data.to_path_buf(),
            permissions,
            entrypoints,
            settings,
            keybinds,
        }
    }

    fn synthetic_pe64_with_code(code_rva_2000: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; 0x600];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        buf[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        buf[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        buf[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        buf[0x96..0x98].copy_from_slice(&0x0022u16.to_le_bytes());

        let opt = 0x98usize;
        buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        buf[opt + 16..opt + 20].copy_from_slice(&0x2000u32.to_le_bytes());
        buf[opt + 24..opt + 32].copy_from_slice(&0x0001_4000_0000u64.to_le_bytes());
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
        buf[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes()); // SizeOfImage
        buf[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes()); // SizeOfHeaders
        buf[opt + 68..opt + 70].copy_from_slice(&2u16.to_le_bytes());
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        let sec = opt + 240;
        buf[sec..sec + 5].copy_from_slice(b".text");
        buf[sec + 8..sec + 12].copy_from_slice(&0x0400u32.to_le_bytes()); // VirtualSize
        buf[sec + 12..sec + 16].copy_from_slice(&0x2000u32.to_le_bytes()); // VirtualAddress
        buf[sec + 16..sec + 20].copy_from_slice(&0x0400u32.to_le_bytes()); // SizeOfRawData
        buf[sec + 20..sec + 24].copy_from_slice(&0x0200u32.to_le_bytes()); // PointerToRawData
        buf[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());

        buf[0x200..0x200 + code_rva_2000.len()].copy_from_slice(code_rva_2000);
        buf
    }

    #[test]
    fn provenance_and_load_plan_report_vanilla_and_modded() {
        let tmp = tempfile::tempdir().unwrap();
        let none_plan = load_plan(None).unwrap();
        assert!(!none_plan.is_modded());
        assert_eq!(format_provenance_line(None), "plugins        VANILLA");

        let state_hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let vanilla_lock = PluginLockfile {
            schema_version: "1.0".to_owned(),
            title_id: "00000001".to_owned(),
            game_version: Some("1.0.0".to_owned()),
            plugin_state: PluginState::Vanilla,
            state_sha256: state_hash.to_owned(),
            plugins: Vec::new(),
            keybind_warnings: Vec::new(),
        };
        let vanilla_file = tmp.path().join("vanilla.lock.json");
        std::fs::write(&vanilla_file, vanilla_lock.to_json_pretty().unwrap()).unwrap();
        let loaded_vanilla = load_plan(Some(&vanilla_file)).unwrap();
        assert!(!loaded_vanilla.is_modded());
        assert_eq!(
            format_provenance_line(loaded_vanilla.lockfile()),
            "plugins        VANILLA"
        );

        let modded_lock = PluginLockfile {
            schema_version: "1.0".to_owned(),
            title_id: "00000001".to_owned(),
            game_version: Some("1.2.0".to_owned()),
            plugin_state: PluginState::Modded,
            state_sha256: state_hash.to_owned(),
            plugins: vec![sample_locked_plugin(
                "acme.sample-plugin",
                tmp.path(),
                &tmp.path().join("data"),
                Permissions::default(),
                Vec::new(),
            )],
            keybind_warnings: Vec::new(),
        };
        let modded_file = tmp.path().join("modded.lock.json");
        std::fs::write(&modded_file, modded_lock.to_json_pretty().unwrap()).unwrap();
        let loaded_modded = load_plan(Some(&modded_file)).unwrap();
        assert!(loaded_modded.is_modded());
        assert_eq!(
            format_provenance_line(loaded_modded.lockfile()),
            format!("plugins        MODDED (1 active, state={state_hash})")
        );
    }

    #[test]
    fn pre_loader_mounts_vfs_overlays_from_dir_and_marker_file() {
        let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_recorded_overlay_roots();

        let tmp = tempfile::tempdir().unwrap();
        let vfs_a = tmp.path().join("mod_a/vfs");
        let vfs_b = tmp.path().join("mod_b/vfs");
        std::fs::create_dir_all(&vfs_a).unwrap();
        std::fs::create_dir_all(&vfs_b).unwrap();
        let marker_b = vfs_b.join(".xmp_vfs_anchor");
        std::fs::write(&marker_b, b"ok").unwrap();

        let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let lock = PluginLockfile {
            schema_version: "1.0".to_owned(),
            title_id: "00000001".to_owned(),
            game_version: None,
            plugin_state: PluginState::Modded,
            state_sha256: sha.to_owned(),
            plugins: vec![
                sample_locked_plugin(
                    "acme.vfs-base",
                    tmp.path(),
                    tmp.path(),
                    Permissions::default(),
                    vec![LockedEntrypoint {
                        slot: "vfs".to_owned(),
                        kind: EntrypointKind::VfsLoose,
                        abi: PluginAbi::None,
                        plane: EntrypointPlane::Portable,
                        relative_path: "vfs".to_owned(),
                        resolved_path: vfs_a.clone(),
                        sha256: sha.to_owned(),
                        priority: 0,
                    }],
                ),
                sample_locked_plugin(
                    "acme.vfs-override",
                    tmp.path(),
                    tmp.path(),
                    Permissions::default(),
                    vec![LockedEntrypoint {
                        slot: "vfs".to_owned(),
                        kind: EntrypointKind::Custom("vfs_overlay".to_owned()),
                        abi: PluginAbi::None,
                        plane: EntrypointPlane::Portable,
                        relative_path: "vfs/.xmp_vfs_anchor".to_owned(),
                        resolved_path: marker_b,
                        sha256: sha.to_owned(),
                        priority: 10,
                    }],
                ),
            ],
            keybind_warnings: Vec::new(),
        };

        let plan = PluginPlan {
            lockfile: Some(lock),
        };
        assert_eq!(apply_pre_loader(&plan).unwrap(), 2);
        assert_eq!(mounted_overlay_roots(), vec![vfs_a, vfs_b]);
    }

    #[test]
    fn pristine_rva_image_and_two_phase_patches_validate_conflicts_and_bounds() {
        let raw_pe = synthetic_pe64_with_code(&[0x48, 0x8B, 0x45, 0x18, 0x74, 0x0A, 0xC3]);
        assert_eq!(pe_size_of_image(&raw_pe), Some(0x3000));
        let info = ImageInfo::parse(&raw_pe).unwrap();
        let pristine = build_pristine_rva_image(&raw_pe, &info);
        assert_eq!(pristine.len(), 0x3000);
        assert_eq!(&pristine[0x2000..0x2007], &[0x48, 0x8B, 0x45, 0x18, 0x74, 0x0A, 0xC3]);

        let tmp = tempfile::tempdir().unwrap();
        let p1_path = tmp.path().join("p1.toml");
        std::fs::write(
            &p1_path,
            r#"
[[patches]]
name = "branch_override"
pattern = "48 8B ?? 18 74 0A"
offset = 4
expect = "74 0A"
write = "90 90"
"#,
        )
        .unwrap();

        let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mk_ep = |path: &Path| LockedEntrypoint {
            slot: "patches".to_owned(),
            kind: EntrypointKind::Patch,
            abi: PluginAbi::None,
            plane: EntrypointPlane::Portable,
            relative_path: "patches/main.toml".to_owned(),
            resolved_path: path.to_path_buf(),
            sha256: sha.to_owned(),
            priority: 0,
        };

        let ok_plan = PluginPlan {
            lockfile: Some(PluginLockfile {
                schema_version: "1.0".to_owned(),
                title_id: "00000001".to_owned(),
                game_version: None,
                plugin_state: PluginState::Modded,
                state_sha256: sha.to_owned(),
                plugins: vec![sample_locked_plugin(
                    "acme.patch-one",
                    tmp.path(),
                    tmp.path(),
                    Permissions::default(),
                    vec![mk_ep(&p1_path)],
                )],
                keybind_warnings: Vec::new(),
            }),
        };

        let resolved = resolve_declarative_patches(&ok_plan, &pristine, pristine.len()).unwrap();
        assert_eq!(resolved.len(), 1);
        assert_eq!((resolved[0].start, resolved[0].end), (0x2004, 0x2006));
        assert_eq!(resolved[0].write, vec![0x90, 0x90]);

        // Cross-plugin overlap at RVA 0x2005 must fail phase-2 check_patch_intervals.
        let p2_conflict = tmp.path().join("p2_conflict.toml");
        std::fs::write(
            &p2_conflict,
            "[[patches]]\nname = \"collide\"\nrva = \"0x2005\"\nwrite = \"EB\"\n",
        )
        .unwrap();
        let conflict_plan = PluginPlan {
            lockfile: Some(PluginLockfile {
                schema_version: "1.0".to_owned(),
                title_id: "00000001".to_owned(),
                game_version: None,
                plugin_state: PluginState::Modded,
                state_sha256: sha.to_owned(),
                plugins: vec![
                    sample_locked_plugin(
                        "acme.patch-one",
                        tmp.path(),
                        tmp.path(),
                        Permissions::default(),
                        vec![mk_ep(&p1_path)],
                    ),
                    sample_locked_plugin(
                        "acme.patch-two",
                        tmp.path(),
                        tmp.path(),
                        Permissions::default(),
                        vec![mk_ep(&p2_conflict)],
                    ),
                ],
                keybind_warnings: Vec::new(),
            }),
        };
        assert!(resolve_declarative_patches(&conflict_plan, &pristine, pristine.len()).is_err());

        // Out-of-bounds interval >= image_size must be rejected to protect umem heaps.
        let oob = vec![ResolvedPatch {
            plugin_id: "acme.oob".to_owned(),
            patch_name: "past_end".to_owned(),
            start: 0x2FFF,
            end: 0x3001,
            original: vec![0, 0],
            write: vec![0x90, 0x90],
        }];
        assert!(ensure_patches_within_image(&oob, 0x3000).is_err());
    }

    extern "C" fn dummy_xmp_pad_filter(
        controller_index: u32,
        inout_state: *mut XmpPadState,
        user_data: *mut c_void,
    ) {
        assert_eq!(controller_index, 0);
        if !user_data.is_null() {
            // SAFETY: Non-null `u32` counter supplied by test caller.
            unsafe { *user_data.cast::<u32>() += 1 };
        }
        if !inout_state.is_null() {
            // SAFETY: Non-null `XmpPadState` pointer supplied by filter dispatcher.
            unsafe {
                // Mask XMP_PAD_B (1 << 13) and synthesize XMP_PAD_A (1 << 12).
                (*inout_state).buttons = ((*inout_state).buttons & !(1u32 << 13)) | (1u32 << 12);
                (*inout_state).right_trigger = 0.75;
            }
        }
    }

    fn xmp_str_as_str<'a>(s: XmpStr) -> &'a str {
        assert!(!s.data.is_null());
        // SAFETY: Host-populated `XmpStr` guarantees `s.len` UTF-8 bytes and `data[len] == '\0'`.
        unsafe {
            assert_eq!(*s.data.add(s.len), 0);
            let bytes = std::slice::from_raw_parts(s.data.cast::<u8>(), s.len);
            let slice_str = std::str::from_utf8(bytes).unwrap();
            assert_eq!(CStr::from_ptr(s.data).to_str().unwrap(), slice_str);
            slice_str
        }
    }

    #[test]
    fn xmp_host_v1_exposes_all_five_services_and_enforces_permissions() {
        let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_recorded_overlay_roots();
        crate::plugin_abi::clear_all_pad_filters();
        set_hdr_override(None);
        set_input_captured(false);

        // Byte-exact layout & status parity verified against `x86_64-w64-mingw32-gcc` on
        // `include/xmp_abi.h` and `include/xmp_services.h`.
        assert_eq!(
            (
                XMP_OK,
                XMP_ERR_INVALID_ARG,
                XMP_ERR_ABI_MISMATCH,
                XMP_ERR_NOT_SUPPORTED,
                XMP_ERR_CONFLICT,
                XMP_ERR_WRONG_THREAD,
                XMP_ERR_OUT_OF_BOUNDS,
                XMP_ERR_INTERNAL,
                XMP_ERR_PERMISSION_DENIED,
                XMP_ERR_NOT_FOUND,
                XMP_ERR_BUFFER_TOO_SMALL,
            ),
            (0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10)
        );
        assert_eq!(size_of::<XmpStr>(), 16);
        assert_eq!(size_of::<XmpHandle>(), 8);
        assert_eq!(size_of::<XmpHostV1>(), 176);
        assert_eq!(std::mem::offset_of!(XmpHostV1, ctx), 8);
        assert_eq!(std::mem::offset_of!(XmpHostV1, runner_name), 16);
        assert_eq!(std::mem::offset_of!(XmpHostV1, plugin_data_dir), 144);
        assert_eq!(std::mem::offset_of!(XmpHostV1, log), 160);
        assert_eq!(std::mem::offset_of!(XmpHostV1, query_service), 168);
        assert_eq!(size_of::<XmpKeybind>(), 16);
        assert_eq!(size_of::<XmpConfigV1>(), 56);
        assert_eq!(size_of::<XmpPadState>(), 32);
        assert_eq!(size_of::<XmpInputV1>(), 40);
        assert_eq!(size_of::<XmpHdrConfig>(), 16);
        assert_eq!(size_of::<XmpDisplayInfo>(), 20);
        assert_eq!(size_of::<XmpDisplayV1>(), 32);
        assert_eq!(size_of::<XmpVfsLooseFileV1>(), 40);
        assert_eq!(size_of::<XmpCosaveV1>(), 32);

        let tmp = tempfile::tempdir().unwrap();
        let root_dir = tmp.path().join("store/acme.full@1.0.0");
        let data_dir = tmp.path().join("data/00000001/acme.full");
        let dynamic_vfs = tmp.path().join("dyn_vfs");
        let replacement_file = tmp.path().join("replacement.cfg");
        std::fs::create_dir_all(&root_dir).unwrap();
        std::fs::create_dir_all(&dynamic_vfs).unwrap();
        std::fs::write(&replacement_file, b"fov=105\n").unwrap();

        let all_perms = Permissions {
            input_capture: true,
            display_hdr: true,
            vfs_loose_file: true,
            save_mutation: true,
            ..Permissions::default()
        };
        let mut plugin =
            sample_locked_plugin("acme.full", &root_dir, &data_dir, all_perms, Vec::new());
        plugin.keybinds.push(EffectiveKeybind {
            id: "free_cam".to_owned(),
            label: "Free Camera".to_owned(),
            key: "Ctrl+Shift+F6".to_owned(),
            default_key: "Ctrl+Shift+F6".to_owned(),
            chord_gamepad: Some("LB+RThumb".to_owned()),
            default_chord_gamepad: Some("LB+RThumb".to_owned()),
            description: None,
        });

        let pinned = PinnedPluginContext::new(&plugin, "00000001", Some("1.4.2"));
        // SAFETY: `pinned.host_ptr()` is valid while `pinned` is alive.
        let host = unsafe { &*pinned.host_ptr() };

        assert_eq!(host.size, 176);
        assert_eq!((host.abi_major, host.abi_minor), (1, 0));
        assert_eq!(xmp_str_as_str(host.runner_name), "boxon");
        assert!(!xmp_str_as_str(host.runner_version).is_empty());
        assert_eq!(xmp_str_as_str(host.plane), "guest");
        assert_eq!(xmp_str_as_str(host.target_abi), "pe-x86_64");
        assert_eq!(xmp_str_as_str(host.graphics_api), "vulkan");
        assert_eq!(xmp_str_as_str(host.title_id), "00000001");
        assert_eq!(xmp_str_as_str(host.title_version), "1.4.2");
        assert!(!xmp_str_as_str(host.plugin_root_dir).is_empty());
        assert!(!xmp_str_as_str(host.plugin_data_dir).is_empty());
        (host.log)(host.ctx, 2, XmpStr::from_static_cstr(c"synthetic plugin online"));

        let mut raw_svc: *const c_void = ptr::null();
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.vfs.pack_entry.v1".as_ptr(), 1, 0, &raw mut raw_svc),
            XMP_ERR_NOT_SUPPORTED
        );
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.config.v1".as_ptr(), 2, 0, &raw mut raw_svc),
            XMP_ERR_ABI_MISMATCH
        );
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.config.v1".as_ptr(), 1, 1, &raw mut raw_svc),
            XMP_ERR_ABI_MISMATCH
        );

        // 1. xmp.config.v1
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.config.v1".as_ptr(), 1, 0, &raw mut raw_svc),
            XMP_OK
        );
        assert!(!raw_svc.is_null());
        // SAFETY: Valid `XmpConfigV1` table returned by `query_service`.
        let cfg = unsafe { &*raw_svc.cast::<XmpConfigV1>() };
        assert_eq!((cfg.size, cfg.version_major, cfg.version_minor), (56, 1, 0));
        let mut b = false;
        assert_eq!((cfg.get_bool)(cfg.ctx, c"enabled_hud".as_ptr(), &raw mut b), XMP_OK);
        assert!(b);
        assert_eq!((cfg.get_bool)(cfg.ctx, c"missing_key".as_ptr(), &raw mut b), XMP_ERR_NOT_FOUND);
        let mut dist = 0i64;
        assert_eq!((cfg.get_i64)(cfg.ctx, c"max_distance".as_ptr(), &raw mut dist), XMP_OK);
        assert_eq!(dist, 250);
        let mut fov = 0.0f64;
        assert_eq!((cfg.get_f64)(cfg.ctx, c"fov".as_ptr(), &raw mut fov), XMP_OK);
        assert!((fov - 95.5).abs() < 1e-6);

        let mut str_len = 0usize;
        assert_eq!(
            (cfg.get_string)(cfg.ctx, c"label".as_ptr(), ptr::null_mut(), 0, &raw mut str_len),
            XMP_OK
        );
        assert_eq!(str_len, "synthetic-camera".len());
        let mut tiny = [0 as c_char; 8];
        assert_eq!(
            (cfg.get_string)(cfg.ctx, c"label".as_ptr(), tiny.as_mut_ptr(), tiny.len(), &raw mut str_len),
            XMP_ERR_BUFFER_TOO_SMALL
        );
        let mut str_buf = vec![0 as c_char; str_len + 1];
        assert_eq!(
            (cfg.get_string)(cfg.ctx, c"label".as_ptr(), str_buf.as_mut_ptr(), str_buf.len(), &raw mut str_len),
            XMP_OK
        );
        // SAFETY: `get_string` wrote a NUL-terminated UTF-8 string into `str_buf`.
        assert_eq!(unsafe { CStr::from_ptr(str_buf.as_ptr()) }.to_str().unwrap(), "synthetic-camera");

        let mut kb = XmpKeybind::default();
        assert_eq!((cfg.get_keybind)(cfg.ctx, c"toggle_overlay".as_ptr(), &raw mut kb), XMP_OK);
        assert_eq!(
            kb,
            XmpKeybind { key_code: 0x73, modifiers: 0, pad_chord_mask: (1 << 6) | (1 << 7), reserved: 0 }
        );
        assert_eq!((cfg.get_keybind)(cfg.ctx, c"free_cam".as_ptr(), &raw mut kb), XMP_OK);
        assert_eq!(
            kb,
            XmpKeybind { key_code: 0x75, modifiers: (1 << 0) | (1 << 1), pad_chord_mask: (1 << 8) | (1 << 7), reserved: 0 }
        );

        // 2. xmp.input.v1
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.input.v1".as_ptr(), 1, 0, &raw mut raw_svc),
            XMP_OK
        );
        // SAFETY: Valid `XmpInputV1` table.
        let input = unsafe { &*raw_svc.cast::<XmpInputV1>() };
        assert_eq!((input.size, input.version_major, input.version_minor), (40, 1, 0));
        let mut filter_hits = 0u32;
        let mut filter_handle = XmpHandle::default();
        assert_eq!(
            (input.register_pad_filter)(
                input.ctx,
                100,
                Some(dummy_xmp_pad_filter),
                (&raw mut filter_hits).cast::<c_void>(),
                &raw mut filter_handle,
            ),
            XMP_OK
        );
        assert_ne!(filter_handle.id, 0);
        // GDK B = 0x8, LB = 0x400 -> dummy_xmp_pad_filter masks B and synthesizes A (GDK A = 0x4).
        let mut gdk_pad = PluginPadState {
            buttons: 0x0008 | 0x0400,
            ..PluginPadState::default()
        };
        crate::plugin_abi::bridge_gameinput_pad_filter(ptr::null_mut(), &raw mut gdk_pad);
        assert_eq!(filter_hits, 1);
        assert_eq!(gdk_pad.buttons, 0x0004 | 0x0400);
        assert!((gdk_pad.right_trigger - 0.75).abs() < 1e-6);

        assert_eq!((input.set_input_captured)(input.ctx, true), XMP_OK);
        assert!(is_input_captured());
        assert_eq!((input.set_input_captured)(input.ctx, false), XMP_OK);
        assert!(!is_input_captured());
        assert_eq!((input.unregister_pad_filter)(input.ctx, filter_handle), XMP_OK);
        assert_eq!((input.unregister_pad_filter)(input.ctx, filter_handle), XMP_ERR_NOT_FOUND);

        // 3. xmp.display.v1
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.display.v1".as_ptr(), 1, 0, &raw mut raw_svc),
            XMP_OK
        );
        // SAFETY: Valid `XmpDisplayV1` table.
        let disp = unsafe { &*raw_svc.cast::<XmpDisplayV1>() };
        assert_eq!((disp.size, disp.version_major, disp.version_minor), (32, 1, 0));
        let hdr_cfg = XmpHdrConfig {
            enabled: true,
            reserved: [0; 3],
            max_luminance: 1000.0,
            min_luminance: 0.01,
            max_full_frame_luminance: 600.0,
        };
        assert_eq!((disp.set_hdr_override)(disp.ctx, &raw const hdr_cfg), XMP_OK);
        assert_eq!(
            hdr_override(),
            Some(HdrOverride {
                enabled: true,
                min_tone_map_luminance: 0.01,
                max_tone_map_luminance: 1000.0,
                max_full_frame_tone_map_luminance: 600.0,
            })
        );
        let mut disp_info = XmpDisplayInfo::default();
        assert_eq!((disp.get_display_info)(disp.ctx, &raw mut disp_info), XMP_OK);
        assert!(disp_info.width > 0 && disp_info.height > 0);
        assert!(disp_info.hdr_supported && disp_info.hdr_active);
        assert!((disp_info.native_max_luminance - 1000.0).abs() < 1e-4);
        set_hdr_override(None);

        // 4. xmp.vfs.loose_file.v1
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.vfs.loose_file.v1".as_ptr(), 1, 0, &raw mut raw_svc),
            XMP_OK
        );
        // SAFETY: Valid `XmpVfsLooseFileV1` table.
        let vfs = unsafe { &*raw_svc.cast::<XmpVfsLooseFileV1>() };
        assert_eq!((vfs.size, vfs.version_major, vfs.version_minor), (40, 1, 0));
        let dyn_vfs_c = std::ffi::CString::new(dynamic_vfs.to_str().unwrap()).unwrap();
        let mut mount_h = XmpHandle::default();
        assert_eq!(
            (vfs.mount_overlay_dir)(vfs.ctx, c"G:\\".as_ptr(), dyn_vfs_c.as_ptr(), 50, &raw mut mount_h),
            XMP_OK
        );
        assert_ne!(mount_h.id, 0);
        assert_eq!(mounted_overlay_roots().last(), Some(&guest_visible_path(&dynamic_vfs)));

        let repl_c = std::ffi::CString::new(replacement_file.to_str().unwrap()).unwrap();
        let mut rule_h = XmpHandle::default();
        assert_eq!(
            (vfs.redirect_file)(vfs.ctx, c"G:\\config\\camera.cfg".as_ptr(), repl_c.as_ptr(), 80, &raw mut rule_h),
            XMP_OK
        );
        assert_ne!(rule_h.id, 0);
        let staged_root = mounted_overlay_roots().last().cloned().unwrap();
        assert_eq!(std::fs::read(staged_root.join("config/camera.cfg")).unwrap(), b"fov=105\n");
        assert_eq!((vfs.unmount)(vfs.ctx, rule_h), XMP_OK);
        assert_eq!((vfs.unmount)(vfs.ctx, mount_h), XMP_OK);
        assert_eq!((vfs.unmount)(vfs.ctx, mount_h), XMP_ERR_NOT_FOUND);

        // 5. xmp.cosave.v1
        assert_eq!(
            (host.query_service)(host.ctx, c"xmp.cosave.v1".as_ptr(), 1, 0, &raw mut raw_svc),
            XMP_OK
        );
        // SAFETY: Valid `XmpCosaveV1` table.
        let cosave = unsafe { &*raw_svc.cast::<XmpCosaveV1>() };
        assert_eq!((cosave.size, cosave.version_major, cosave.version_minor), (32, 1, 0));
        let mut blob_len = 99usize;
        assert_eq!(
            (cosave.read_blob)(cosave.ctx, c"slot_0".as_ptr(), c"rig_state".as_ptr(), ptr::null_mut(), 0, &raw mut blob_len),
            XMP_ERR_NOT_FOUND
        );
        assert_eq!(blob_len, 0);
        let payload = b"synthetic-cosave-state-v1";
        assert_eq!(
            (cosave.write_blob)(cosave.ctx, c"../escape".as_ptr(), c"rig".as_ptr(), payload.as_ptr(), payload.len()),
            XMP_ERR_INVALID_ARG
        );
        assert_eq!(
            (cosave.write_blob)(cosave.ctx, c"slot_0".as_ptr(), c"rig_state".as_ptr(), payload.as_ptr(), payload.len()),
            XMP_OK
        );
        assert!(plugin.guest_data_dir().join("cosave/slot_0__rig_state.bin").is_file());
        assert_eq!(
            (cosave.read_blob)(cosave.ctx, c"slot_0".as_ptr(), c"rig_state".as_ptr(), ptr::null_mut(), 0, &raw mut blob_len),
            XMP_OK
        );
        assert_eq!(blob_len, payload.len());
        let mut short_buf = [0u8; 4];
        assert_eq!(
            (cosave.read_blob)(cosave.ctx, c"slot_0".as_ptr(), c"rig_state".as_ptr(), short_buf.as_mut_ptr(), short_buf.len(), &raw mut blob_len),
            XMP_ERR_BUFFER_TOO_SMALL
        );
        let mut out_buf = vec![0u8; blob_len];
        assert_eq!(
            (cosave.read_blob)(cosave.ctx, c"slot_0".as_ptr(), c"rig_state".as_ptr(), out_buf.as_mut_ptr(), out_buf.len(), &raw mut blob_len),
            XMP_OK
        );
        assert_eq!(out_buf, payload);

        // Capability denial check when permissions are false:
        let restricted = sample_locked_plugin(
            "acme.unprivileged",
            &root_dir,
            &data_dir,
            Permissions::default(),
            Vec::new(),
        );
        let restricted_ctx = PinnedPluginContext::new(&restricted, "00000001", None);
        // SAFETY: `restricted_ctx.host_ptr()` is valid.
        let rhost = unsafe { &*restricted_ctx.host_ptr() };
        assert_eq!(
            (rhost.query_service)(rhost.ctx, c"xmp.config.v1".as_ptr(), 1, 0, &raw mut raw_svc),
            XMP_OK
        );
        assert!(!raw_svc.is_null());
        for denied in [
            c"xmp.input.v1",
            c"xmp.display.v1",
            c"xmp.vfs.loose_file.v1",
            c"xmp.cosave.v1",
        ] {
            assert_eq!(
                (rhost.query_service)(rhost.ctx, denied.as_ptr(), 1, 0, &raw mut raw_svc),
                XMP_ERR_PERMISSION_DENIED
            );
            assert!(raw_svc.is_null());
        }
    }

    unsafe extern "C" fn shutdown_first() {
        SHUTDOWN_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(1);
    }

    unsafe extern "C" fn shutdown_second() {
        SHUTDOWN_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(2);
    }

    #[test]
    fn shutdown_all_runs_in_reverse_order_and_is_idempotent() {
        let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        shutdown_all();
        SHUTDOWN_LOG
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();

        let tmp = tempfile::tempdir().unwrap();
        let p1 = sample_locked_plugin(
            "acme.first",
            tmp.path(),
            tmp.path(),
            Permissions::default(),
            Vec::new(),
        );
        let p2 = sample_locked_plugin(
            "acme.second",
            tmp.path(),
            tmp.path(),
            Permissions::default(),
            Vec::new(),
        );
        record_active_plugin(
            p1.id.clone(),
            Some(shutdown_first),
            PinnedPluginContext::new(&p1, "00000001", None),
        );
        record_active_plugin(
            p2.id.clone(),
            Some(shutdown_second),
            PinnedPluginContext::new(&p2, "00000001", None),
        );

        shutdown_all();
        shutdown_all();
        assert_eq!(
            *SHUTDOWN_LOG.lock().unwrap_or_else(|e| e.into_inner()),
            vec![2, 1]
        );
    }
}

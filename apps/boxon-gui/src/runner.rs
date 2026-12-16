//! Runtime binary probing, warm-and-launch command generation, and isolated child execution.
//!
//! Threading: pure helpers (`proton_rank`, `compat_data_path_from`, `live_log_dir_from`,
//! `check_x11_display`, `steer_wine_to_x11`) are side-effect free and unit-tested; the streaming
//! child runner spawns one reader thread per pipe and the calling thread polls for exit, a stop
//! request or the first fatal output line (`detect_fatal_line`). Obligation: `O75`.

use std::fmt;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::config::EffectiveConfig;

/// Actionable error surfaced when `boxon` or the host Wine/Proton runtime cannot be located.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    MissingRuntime {
        component: String,
        #[allow(dead_code)]
        searched: Vec<PathBuf>,
        hint: String,
    },
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRuntime {
                component,
                hint,
                ..
            } => write!(f, "Missing {component} runtime. {hint}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

/// Discovered runtime executables ready for warm/launch invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimePaths {
    pub boxon_bin: PathBuf,
    pub host_boxon_bin: Option<PathBuf>,
    pub vk_store_bin: Option<PathBuf>,
    pub runner_bin: Option<PathBuf>,
    pub umem_so: Option<PathBuf>,
    pub compat_data_path: Option<PathBuf>,
    pub compat_client_path: Option<PathBuf>,
}

/// Probes sibling directories, standard cache/Proton locations, overrides, and `PATH`.
pub struct RuntimeProbe;

impl RuntimeProbe {
    /// Resolves Boxon (and Wine/Proton + support paths on non-Windows hosts) or returns an actionable [`RuntimeError`].
    pub fn find_runtime(
        override_boxon: Option<&Path>,
        override_wine: Option<&Path>,
    ) -> Result<RuntimePaths, RuntimeError> {
        Self::find_runtime_for_mode(override_boxon, override_wine, false)
    }

    /// Like [`RuntimeProbe::find_runtime`], preferring `boxon-diag.exe` over `boxon-release.exe`
    /// when `diagnostic` is `true` so `launch_mode = "diagnostic"` selects the diagnostics build.
    pub fn find_runtime_for_mode(
        override_boxon: Option<&Path>,
        override_wine: Option<&Path>,
        diagnostic: bool,
    ) -> Result<RuntimePaths, RuntimeError> {
        let mut searched_boxon = Vec::new();
        let boxon_bin = if let Some(explicit) = override_boxon.filter(|p| !p.as_os_str().is_empty())
        {
            searched_boxon.push(explicit.to_path_buf());
            if explicit.is_dir() {
                // INVARIANT (#538): If a user saved a runtime directory path (e.g. from an older
                // folder picker), resolve the preferred Windows runtime executable inside it
                // instead of failing unconditionally.
                let win_names = preferred_win_names(diagnostic);
                let search_dirs = vec![
                    explicit.to_path_buf(),
                    explicit.join("lib/boxon"),
                    explicit.join("lib64/boxon"),
                ];
                if let Some(resolved) =
                    find_boxon_in_dirs(&search_dirs, win_names, &mut searched_boxon)
                {
                    resolved
                } else {
                    return Err(RuntimeError::MissingRuntime {
                        component: "boxon.exe".to_owned(),
                        searched: searched_boxon,
                        hint: format!(
                            "No `boxon-release.exe` / `boxon.exe` found inside `{}`. Select `boxon-release.exe` directly in Settings -> Developer options, or clear the path to auto-detect.",
                            explicit.display()
                        ),
                    });
                }
            } else if explicit.is_file() {
                #[cfg(unix)]
                {
                    let is_exe = explicit
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("exe"));
                    if !is_exe {
                        // INVARIANT: On Unix, launching console titles requires the Windows
                        // `boxon-release.exe` / `boxon.exe` runtime under Wine/Proton (native
                        // Linux `boxon` bails with "running target binaries requires Windows").
                        // If a user points Runtime Path at `/usr/bin/boxon` or `<tarball>/bin/boxon`,
                        // auto-resolve the sibling `../lib/boxon/boxon-release.exe` when present,
                        // otherwise fail with an actionable message instead of running the Linux CLI.
                        let win_names = preferred_win_names(diagnostic);
                        let mut fallback_dirs = Vec::new();
                        if let Some(dir) = explicit.parent() {
                            fallback_dirs.push(dir.to_path_buf());
                            if let Some(parent) = dir.parent() {
                                fallback_dirs.push(parent.join("lib/boxon"));
                                fallback_dirs.push(parent.join("lib64/boxon"));
                            }
                        }
                        if let Some(resolved) =
                            find_boxon_in_dirs(&fallback_dirs, win_names, &mut searched_boxon)
                        {
                            resolved
                        } else {
                            return Err(RuntimeError::MissingRuntime {
                                component: "boxon.exe".to_owned(),
                                searched: searched_boxon,
                                hint: format!(
                                    "`{}` is the native Linux CLI binary, not the Windows runtime. Clear Runtime Path in Settings -> Developer options to auto-detect `boxon-release.exe`, or select `/usr/lib/boxon/boxon-release.exe`.",
                                    explicit.display()
                                ),
                            });
                        }
                    } else {
                        explicit.to_path_buf()
                    }
                }
                #[cfg(not(unix))]
                {
                    explicit.to_path_buf()
                }
            } else {
                return Err(RuntimeError::MissingRuntime {
                    component: "boxon".to_owned(),
                    searched: searched_boxon,
                    hint: "Select `boxon-release.exe` in Settings -> Developer options, or clear the path to auto-detect an installed Boxon.".to_owned(),
                });
            }
        } else if cfg!(windows) {
            let names = if diagnostic {
                &["boxon-diag.exe", "boxon.exe", "boxon-release.exe"]
            } else {
                &["boxon-release.exe", "boxon.exe", "boxon-diag.exe"]
            };
            find_sibling_boxon(names, &mut searched_boxon)
                .or_else(|| find_in_path(names, &mut searched_boxon))
                .ok_or_else(|| RuntimeError::MissingRuntime {
                    component: "boxon".to_owned(),
                    searched: searched_boxon,
                    hint: "Make sure `boxon-release.exe` sits next to Boxon Launcher, or choose it in Settings -> Developer options.".to_owned(),
                })?
        } else {
            find_windows_boxon_on_unix(&mut searched_boxon, diagnostic).ok_or_else(|| {
                RuntimeError::MissingRuntime {
                    component: "boxon.exe".to_owned(),
                    searched: searched_boxon,
                    hint: "Install the Boxon package (it provides `/usr/lib/boxon/boxon-release.exe`), or select `boxon-release.exe` in Settings -> Developer options.".to_owned(),
                }
            })?
        };

        let host_boxon_bin = if cfg!(windows) {
            Some(boxon_bin.clone())
        } else {
            let mut searched_host = Vec::new();
            find_sibling_boxon(&["boxon"], &mut searched_host)
                .or_else(|| find_in_path(&["boxon"], &mut searched_host))
        };

        let runner_bin = if cfg!(windows) {
            None
        } else if let Some(explicit_w) = override_wine.filter(|p| !p.as_os_str().is_empty()) {
            let searched = vec![explicit_w.to_path_buf()];
            if explicit_w.is_file() {
                Some(explicit_w.to_path_buf())
            } else {
                return Err(RuntimeError::MissingRuntime {
                    component: "Wine/Proton".to_owned(),
                    searched,
                    hint: "Choose a working Wine or Proton runner in Settings -> Developer options, or install Steam and a Proton build (Library -> Tools -> Proton), or Wine.".to_owned(),
                });
            }
        } else if boxon_bin
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        {
            let mut searched_wine = Vec::new();
            let wine = find_env_proton(&mut searched_wine)
                .or_else(|| find_boxon_proton(&mut searched_wine))
                .or_else(|| find_steam_proton(&mut searched_wine))
                .or_else(|| find_in_path(&["proton", "wine64", "wine"], &mut searched_wine))
                .ok_or_else(|| RuntimeError::MissingRuntime {
                    component: "Wine/Proton".to_owned(),
                    searched: searched_wine,
                    hint: "Install Steam and a Proton build from it (Library -> Tools -> Proton), or install Wine, or choose the runner executable in Settings -> Developer options.".to_owned(),
                })?;
            Some(wine)
        } else {
            None
        };

        let umem_so = if cfg!(windows) || runner_bin.is_none() {
            None
        } else {
            find_umem_so(&boxon_bin)
        };

        let (compat_data_path, compat_client_path) = if cfg!(windows) {
            (None, None)
        } else if let Some(ref runner) = runner_bin
            && is_proton_runner(runner)
        {
            (
                Some(resolve_compat_data_path()),
                resolve_compat_client_path(runner),
            )
        } else {
            (None, None)
        };

        let vk_store_bin = find_vk_store(&boxon_bin);

        Ok(RuntimePaths {
            boxon_bin,
            host_boxon_bin,
            vk_store_bin,
            runner_bin,
            umem_so,
            compat_data_path,
            compat_client_path,
        })
    }
}

/// Returns `true` when `path` points to a Proton entrypoint script.
pub(crate) fn is_proton_runner(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("proton"))
}

/// Converts a Unix absolute path `/a/b` to a Wine `Z:\a\b` path, leaving Windows/relative paths intact.
pub(crate) fn to_wine_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    if raw.starts_with('/') {
        format!("Z:{}", raw.replace('/', "\\"))
    } else {
        raw.into_owned()
    }
}

/// The `BOXON_HW_RT` value the launcher exports (`"1"` or `"0"`) from the inherited `VKB_HW_RT` /
/// `BOXON_HW_RT`: hardware ray query / RTAS is opt-in, so only an explicit on (`1`/`true`/`on`) in
/// either, with no explicit off (`0`/`false`/`off`) in either, gives `"1"`. Mirrors
/// `vkback::rtas::hw_rt_enabled` (the GUI does not link `vkback`).
pub(crate) fn hw_rt_env_value(vkb: Option<&str>, boxon: Option<&str>) -> &'static str {
    let parse = |v: Option<&str>| match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on") => Some(true),
        Some("0" | "false" | "off") => Some(false),
        _ => None,
    };
    let parsed = [parse(vkb), parse(boxon)];
    if !parsed.contains(&Some(false)) && parsed.contains(&Some(true)) { "1" } else { "0" }
}

fn preferred_win_names(diagnostic: bool) -> &'static [&'static str] {
    if diagnostic {
        &["boxon-diag.exe", "boxon.exe", "boxon-release.exe"]
    } else {
        &["boxon-release.exe", "boxon.exe", "boxon-diag.exe"]
    }
}

// INVARIANT: System package directories (`/usr/lib/boxon`, `/usr/local/lib/boxon`) are always
// appended AFTER `BOXON_BIN_DIR`, `$XDG_CACHE_HOME/boxon-vulkan/bin`, `$HOME/.cache/boxon-vulkan/bin`,
// and local cargo target directories so developer builds always override system-installed packages.
#[cfg(unix)]
fn push_unix_system_lib_dirs(dirs: &mut Vec<PathBuf>) {
    dirs.push(PathBuf::from("/usr/lib/boxon"));
    dirs.push(PathBuf::from("/usr/local/lib/boxon"));
}

fn find_windows_boxon_on_unix(searched: &mut Vec<PathBuf>, diagnostic: bool) -> Option<PathBuf> {
    let win_names = preferred_win_names(diagnostic);
    if let Some(found) = find_sibling_boxon(win_names, searched) {
        return Some(found);
    }

    let mut dirs = Vec::new();
    if let Some(bin_dir) = std::env::var_os("BOXON_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(bin_dir));
    }
    if let Some(xdg_cache) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(xdg_cache).join("boxon-vulkan/bin"));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let home = PathBuf::from(home);
        dirs.push(home.join(".cache/boxon-vulkan/bin"));
    }

    let mut target_roots = Vec::new();
    if let Some(root) = std::env::var_os("CARGO_TARGET_ROOT").filter(|v| !v.is_empty()) {
        target_roots.push(PathBuf::from(root));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        target_roots.push(PathBuf::from(home).join(".cache/cargo-target"));
    }
    for root in target_roots {
        for sub in ["boxon-vulkan", "boxon-pe"] {
            dirs.push(root.join(sub).join("x86_64-pc-windows-msvc/release"));
            dirs.push(root.join(sub).join("x86_64-pc-windows-msvc/diag"));
        }
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
        && exe_dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "release" || n == "debug")
        && let Some(target_dir) = exe_dir.parent()
    {
        dirs.push(target_dir.join("x86_64-pc-windows-msvc/release"));
        dirs.push(target_dir.join("x86_64-pc-windows-msvc/diag"));
    }

    #[cfg(unix)]
    push_unix_system_lib_dirs(&mut dirs);

    let path_names = if diagnostic {
        &["boxon-diag.exe", "boxon.exe", "boxon-release.exe"][..]
    } else {
        &["boxon-release.exe", "boxon.exe"][..]
    };
    find_boxon_in_dirs(&dirs, win_names, searched)
        .or_else(|| find_in_path(path_names, searched))
}

fn parse_env_defaults(contents: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for raw in contents.lines() {
        let mut line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("export ") {
            line = rest.trim_start();
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim().to_owned();
        if key.is_empty() {
            continue;
        }
        let mut val = v.trim();
        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val = &val[1..val.len() - 1];
        }
        out.push((key, val.to_owned()));
    }
    out
}

// INVARIANT: Never auto-discover external home-directory `baseline_flags.env` files; GUI and CLI
// runs must share identical default env flags unless `BOXON_FLAGS_FILE` is explicitly set.
fn find_baseline_flags_file_from(val: Option<&std::ffi::OsStr>) -> Option<PathBuf> {
    let p = PathBuf::from(val.filter(|v| !v.is_empty())?);
    p.is_file().then_some(p)
}

fn find_baseline_flags_file() -> Option<PathBuf> {
    find_baseline_flags_file_from(std::env::var_os("BOXON_FLAGS_FILE").as_deref())
}

/// Pure helper for [`warm_stamp_env_overrides`] so unit tests can verify `BOXON_HW_RT` and
/// `BOXON_FLAGS_FILE` resolution without mutating process-global environment variables (`#433`, `#538`).
///
/// INVARIANT (#538, Rule 10): Parse `BOXON_FLAGS_FILE` *before* defaulting `BOXON_HW_RT=0` so an
/// explicit `BOXON_HW_RT=1` or `VKB_HW_RT=1` in a user-provided flags file takes effect (while
/// explicit process environment variables still win over the flags file).
pub(crate) fn warm_stamp_env_overrides_from(
    vkb_hw_rt: Option<&str>,
    boxon_hw_rt: Option<&str>,
    flags_file: Option<&Path>,
) -> (bool, Vec<(String, String)>) {
    let mut flag_entries: Vec<(String, String)> = Vec::new();
    if let Some(flags_path) = flags_file
        && let Ok(text) = std::fs::read_to_string(flags_path)
    {
        for (k, v) in parse_env_defaults(&text) {
            if std::env::var_os(&k).is_none() {
                flag_entries.push((k, v));
            }
        }
    }
    let flag_val = |key: &str| {
        flag_entries
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    };
    let eff_vkb = vkb_hw_rt.or_else(|| flag_val("VKB_HW_RT"));
    let eff_boxon = boxon_hw_rt.or_else(|| flag_val("BOXON_HW_RT"));
    let hw_rt = hw_rt_env_value(eff_vkb, eff_boxon) == "1";
    let mut env = vec![(
        "BOXON_HW_RT".to_owned(),
        if hw_rt { "1" } else { "0" }.to_owned(),
    )];
    for (k, v) in flag_entries {
        if !env.iter().any(|(ek, _)| ek == &k) {
            env.push((k, v));
        }
    }
    (hw_rt, env)
}

/// Resolves the `WarmStamp`-relevant environment overrides (`BOXON_HW_RT` and any
/// `BOXON_FLAGS_FILE` entries not overridden by the process environment) so
/// `AppCore::is_title_shader_ready` computes the exact same `WarmStamp` as
/// `LaunchPlan::build_warm_and_run_commands` (`#433`, Rule 10).
pub(crate) fn warm_stamp_env_overrides() -> (bool, Vec<(String, String)>) {
    let flags = find_baseline_flags_file();
    warm_stamp_env_overrides_from(
        std::env::var("VKB_HW_RT").ok().as_deref(),
        std::env::var("BOXON_HW_RT").ok().as_deref(),
        flags.as_deref(),
    )
}

fn find_env_proton(searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let val = std::env::var_os("BOXON_PROTON").filter(|v| !v.is_empty())?;
    let p = PathBuf::from(val);
    searched.push(p.clone());
    p.is_file().then_some(p)
}

fn find_boxon_proton(searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty())?;
    let home = PathBuf::from(home);
    find_boxon_proton_from(&home, searched)
}

/// Searches `<home>/.local/share/boxon-proton/` for Boxon's managed Proton entrypoint (`#373`).
///
/// INVARIANT (#373): Both [`RuntimeProbe::find_runtime_for_mode`] and
/// [`crate::runtime_installer`] resolve the managed runtime through this exact path order so an
/// atomic install into `~/.local/share/boxon-proton/proton-custom/` is discovered immediately on
/// the next probe without restarting `boxon-gui`.
pub(crate) fn find_boxon_proton_from(home: &Path, searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let roots = [home.join(".local/share/boxon-proton")];
    for dir in &roots {
        for rel in ["proton-custom/proton", "proton-patched/proton"] {
            let cand = dir.join(rel);
            searched.push(cand.clone());
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    find_proton_under_roots(&roots, searched)
}

/// Discovers the active Unix Wine/Proton runner without requiring `boxon-release.exe` to exist
/// (`#373`), mirroring the exact precedence of [`RuntimeProbe::find_runtime_for_mode`].
pub(crate) fn discover_wine_runner_only(override_wine: Option<&Path>) -> Option<PathBuf> {
    if cfg!(windows) {
        return None;
    }
    if let Some(explicit_w) = override_wine.filter(|p| !p.as_os_str().is_empty()) {
        return explicit_w.is_file().then(|| explicit_w.to_path_buf());
    }
    let mut searched = Vec::new();
    find_env_proton(&mut searched)
        .or_else(|| find_boxon_proton(&mut searched))
        .or_else(|| find_steam_proton(&mut searched))
        .or_else(|| find_in_path(&["proton", "wine64", "wine"], &mut searched))
}

fn find_umem_so(boxon_bin: &Path) -> Option<PathBuf> {
    find_unix_lib(
        boxon_bin.parent().as_slice(),
        "BOXON_UMEM_SO",
        "libvkback_unix.so",
    )
}

/// Boxon's SDL3 input library (`#296`, `libboxon_input_unix.so`), searched like
/// `libvkback_unix.so` and also next to it (`near`: the runtime binary's and the vkback
/// library's directories). The run loads it only under Wine; what it picks is
/// `BOXON_INPUT_BACKEND` and whether SDL3 starts.
pub(crate) fn find_input_so(near: &[&Path]) -> Option<PathBuf> {
    find_unix_lib(near, "BOXON_INPUT_SO", "libboxon_input_unix.so")
}

/// The input library a launch of `runtime` gives the run as `BOXON_INPUT_SO`: [`find_input_so`]
/// near the runtime binary and the vkback library (the search alone without a runtime).
///
/// INVARIANT (#296): the launch's environment and the Controllers panel's "what a run would
/// pick" (`controllers::launch_backend`, through [`configured_input_so`]) both use this one
/// lookup, so the panel never shows `unixlib` for a library the run is not given, or the reverse.
pub(crate) fn launch_input_so(runtime: Option<&RuntimePaths>) -> Option<PathBuf> {
    let near: Vec<&Path> = runtime
        .into_iter()
        .flat_map(|r| {
            [
                r.boxon_bin.parent(),
                r.umem_so.as_deref().and_then(Path::parent),
            ]
        })
        .flatten()
        .collect();
    find_input_so(&near)
}

/// [`launch_input_so`] for the runtime a launch with the launcher's saved Runtime / Wine paths
/// (empty: auto-detect) and launch mode would find; the search alone when none is found (no run
/// can start then).
pub(crate) fn configured_input_so(
    runtime_path: &str,
    wine_path: &str,
    diagnostic: bool,
) -> Option<PathBuf> {
    let path = |p: &str| (!p.is_empty()).then(|| PathBuf::from(p));
    let (runtime_path, wine_path) = (path(runtime_path), path(wine_path));
    let runtime = RuntimeProbe::find_runtime_for_mode(
        runtime_path.as_deref(),
        wine_path.as_deref(),
        diagnostic,
    )
    .ok();
    launch_input_so(runtime.as_ref())
}

/// A Boxon unix library `file`: `env_var` when it names a file, else in the directories `near`,
/// `BOXON_BIN_DIR`, the install directory under the cache, the Wine cargo target and the system
/// library directories, in that order.
fn find_unix_lib(near: &[&Path], env_var: &str, file: &str) -> Option<PathBuf> {
    if let Some(env_so) = std::env::var_os(env_var).filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env_so);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut dirs: Vec<PathBuf> = near.iter().map(|d| d.to_path_buf()).collect();
    if let Some(bin_dir) = std::env::var_os("BOXON_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(bin_dir));
    }
    if let Some(xdg_cache) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(xdg_cache).join("boxon-vulkan/bin"));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let home = PathBuf::from(home);
        dirs.push(home.join(".cache/boxon-vulkan/bin"));
        dirs.push(home.join(".cache/cargo-target/boxon-wine/release"));
    }
    #[cfg(unix)]
    push_unix_system_lib_dirs(&mut dirs);
    dirs.into_iter()
        .map(|dir| dir.join(file))
        .find(|cand| cand.is_file())
}

fn find_vk_store(boxon_bin: &Path) -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        "vk-store.exe"
    } else {
        "vk-store"
    };
    find_vk_store_named(boxon_bin, bin_name)
}

fn find_vk_store_named(boxon_bin: &Path, bin_name: &str) -> Option<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(parent) = boxon_bin.parent() {
        dirs.push(parent.to_path_buf());
    }
    if let Some(bin_dir) = std::env::var_os("BOXON_BIN_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(bin_dir));
    }
    if let Some(xdg_cache) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(xdg_cache).join("boxon-vulkan/bin"));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let home = PathBuf::from(home);
        dirs.push(home.join(".cache/boxon-vulkan/bin"));
        dirs.push(home.join(".cache/cargo-target/boxon-greenfield/release"));
    }
    #[cfg(unix)]
    push_unix_system_lib_dirs(&mut dirs);
    for dir in dirs {
        let cand = dir.join(bin_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let mut searched = Vec::new();
    find_in_path(&[bin_name], &mut searched)
}

/// Per-user directory for the diagnostic log, frame screenshots and PortWatch CSV of a run:
/// `$XDG_RUNTIME_DIR/boxon` (private to the user, tmpfs), else `/tmp/boxon-<uid>`. It replaces the
/// shared, world-writable `/tmp/vkback-live`, which another user on the machine could have created
/// first or read.
pub(crate) fn live_log_dir() -> PathBuf {
    let xdg = std::env::var("XDG_RUNTIME_DIR").ok();
    live_log_dir_from(xdg.as_deref(), current_uid())
}

pub(crate) fn live_log_dir_from(xdg_runtime: Option<&str>, uid: Option<u32>) -> PathBuf {
    if let Some(xdg) = xdg_runtime.map(str::trim).filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("boxon");
    }
    match uid {
        Some(uid) => PathBuf::from(format!("/tmp/boxon-{uid}")),
        None => std::env::temp_dir().join("boxon"),
    }
}

#[cfg(unix)]
fn current_uid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata("/proc/self").ok().map(|m| m.uid())
}

#[cfg(not(unix))]
fn current_uid() -> Option<u32> {
    None
}

/// Creates [`live_log_dir`] readable by the user alone and returns it.
pub(crate) fn ensure_live_log_dir() -> std::io::Result<PathBuf> {
    let dir = live_log_dir();
    std::fs::create_dir_all(&dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(dir)
}

/// Pre-flight for a Wine/Proton launch: Boxon presents through `winex11`, which needs an X
/// server (XWayland on a Wayland desktop). Without `DISPLAY` Wine opens no window at all, or, if
/// it picks `winewayland`, a blank one that never receives a frame.
pub(crate) fn check_x11_display(display: Option<&str>) -> Result<(), String> {
    if display.is_some_and(|d| !d.trim().is_empty()) {
        return Ok(());
    }
    Err("No X11 display is available (`DISPLAY` is not set). Boxon presents through X11 under Wine/Proton. On a Wayland desktop enable XWayland in your compositor and start the launcher from a session that exports `DISPLAY`, or log in to an X11 session, then launch again.".to_owned())
}

/// `WINEDLLOVERRIDES` for a launch: whatever the user already set plus `winewayland.drv=d`, which
/// keeps Wine/Proton on the X11 driver (a `winewayland` window under Boxon's `winex11` present
/// path stays blank and silent).
pub(crate) fn steer_wine_to_x11(existing: Option<&str>) -> String {
    let existing = existing.map(str::trim).filter(|v| !v.is_empty());
    match existing {
        Some(v) if v.contains("winewayland") => v.to_owned(),
        Some(v) => format!("{v};winewayland.drv=d"),
        None => "winewayland.drv=d".to_owned(),
    }
}

/// Whether a launch needs the host's X server itself: Gamescope brings its own for the game.
pub(crate) fn plan_needs_host_x11(plan: &LaunchPlan, runtime: &RuntimePaths) -> bool {
    runtime.runner_bin.is_some() && !plan.run_cmd.iter().any(|a| a == "gamescope")
}

/// The helper programs a Boxon runtime needs beside `boxon-release.exe`, by file name, that
/// cannot be found: the Wine unix bridge, then `vk-store`, `translate-dir`, `dxil-probe`,
/// `rect-gs`, looked for next to the runtime and `vk-store` (`VKB_TRANSLATE_DIR` /
/// `VKB_DXIL_PROBE` may point elsewhere).
pub(crate) fn missing_runtime_tools(rt: &RuntimePaths) -> Vec<&'static str> {
    missing_runtime_tools_for(rt, cfg!(windows))
}

fn missing_runtime_tools_for(rt: &RuntimePaths, is_windows: bool) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if !is_windows && rt.runner_bin.is_some() && rt.umem_so.is_none() {
        missing.push("libvkback_unix.so");
    }
    let mut dirs: Vec<&Path> = Vec::new();
    dirs.extend(rt.vk_store_bin.as_deref().and_then(Path::parent));
    dirs.extend(rt.boxon_bin.parent());
    if rt.vk_store_bin.is_none() {
        missing.push("vk-store");
    }
    for (name, env) in [
        ("translate-dir", Some("VKB_TRANSLATE_DIR")),
        ("dxil-probe", Some("VKB_DXIL_PROBE")),
        ("rect-gs", None),
    ] {
        let file = if is_windows { format!("{name}.exe") } else { name.to_owned() };
        let via_env = env
            .and_then(std::env::var_os)
            .filter(|v| !v.is_empty())
            .is_some_and(|v| Path::new(&v).is_file());
        if !via_env && !dirs.iter().any(|d| d.join(&file).is_file()) {
            missing.push(name);
        }
    }
    missing
}

fn resolve_wine_prefix_path() -> PathBuf {
    if let Some(xdg_data) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg_data).join("boxon/wine-prefix");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join(".local/share/boxon/wine-prefix");
    }
    PathBuf::from("/tmp/boxon-wine-prefix")
}

/// Standard Linux Vulkan ICD search directories checked by [`auto_radv_icd_env_from_host`].
#[cfg(target_os = "linux")]
const LINUX_VULKAN_ICD_DIRS: &[&str] = &[
    "/usr/share/vulkan/icd.d",
    "/usr/local/share/vulkan/icd.d",
    "/etc/vulkan/icd.d",
];

/// Selects Mesa RADV automatically when both RADV (`radeon_icd.x86_64.json`) and AMDVLK
/// (`amd_icd64.json`) are installed on Linux and the user did not explicitly set
/// `VK_DRIVER_FILES` or `VK_ICD_FILENAMES`.
///
/// INVARIANT (#372): When both `amdvlk` and Mesa RADV are present, Vulkan loader enumeration can
/// pick `amdvlk` and crash or misrender. Pinning both `VK_DRIVER_FILES` (Vulkan loader 1.3.204+)
/// and `VK_ICD_FILENAMES` (older loaders) to RADV fixes this zero-config while strictly preserving
/// any explicit user override and staying a no-op on RADV-only or non-AMD hosts.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn auto_radv_icd_env(
    existing_driver_files: Option<&str>,
    existing_icd_filenames: Option<&str>,
    search_dirs: &[&Path],
) -> Option<Vec<(String, String)>> {
    if existing_driver_files.is_some_and(|v| !v.trim().is_empty())
        || existing_icd_filenames.is_some_and(|v| !v.trim().is_empty())
    {
        return None;
    }
    let radv = search_dirs
        .iter()
        .map(|d| d.join("radeon_icd.x86_64.json"))
        .find(|p| p.is_file())?;
    let has_amdvlk = search_dirs
        .iter()
        .any(|d| d.join("amd_icd64.json").is_file());
    if !has_amdvlk {
        return None;
    }
    let radv_str = radv.display().to_string();
    Some(vec![
        ("VK_DRIVER_FILES".to_owned(), radv_str.clone()),
        ("VK_ICD_FILENAMES".to_owned(), radv_str),
    ])
}

/// Host wrapper for [`auto_radv_icd_env`] reading `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` from the
/// current process environment and checking standard Linux ICD directories.
#[cfg(target_os = "linux")]
fn auto_radv_icd_env_from_host() -> Vec<(String, String)> {
    let dirs: Vec<&Path> = LINUX_VULKAN_ICD_DIRS.iter().map(Path::new).collect();
    auto_radv_icd_env(
        std::env::var("VK_DRIVER_FILES").ok().as_deref(),
        std::env::var("VK_ICD_FILENAMES").ok().as_deref(),
        &dirs,
    )
    .unwrap_or_default()
}

#[cfg(not(target_os = "linux"))]
fn auto_radv_icd_env_from_host() -> Vec<(String, String)> {
    Vec::new()
}

/// The Wine/Proton half of the run environment: the compat/prefix paths, ProtonFixes and Wayland
/// guards, `WINEDLLPATH`, the vkback bridge (`BOXON_VKBACK`, `BOXON_UMEM_SO`), automatic RADV ICD
/// selection when AMDVLK is co-installed (`#372`), and the input library. Empty without a runner
/// (a native Windows host). One function for the launch plan and for [`query_gpu_report`], so a
/// probe loads exactly what a launch loads (Rule 10).
fn wine_runtime_env(runtime: &RuntimePaths) -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = Vec::new();
    let Some(ref runner) = runtime.runner_bin else {
        return env;
    };
    env.extend(auto_radv_icd_env_from_host());
    if is_proton_runner(runner) {
        if let Some(ref compat_data) = runtime.compat_data_path {
            env.push((
                "STEAM_COMPAT_DATA_PATH".to_owned(),
                compat_data.display().to_string(),
            ));
        }
        if let Some(ref compat_client) = runtime.compat_client_path {
            env.push((
                "STEAM_COMPAT_CLIENT_INSTALL_PATH".to_owned(),
                compat_client.display().to_string(),
            ));
        }
        // INVARIANT (#212): Disable ProtonFixes hooks and Proton upscaler DLL replacement
        // by default so Boxon boots standalone without host D3D12 / vkd3d-proton interception.
        if std::env::var_os("PROTON_NO_PROTONFIXES").is_none() {
            env.push(("PROTON_NO_PROTONFIXES".to_owned(), "1".to_owned()));
        }
        if std::env::var_os("PROTONFIXES_DISABLE").is_none() {
            env.push(("PROTONFIXES_DISABLE".to_owned(), "1".to_owned()));
        }
        if std::env::var_os("PROTON_FSR4_UPGRADE").is_none() {
            env.push(("PROTON_FSR4_UPGRADE".to_owned(), "0".to_owned()));
        }
        if std::env::var_os("WINE_UPSCALER_REPLACE").is_none() {
            env.push(("WINE_UPSCALER_REPLACE".to_owned(), "0".to_owned()));
        }
        // INVARIANT (#310): Match tools/run-env.sh's 60 ms PulseAudio/PipeWire buffer floor
        // (Rule 10 parity) so 10-38 ms scheduler run-queue waits do not cause live audio xruns.
        if std::env::var_os("PULSE_LATENCY_MSEC").is_none() {
            env.push(("PULSE_LATENCY_MSEC".to_owned(), "60".to_owned()));
        }
        env.push(("SteamAppId".to_owned(), "0".to_owned()));
        // INVARIANT (#wayland-x11): Boxon presents through `winex11`; Proton's opt-in
        // Wayland driver would open a blank window, so keep it off. `WINEDLLOVERRIDES`
        // stays Proton's own (the stock-Wine branch below sets `winewayland.drv=d`).
        env.push(("PROTON_ENABLE_WAYLAND".to_owned(), "0".to_owned()));
        env.push(("PROTON_USE_WINEWAYLAND".to_owned(), "0".to_owned()));
    } else {
        // INVARIANT: For stock system `wine`, isolate Boxon into its own prefix and
        // disable Mono/Gecko installer popups so first-time launch never stalls.
        if std::env::var_os("WINEPREFIX").is_none() {
            env.push((
                "WINEPREFIX".to_owned(),
                resolve_wine_prefix_path().display().to_string(),
            ));
        }
        // Same `winewayland` guard as the Proton branch (#wayland-x11).
        let overrides = std::env::var("WINEDLLOVERRIDES")
            .unwrap_or_else(|_| "mscoree,mshtml=".to_owned());
        env.push((
            "WINEDLLOVERRIDES".to_owned(),
            steer_wine_to_x11(Some(&overrides)),
        ));
    }
    if let Some(dll_path) = build_winedllpath(&runtime.boxon_bin, runtime.umem_so.as_deref()) {
        env.push(("WINEDLLPATH".to_owned(), dll_path));
    }
    if std::env::var_os("BOXON_VKBACK").is_none() {
        env.push(("BOXON_VKBACK".to_owned(), "2".to_owned()));
    }
    if std::env::var_os("UMEM_LAZY_UNBIND").is_none() {
        env.push(("UMEM_LAZY_UNBIND".to_owned(), "0".to_owned()));
    }
    if let Some(ref umem_so) = runtime.umem_so {
        env.push(("BOXON_UMEM_SO".to_owned(), umem_so.display().to_string()));
    }
    // INVARIANT (#296): the SDL3 input library the run loads under Wine is the one next to
    // the runtime the launcher found, the same file `tools/run-env.sh` exports for CLI runs
    // (Rule 10), found by the lookup the Controllers panel uses (`launch_input_so`).
    // Without it `BOXON_INPUT_BACKEND=auto` reads pads through Wine's HID path.
    if let Some(input_so) = launch_input_so(Some(runtime)) {
        env.push(("BOXON_INPUT_SO".to_owned(), input_so.display().to_string()));
    }
    env
}

/// Builds `WINEDLLPATH` so Wine/Proton can locate Boxon's builtin stub DLL (`boxon_vkback.dll`
/// and `x86_64-unix/boxon_vkback.so`) for universal `MemoryWineLoadUnixLib` (class 1000) fallback.
fn build_winedllpath(boxon_bin: &Path, umem_so: Option<&Path>) -> Option<String> {
    let mut dirs = Vec::new();
    for base in [boxon_bin.parent(), umem_so.and_then(Path::parent)]
        .into_iter()
        .flatten()
    {
        let wine_dir = base.join("wine");
        if wine_dir.is_dir() && !dirs.contains(&wine_dir) {
            dirs.push(wine_dir);
        }
    }
    #[cfg(unix)]
    for sys in ["/usr/lib/boxon/wine", "/usr/local/lib/boxon/wine"] {
        let p = PathBuf::from(sys);
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    if dirs.is_empty() {
        return None;
    }
    let mut joined: Vec<String> = dirs.into_iter().map(|d| d.display().to_string()).collect();
    if let Some(existing) = std::env::var_os("WINEDLLPATH").filter(|v| !v.is_empty()) {
        joined.push(existing.to_string_lossy().into_owned());
    }
    Some(joined.join(":"))
}

/// Classifies one output line of a Boxon / Wine / Proton session as a fatal failure, giving the
/// user-facing reason, or `None` for any other line.
///
/// INVARIANT (#fatal-launch): `renderer did not start` is the vkback bridge's own fatal line (it
/// logs it both plain and as `vkback live: ERROR renderer did not start: ...`, `wine/vkback-bridge`):
/// the window opens but nothing is ever drawn, so the launcher must say so instead of "Running".
/// Other `vkback live: ERROR ...` lines (page-mapping copy timeout, shader-store read) say in their
/// own text that the renderer goes on, so they are *not* fatal.
fn detect_fatal_line(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.contains("vkback: the unix library did not load") {
        return Some(
            "Vulkan Wine bridge failed to load (`libvkback_unix.so`). Ensure Wine/Proton and `boxon_vkback.dll` are installed."
                .to_owned(),
        );
    }
    if let Some((_, why)) = trimmed.split_once("renderer did not start") {
        let why = why.trim_start_matches([':', ' ']).trim();
        return Some(if why.is_empty() {
            "The Vulkan renderer did not start (check the Live session log and `vk.log`).".to_owned()
        } else {
            format!("The Vulkan renderer did not start: {why}")
        });
    }
    if trimmed.contains("thread caused non-unwinding panic. aborting.")
        || trimmed.contains("panic in a function that cannot unwind")
    {
        return Some("Boxon runtime aborted unexpectedly (check Live session log).".to_owned());
    }
    if trimmed.starts_with("Boxon: unhandled exception") {
        return Some(trimmed.to_owned());
    }
    None
}

/// Detects fatal runtime panics, renderer start failures or Wine unix-bridge load failures that
/// Proton can mask behind exit code 0 (see [`detect_fatal_line`]).
fn detect_fatal_session_output(stdout: &str, stderr: &str) -> Option<String> {
    [stderr, stdout]
        .into_iter()
        .flat_map(str::lines)
        .find_map(detect_fatal_line)
}

fn resolve_compat_data_path() -> PathBuf {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    compat_data_path_from(
        env("STEAM_COMPAT_DATA_PATH"),
        env("HOME").as_deref(),
        env("XDG_DATA_HOME").as_deref(),
    )
}

/// The Proton prefix parent (`STEAM_COMPAT_DATA_PATH`) for a launch, first match wins:
/// an explicitly configured `explicit` path, a `~/.local/share/boxon-proton-custom` the user set
/// up, Boxon's own `<data>/boxon/proton-compat` once it exists, a pre-rename
/// `~/.local/share/boxon-proton-custom`, and otherwise Boxon's own path (created
/// and initialised on first launch, see [`proton_prefix_ready`]). So the legacy prefix is only ever
/// reused when Boxon has not made its own, never in preference to it.
pub(crate) fn compat_data_path_from(
    explicit: Option<PathBuf>,
    home: Option<&Path>,
    xdg_data: Option<&Path>,
) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    let own = match (xdg_data, home) {
        (Some(xdg), _) => Some(xdg.join("boxon/proton-compat")),
        (None, Some(home)) => Some(home.join(".local/share/boxon/proton-compat")),
        (None, None) => None,
    };
    let custom = home.map(|h| h.join(".local/share/boxon-proton-custom"));
    if let Some(c) = custom.filter(|c| c.is_dir()) {
        return c;
    }
    if let Some(o) = own.clone().filter(|o| o.is_dir()) {
        return o;
    }
    own.unwrap_or_else(|| PathBuf::from("/tmp/boxon-proton-compat"))
}

/// Whether Proton has already built the Wine prefix inside `compat_data` (`<compat>/pfx` with
/// its registry hive). `proton runinprefix` never creates one (it skips `setup_prefix()`), so a
/// prefix that is not ready must be created once with [`prefix_bootstrap_step`] first.
pub(crate) fn proton_prefix_ready(compat_data: &Path) -> bool {
    compat_data.join("pfx/system.reg").is_file()
}

/// The one-time command that makes Proton create (`setup_prefix()`) and initialise the prefix:
/// `proton waitforexitandrun wineboot -u`, which returns once Wine has finished updating it.
pub(crate) fn prefix_bootstrap_step(
    runner: &Path,
    env: &[(String, String)],
) -> PipelineWarmStep {
    PipelineWarmStep {
        label: "Preparing Wine prefix\u{2026}".to_owned(),
        cmd: vec![
            runner.display().to_string(),
            "waitforexitandrun".to_owned(),
            "wineboot".to_owned(),
            "-u".to_owned(),
        ],
        env: env.to_vec(),
    }
}

/// How long [`query_gpu_report`] waits for the Windows build under the runner (a cold Proton start
/// plus the Vulkan enumeration, which wakes a runtime-suspended GPU).
const GPU_REPORT_TIMEOUT: Duration = Duration::from_secs(40);

/// `boxon config --gpu-json` asked of the Windows build under the Wine/Proton runner: the one
/// process that can run the engine's own GPU enumerator (`gpusel`, through `libvkback_unix.so`),
/// since the host `boxon` is not the Windows build and answers "runs only in the Windows build".
/// `None` when there is no runner, when Proton's prefix does not exist yet (`runinprefix` never
/// creates one and a health check must not bootstrap it), or when the run fails or times out
/// (every child is stopped, never left behind).
///
/// INVARIANT (#gui-gpu-report): the environment is [`wine_runtime_env`], the launch plan's own, so
/// the probe loads the same bridge a launch does (Rule 10). Without this report every Linux
/// adapter stays at the kernel-only sysfs answer (`usable: false`, no VRAM), the Graphics check
/// fails on a working GPU and auto-tune reads it as a small card (`O75`).
pub(crate) fn query_gpu_report(runtime: &RuntimePaths) -> Option<String> {
    let runner = runtime.runner_bin.as_deref()?;
    let proton = is_proton_runner(runner);
    if proton && !runtime.compat_data_path.as_deref().is_some_and(proton_prefix_ready) {
        return None;
    }
    let boxon = runtime.boxon_bin.display().to_string();
    let mut args: Vec<&str> = Vec::new();
    if proton {
        args.push("runinprefix");
    }
    args.extend([boxon.as_str(), "config", "--gpu-json"]);

    let ctrl = Arc::new(LaunchController::default());
    let done = Arc::new(AtomicBool::new(false));
    let watchdog = {
        let (ctrl, done) = (Arc::clone(&ctrl), Arc::clone(&done));
        std::thread::spawn(move || {
            let t0 = Instant::now();
            while !done.load(Ordering::Acquire) {
                if t0.elapsed() >= GPU_REPORT_TIMEOUT {
                    ctrl.request_stop();
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })
    };
    let (status, stdout) =
        run_isolated_child_streaming(runner, &args, &wine_runtime_env(runtime), None, &ctrl, |_| {});
    done.store(true, Ordering::Release);
    let _ = watchdog.join();
    if !matches!(status, LaunchStatus::Exited(0)) {
        return None;
    }
    gpu_json_line(&stdout)
}

/// The `--gpu-json` report line in a runner's stdout (Wine/Proton may print notices around it).
pub(crate) fn gpu_json_line(stdout: &str) -> Option<String> {
    stdout
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with('{') && l.contains("\"devices\""))
        .map(str::to_owned)
}

fn resolve_compat_client_path(runner: &Path) -> Option<PathBuf> {
    if let Some(val) =
        std::env::var_os("STEAM_COMPAT_CLIENT_INSTALL_PATH").filter(|v| !v.is_empty())
    {
        return Some(PathBuf::from(val));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let home = PathBuf::from(home);
        let bp = home.join(".local/share/boxon-proton");
        if runner.starts_with(&bp) {
            return Some(bp);
        }
        // A Proton that lives in a Steam install (native or Flatpak) belongs to that install.
        if let Some(steam) = steam_install_roots(&home)
            .into_iter()
            .find(|steam| runner.starts_with(steam))
        {
            return Some(steam);
        }
        if bp.is_dir() {
            return Some(bp);
        }
        if let Some(steam) = steam_install_roots(&home).into_iter().find(|s| s.is_dir()) {
            return Some(steam);
        }
    }
    runner
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
}

fn sibling_search_dirs(exe: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = exe.parent() {
        dirs.push(dir.to_path_buf());
        if let Some(parent) = dir.parent() {
            for rel in ["bin", "lib/boxon", "lib64/boxon"] {
                let candidate = parent.join(rel);
                if candidate.is_dir() && !dirs.contains(&candidate) {
                    dirs.push(candidate);
                }
            }
        }
    }
    dirs
}

fn find_sibling_boxon(names: &[&str], searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dirs = sibling_search_dirs(&exe);
    find_boxon_in_dirs(&dirs, names, searched)
}

pub(crate) fn find_boxon_in_dirs(
    dirs: &[PathBuf],
    names: &[&str],
    searched: &mut Vec<PathBuf>,
) -> Option<PathBuf> {
    for dir in dirs {
        for name in names {
            let candidate = dir.join(name);
            searched.push(candidate.clone());
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Steam install roots under `home`: native, `~/.steam` symlinks and the Flatpak Steam
/// (`com.valvesoftware.Steam`) data directory, in that order.
fn steam_install_roots(home: &Path) -> Vec<PathBuf> {
    vec![
        home.join(".local/share/Steam"),
        home.join(".steam/steam"),
        home.join(".steam/root"),
        home.join(".var/app/com.valvesoftware.Steam/.local/share/Steam"),
        home.join(".var/app/com.valvesoftware.Steam/data/Steam"),
    ]
}

/// Directories that hold Proton builds: each Steam root's `steamapps/common` (official Proton)
/// and `compatibilitytools.d` (GE-Proton and other custom builds), plus the system-wide tool dir.
pub(crate) fn steam_proton_roots(home: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = home {
        for steam in steam_install_roots(home) {
            roots.push(steam.join("steamapps/common"));
            roots.push(steam.join("compatibilitytools.d"));
        }
    }
    roots.push(PathBuf::from("/usr/share/steam/compatibilitytools.d"));
    roots
}

fn find_steam_proton(searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    find_proton_under_roots(&steam_proton_roots(home.as_deref()), searched)
}

/// Preference of one Proton directory name; the larger value is chosen.
///
/// Class first (an official numbered release beats a custom build such as `GE-Proton10-4`, which
/// beats `Proton - Experimental`, which beats the stop-gap `Proton Hotfix`), then the numeric
/// components of the name compared as numbers, so `Proton 10.0` outranks `Proton 9.0` and
/// `GE-Proton10-1` outranks `GE-Proton9-27` (a plain string sort puts `10` before `9`).
fn proton_rank(dir_name: &str) -> (u8, Vec<u64>) {
    let lower = dir_name.to_ascii_lowercase();
    let mut version = Vec::new();
    let mut digits = String::new();
    for c in lower.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() {
            digits.push(c);
        } else if !digits.is_empty() {
            if let Ok(n) = digits.parse() {
                version.push(n);
            }
            digits.clear();
        }
    }
    let class = if lower.contains("hotfix") {
        0
    } else if lower.contains("experimental") || version.is_empty() {
        1
    } else if lower.starts_with("proton ") {
        3
    } else {
        2
    };
    (class, version)
}

/// The most preferred `proton` script under `roots` (see [`proton_rank`]; ties go to the later name).
pub(crate) fn find_proton_under_roots(
    roots: &[PathBuf],
    searched: &mut Vec<PathBuf>,
) -> Option<PathBuf> {
    let mut candidates: Vec<((u8, Vec<u64>), String, PathBuf)> = Vec::new();
    for root in roots {
        let Ok(rd) = std::fs::read_dir(root) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let dir_name = entry.file_name().to_string_lossy().to_string();
            let proton_bin = path.join("proton");
            searched.push(proton_bin.clone());
            if (dir_name.to_ascii_lowercase().contains("proton") || root.ends_with("compatibilitytools.d"))
                && proton_bin.is_file()
            {
                candidates.push((proton_rank(&dir_name), dir_name, proton_bin));
            }
        }
    }
    candidates.sort();
    candidates.pop().map(|(_, _, bin)| bin)
}

/// Returns `true` when `gamescope` is supported on this OS (Linux) and found on `PATH` (`#538`).
pub(crate) fn gamescope_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        find_in_path(&["gamescope"], &mut Vec::new()).is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn find_in_path(names: &[&str], searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            searched.push(candidate.clone());
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Explicit status of an isolated warm or launch subprocess.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "value")]
pub enum LaunchStatus {
    Idle,
    Warming,
    Running,
    Stopped,
    Exited(i32),
    Failed(String),
}

impl LaunchStatus {
    /// True while a shader warm or game process is actively running.
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Warming | Self::Running)
    }

    /// Human-readable single-line label safe for non-technical users.
    pub fn display_label(&self) -> String {
        match self {
            Self::Idle => "Ready".to_owned(),
            Self::Warming => "Preparing shader cache...".to_owned(),
            Self::Running => "Game running".to_owned(),
            Self::Stopped => "Stopped".to_owned(),
            Self::Exited(0) => "Exited cleanly".to_owned(),
            Self::Exited(code) => format!("Exited (code {code})"),
            Self::Failed(msg) => format!("Issue: {msg}"),
        }
    }
}

/// Shared stop signal and active process group leader PID for cancelling an in-flight launch or warm step.
#[derive(Debug, Default)]
pub struct LaunchController {
    stop_requested: AtomicBool,
    active_pid: AtomicU32,
}

impl LaunchController {
    /// Clears any prior stop request before starting a new child process.
    pub fn reset(&self) {
        self.stop_requested.store(false, Ordering::Release);
        self.active_pid.store(0, Ordering::Release);
    }

    /// Returns whether cancellation has been requested.
    pub fn is_stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    /// Requests cancellation and signals the active process group without blocking the UI thread.
    pub fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::Release);
        #[cfg(unix)]
        {
            let pid = self.active_pid.load(Ordering::Acquire);
            if pid != 0 {
                // SAFETY: `-(pid as pid_t)` targets the child's isolated process group (`process_group(0)`).
                unsafe {
                    libc::kill(-(pid as libc::pid_t), libc::SIGTERM);
                }
            }
        }
    }
}

/// RAII process-tree supervisor ensuring child and grandchild processes exit cleanly on stop or drop (#339).
struct ProcessSupervisor {
    #[cfg(unix)]
    pid: u32,
    #[cfg(windows)]
    job: windows_sys::Win32::Foundation::HANDLE,
    armed: bool,
}

impl ProcessSupervisor {
    fn attach(child: &std::process::Child) -> Self {
        #[cfg(unix)]
        {
            Self {
                pid: child.id(),
                armed: true,
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
            use windows_sys::Win32::System::JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW,
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JobObjectExtendedLimitInformation, SetInformationJobObject,
            };
            // SAFETY: creates an unnamed job object configured to kill every assigned process on close.
            let job: HANDLE = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if !job.is_null() {
                // SAFETY: POD Win32 struct valid when all-zero initialized.
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                // SAFETY: `info` matches `JobObjectExtendedLimitInformation`.
                let ok_info = unsafe {
                    SetInformationJobObject(
                        job,
                        JobObjectExtendedLimitInformation,
                        (&raw const info).cast(),
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    )
                };
                let ok_assign = if ok_info != 0 {
                    // SAFETY: `job` and `child` are live Win32 handles.
                    unsafe { AssignProcessToJobObject(job, child.as_raw_handle() as HANDLE) }
                } else {
                    0
                };
                if ok_assign == 0 {
                    // SAFETY: job handle is valid and unused on failure.
                    unsafe { CloseHandle(job) };
                    return Self {
                        job: std::ptr::null_mut(),
                        armed: false,
                    };
                }
            }
            Self {
                job,
                armed: !job.is_null(),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = child;
            Self { armed: false }
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }

    fn terminate(
        &mut self,
        child: &mut std::process::Child,
        program: &Path,
        args: &[&str],
        env: &[(String, String)],
    ) {
        self.armed = false;
        #[cfg(unix)]
        {
            terminate_process_group(self.pid, Some(child));
            terminate_wine_prefix(program, args, env);
        }
        #[cfg(windows)]
        {
            let _ = (program, args, env);
            if !self.job.is_null() {
                // SAFETY: valid job handle containing `child` and its descendants.
                unsafe {
                    windows_sys::Win32::System::JobObjects::TerminateJobObject(self.job, 1);
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (program, args, env);
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ProcessSupervisor {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.armed && self.pid != 0 {
            terminate_process_group(self.pid, None);
        }
        #[cfg(windows)]
        if !self.job.is_null() {
            // SAFETY: valid job handle created in `attach`.
            unsafe {
                if self.armed {
                    windows_sys::Win32::System::JobObjects::TerminateJobObject(self.job, 1);
                }
                windows_sys::Win32::Foundation::CloseHandle(self.job);
            }
            self.job = std::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
fn terminate_process_group(pid: u32, mut child: Option<&mut std::process::Child>) {
    if pid == 0 {
        return;
    }
    let pgid = -(pid as libc::pid_t);
    // SAFETY: `pgid` is the child's own process group (`process_group(0)`).
    unsafe {
        libc::kill(pgid, libc::SIGTERM);
    }
    let mut reaped = false;
    let deadline = Instant::now() + Duration::from_millis(1500);
    while Instant::now() < deadline {
        if !reaped
            && let Some(c) = child.as_deref_mut()
            && matches!(c.try_wait(), Ok(Some(_)) | Err(_))
        {
            reaped = true;
        }
        // SAFETY: signal 0 probes whether any process remains in the process group.
        let alive = unsafe { libc::kill(pgid, 0) } == 0
            || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
        if !alive {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    // Escalate to SIGKILL for the whole process group if anything survived SIGTERM.
    // SAFETY: `pgid` is the child's isolated process group.
    let still_alive = unsafe { libc::kill(pgid, 0) } == 0
        || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    if still_alive {
        // SAFETY: escalate to SIGKILL on the child's isolated process group.
        unsafe {
            libc::kill(pgid, libc::SIGKILL);
        }
    }
    if !reaped && let Some(c) = child {
        let _ = c.kill();
        let _ = c.wait();
    }
}

#[cfg(unix)]
fn terminate_wine_prefix(program: &Path, args: &[&str], env: &[(String, String)]) {
    let uses_wine = env
        .iter()
        .any(|(k, _)| k == "WINEPREFIX" || k == "STEAM_COMPAT_DATA_PATH")
        || std::iter::once(program)
            .chain(args.iter().copied().map(Path::new))
            .any(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| matches!(n, "proton" | "wine" | "wine64"))
            });
    if !uses_wine {
        return;
    }

    let wineprefix = env
        .iter()
        .find(|(k, _)| k == "WINEPREFIX")
        .map(|(_, v)| v.clone())
        .or_else(|| {
            env.iter()
                .find(|(k, _)| k == "STEAM_COMPAT_DATA_PATH")
                .map(|(_, v)| Path::new(v).join("pfx").display().to_string())
        })
        .or_else(|| {
            std::env::var_os("WINEPREFIX")
                .filter(|v| !v.is_empty())
                .map(|v| PathBuf::from(v).display().to_string())
                .or_else(|| {
                    std::env::var_os("STEAM_COMPAT_DATA_PATH")
                        .filter(|v| !v.is_empty())
                        .map(|v| PathBuf::from(v).join("pfx").display().to_string())
                })
                .or_else(|| {
                    std::env::var_os("HOME")
                        .filter(|v| !v.is_empty())
                        .map(|h| PathBuf::from(h).join(".wine"))
                        .filter(|p| p.is_dir())
                        .map(|p| p.display().to_string())
                })
        });
    if let Some(prefix) = wineprefix {
        let wineserver = std::iter::once(program)
            .chain(args.iter().copied().map(Path::new))
            .find(|p| p.file_name().is_some_and(|n| n == "proton"))
            .and_then(|p| p.parent())
            .map(|dir| dir.join("files/bin/wineserver"))
            .filter(|ws| ws.is_file())
            .unwrap_or_else(|| PathBuf::from("wineserver"));
        // INVARIANT: Invoke `wineserver -k9` so wedged `ntsync_schedule` Wine client threads
        // (`boxon-release.exe`, `winedevice.exe`, `xalia.exe`) receive `SIGKILL` immediately, and
        // cap the wait at 1500 ms so Stop never blocks indefinitely.
        if let Ok(mut child) = Command::new(wineserver)
            .arg("-k9")
            .env("WINEPREFIX", prefix)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            let deadline = Instant::now() + Duration::from_millis(1500);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) | Err(_) => break,
                    Ok(None) if Instant::now() >= deadline => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(25)),
                }
            }
        }
    }
}

/// One pipeline pre-compilation step executed after offline shader translation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineWarmStep {
    pub label: String,
    pub cmd: Vec<String>,
    pub env: Vec<(String, String)>,
}

/// Pre-computed warm + launch invocation plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPlan {
    /// One-time Proton prefix creation (`Preparing Wine prefix…`) that must finish before
    /// `run_cmd`: `proton runinprefix` skips `setup_prefix()`, so a prefix Proton has never
    /// initialised would fail or hang the run.
    pub prefix_bootstrap: Option<PipelineWarmStep>,
    pub warm_cmd: Option<Vec<String>>,
    pub warm_env: Vec<(String, String)>,
    pub pipeline_steps: Vec<PipelineWarmStep>,
    pub run_cmd: Vec<String>,
    pub env: Vec<(String, String)>,
}

impl LaunchPlan {
    /// Builds one-click Vulkan shader-cache warm (`vk-store` or `boxon translate` fallback) and execution commands for `exe_path`.
    pub fn build_warm_and_run_commands(
        runtime: &RuntimePaths,
        exe_path: &Path,
        shaders_dir: Option<&Path>,
        cfg: &EffectiveConfig,
    ) -> Self {
        let uses_wine = runtime.runner_bin.is_some();
        let path_for = |p: &Path| -> String {
            if uses_wine {
                to_wine_path(p)
            } else {
                p.display().to_string()
            }
        };

        let mut wine_prefix = Vec::new();
        if let Some(ref runner) = runtime.runner_bin {
            wine_prefix.push(runner.display().to_string());
            if is_proton_runner(runner) {
                wine_prefix.push("runinprefix".to_owned());
            }
        }
        wine_prefix.push(runtime.boxon_bin.display().to_string());

        let launch_mode = crate::config::normalize_launch_mode(&cfg.launch_mode);
        let is_diag = launch_mode == "diagnostic";
        let is_pw_on = launch_mode == "portwatch_rt_on";
        let is_pw_off = launch_mode == "portwatch_rt_off";
        let is_pw = is_pw_on || is_pw_off;
        // INVARIANT (#433): always pass canonical `"series-s"` or `"series-x"` to `--console` and
        // `BOXON_CONSOLE` (never `"custom"`).
        let console = if is_pw {
            "series-x"
        } else {
            crate::config::normalize_console_profile(&cfg.console_profile)
        };
        let output_res = if is_pw {
            "3840x2160"
        } else {
            cfg.output_resolution.as_str()
        };
        let fps_native = !is_pw && cfg.fps_title_native;
        let fps_limit = if is_pw { 0 } else { cfg.fps_limit };
        // INVARIANT (#217): PortWatch measures the SDR path only, so it always forces `sdr`; the
        // locked Series profiles only exist while the HDR choice is `auto`/1000/203 (see
        // `config::HdrChoice::native`), so the normalized values are what they run.
        let hdr_mode = if is_pw {
            "sdr"
        } else {
            crate::config::normalize_hdr_mode(&cfg.hdr_mode)
        };

        let mut run_cmd = Vec::new();
        #[cfg(target_os = "linux")]
        let (mon_w, mon_h) = cfg.monitor_size.unwrap_or((1920, 1080));
        #[cfg(target_os = "linux")]
        if is_pw
            && (mon_w < 3840 || mon_h < 2160)
            && find_in_path(&["gamescope"], &mut Vec::new()).is_some()
        {
            let gnome_wayland = std::env::var("XDG_CURRENT_DESKTOP")
                .is_ok_and(|v| v.to_ascii_uppercase().contains("GNOME"))
                && std::env::var_os("WAYLAND_DISPLAY").is_some();
            if gnome_wayland {
                run_cmd.extend([
                    "env".to_owned(),
                    "-u".to_owned(),
                    "WAYLAND_DISPLAY".to_owned(),
                    "SDL_VIDEO_DRIVER=x11".to_owned(),
                    "SDL_VIDEODRIVER=x11".to_owned(),
                    "gamescope".to_owned(),
                    "--backend".to_owned(),
                    "sdl".to_owned(),
                    "--display-index".to_owned(),
                    "0".to_owned(),
                ]);
            } else {
                run_cmd.push("gamescope".to_owned());
            }
            run_cmd.extend([
                "-w".to_owned(),
                "3840".to_owned(),
                "-h".to_owned(),
                "2160".to_owned(),
                "-W".to_owned(),
                mon_w.max(640).to_string(),
                "-H".to_owned(),
                mon_h.max(480).to_string(),
                "-f".to_owned(),
                "--".to_owned(),
            ]);
        } else if !is_pw && cfg.use_gamescope && find_in_path(&["gamescope"], &mut Vec::new()).is_some() {
            let (w, h) = output_res
                .split_once(['x', 'X'])
                .map(|(w, h)| (w.trim(), h.trim()))
                .filter(|(w, h)| {
                    !w.is_empty()
                        && !h.is_empty()
                        && w.chars().all(|c| c.is_ascii_digit())
                        && h.chars().all(|c| c.is_ascii_digit())
                })
                .unwrap_or(("1920", "1080"));
            let hz = if fps_native || fps_limit == 0 {
                "60".to_owned()
            } else {
                fps_limit.to_string()
            };
            run_cmd.extend([
                "gamescope".to_owned(),
                "-e".to_owned(),
                "-W".to_owned(),
                w.to_owned(),
                "-H".to_owned(),
                h.to_owned(),
                "-r".to_owned(),
                hz,
            ]);
            // #217: gamescope only offers an HDR10 (ST.2084) surface to the nested client when
            // its own HDR output is on; `auto` still lets vkback fall back to SDR when the display
            // does not take it.
            if hdr_mode != "sdr" {
                run_cmd.push("--hdr-enabled".to_owned());
            }
            if cfg.window_mode.eq_ignore_ascii_case("fullscreen") {
                run_cmd.push("-f".to_owned());
            } else if cfg.window_mode.eq_ignore_ascii_case("borderless") {
                run_cmd.push("-b".to_owned());
            }
            run_cmd.push("--".to_owned());
        }
        run_cmd.extend(wine_prefix.iter().cloned());
        run_cmd.push("run".to_owned());
        run_cmd.push(path_for(exe_path));
        run_cmd.push("--execute".to_owned());
        if !console.is_empty() {
            run_cmd.push("--console".to_owned());
            run_cmd.push(console.to_owned());
        }
        if !cfg.extra_args.is_empty() {
            run_cmd.push("--".to_owned());
            run_cmd.extend(cfg.extra_args.iter().cloned());
        }

        let fps_limit_env = if fps_native {
            "native".to_owned()
        } else {
            fps_limit.to_string()
        };
        let mut base_env = vec![
            ("BOXON_CONSOLE".to_owned(), console.to_owned()),
            ("BOXON_FPS_LIMIT".to_owned(), fps_limit_env),
        ];
        // Load explicit `BOXON_FLAGS_FILE` before resolving `BOXON_HW_RT` so flags-file overrides
        // for `BOXON_HW_RT` / `VKB_HW_RT` take effect consistently with `warm_stamp_env_overrides`
        // (#538, Rule 10). Process environment variables still win over the flags file.
        let flags_defaults: Vec<(String, String)> = find_baseline_flags_file()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|text| {
                parse_env_defaults(&text)
                    .into_iter()
                    .filter(|(k, _)| std::env::var_os(k).is_none())
                    .collect()
            })
            .unwrap_or_default();
        let proc_vkb_hw_rt = std::env::var("VKB_HW_RT").ok();
        let proc_boxon_hw_rt = std::env::var("BOXON_HW_RT").ok();
        let flag_val = |key: &str| {
            flags_defaults
                .iter()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        // INVARIANT (v0.9.0 `BOXON_HW_RT` default): always push an explicit `BOXON_HW_RT` (default
        // `"0"`, software BVH traversal; the launcher's own `BOXON_HW_RT=1` opts back in) in both the
        // run and warm env, so the shader-cache key (`translate-dir` fingerprint, `WarmStamp.hw_rt`)
        // is the one `tools/run-env.sh` and `vkback::rtas::hw_rt_enabled` derive. The title's own ray
        // tracing (`BOXON_RT`, "Ray tracing" in the UI) is a separate switch and stays on.
        base_env.push((
            "BOXON_HW_RT".to_owned(),
            hw_rt_env_value(
                proc_vkb_hw_rt.as_deref().or_else(|| flag_val("VKB_HW_RT")),
                proc_boxon_hw_rt.as_deref().or_else(|| flag_val("BOXON_HW_RT")),
            )
            .to_owned(),
        ));
        // INVARIANT (#443, #538, Rule 10): Always emit `BOXON_PROFILE_MODE` (including `"custom"`
        // when unlocked or in PortWatch mode, matching `effective_overlay_config`) so an inherited
        // parent-shell `BOXON_PROFILE_MODE=series-s|series-x` cannot override `overlay.conf` and
        // silently lock out the Dynamic Profile governor or desync PortWatch.
        base_env.push((
            "BOXON_PROFILE_MODE".to_owned(),
            if is_pw {
                "custom"
            } else {
                cfg.locked_profile().unwrap_or("custom")
            }
            .to_owned(),
        ));
        // #215: the title's 2x2 quad sample masks (a locked Series S/X profile and PortWatch
        // always have them on).
        base_env.push((
            "VKB_QUAD_SAMPLE_FADES".to_owned(),
            if is_pw || cfg.quad_sample_fades { "on" } else { "off" }.to_owned(),
        ));
        if is_pw {
            base_env.push(("BOXON_RENDER_SCALE".to_owned(), "0.67".to_owned()));
        } else {
            base_env.push((
                "BOXON_RENDER_SCALE".to_owned(),
                format!("{:.2}", cfg.render_scale),
            ));
        }
        // INVARIANT (#328, #339): PortWatch locks present-scaling to `"scale"` in
        // `config::effective_overlay_config`; never leak `VKB_UPSCALER` in PortWatch mode, since
        // `vkback` prioritizes `VKB_UPSCALER` over `overlay.conf` (Rule 10).
        if !is_pw {
            // Unified scaling filter (#339): `"scale"` leaves `VKB_UPSCALER` unset (`present_filter = scale`),
            // `"spatial"` exports `VKB_UPSCALER=spatial`, and `"blit"` exports `VKB_UPSCALER=bilinear`.
            if cfg.scaling_filter.eq_ignore_ascii_case("spatial") {
                base_env.push(("VKB_UPSCALER".to_owned(), "spatial".to_owned()));
            } else if cfg.scaling_filter.eq_ignore_ascii_case("blit") {
                base_env.push(("VKB_UPSCALER".to_owned(), "bilinear".to_owned()));
            }
        }
        if !cfg.gpu_selector.is_empty() {
            base_env.push(("BOXON_GPU".to_owned(), cfg.gpu_selector.clone()));
        }

        let mut env = base_env.clone();
        if is_pw {
            env.push(("VKB_PRESENT_MODE".to_owned(), "immediate".to_owned()));
        } else if !cfg.present_mode.is_empty() {
            env.push(("VKB_PRESENT_MODE".to_owned(), cfg.present_mode.clone()));
        }
        if !cfg.shader_overlay && !is_diag {
            env.push(("VKB_SHADER_OVERLAY".to_owned(), "0".to_owned()));
        }
        if !output_res.is_empty() {
            env.push(("BOXON_OUTPUT".to_owned(), output_res.to_owned()));
            env.push(("BOXON_DISPLAY_MODE".to_owned(), output_res.to_owned()));
        }
        // INVARIANT (#218): Always export explicit `BOXON_FRAME_INTERVAL_MS` (`"0"` for uncapped,
        // `"native"` for title-controlled `SetFrameIntervalX`, or `1000.0 / fps` in ms) so GUI
        // launches match `tools/smoke-gate.sh` identically (Rule 10) and seed frame-1 guest pacing.
        let frame_interval_env = if fps_native {
            "native".to_owned()
        } else if fps_limit == 0 {
            "0".to_owned()
        } else {
            format!("{:.3}", 1000.0 / f64::from(fps_limit))
        };
        env.push(("BOXON_FRAME_INTERVAL_MS".to_owned(), frame_interval_env));
        let log_dir = live_log_dir();
        let log_file = |name: &str| log_dir.join(name).display().to_string();
        if cfg.diagnostic_log || is_diag {
            env.push(("VKB_LIVE_LOG".to_owned(), log_file("vk.log")));
        }
        if is_diag || (is_pw && cfg.diagnostic_log) {
            env.push(("VKB_STATS".to_owned(), "1".to_owned()));
            env.push(("VKB_MARKS".to_owned(), "1".to_owned()));
            env.push(("VKB_LIVE_SHOT".to_owned(), log_file("shot")));
        }
        // INVARIANT: Always push explicit `BOXON_RT` (`"1"` or `"0"`) so `plan.env` and
        // `pipeline_steps` (`vk-store`) never depend implicitly on prior `overlay.conf` state.
        if is_pw {
            env.push((
                "BOXON_RT".to_owned(),
                if is_pw_on { "1" } else { "0" }.to_owned(),
            ));
            env.push((
                "VKB_PORTWATCH_CSV".to_owned(),
                log_file("portwatch-frametimes.csv"),
            ));
        } else {
            env.push((
                "BOXON_RT".to_owned(),
                if cfg.rt_enabled { "1" } else { "0" }.to_owned(),
            ));
        }
        // INVARIANT (#214, #457): always push an explicit `VKB_VRS_MODE`; PortWatch and the locked
        // 1:1 Series profiles force `native` (the console's own shading), while Whiskey also sets
        // `vrs_mode = "native"` explicitly and Custom may choose `off`.
        let vrs_mode = if is_pw || cfg.is_console_locked_profile() {
            "native"
        } else {
            crate::config::normalize_vrs_mode(&cfg.vrs_mode)
        };
        env.push(("VKB_VRS_MODE".to_owned(), vrs_mode.to_owned()));
        // INVARIANT (#211, #457): Always push explicit `VKB_DYNAMIC_PROFILE` (`off` | `30` | `45` | `60`);
        // PortWatch and built-in profiles (`series-s`, `series-x`, `whiskey`) force `"off"` (Rules 8 & 10).
        let dyn_prof = if is_pw || cfg.locked_profile().is_some() {
            "off"
        } else {
            crate::config::normalize_dynamic_profile(&cfg.dynamic_profile)
        };
        env.push(("VKB_DYNAMIC_PROFILE".to_owned(), dyn_prof.to_owned()));
        // INVARIANT (#222): always push explicit controller haptics, which `dualsense_output::Haptics`
        // reads once at the first rumble, so a `BOXON_DS_*` left in the user's shell cannot override
        // the launcher; the locked Series profiles carry the console default (medium, dynamic).
        env.push((
            "BOXON_DS_TRIGGER_STRENGTH".to_owned(),
            crate::config::normalize_trigger_haptics(&cfg.trigger_haptics).to_owned(),
        ));
        env.push((
            "BOXON_DS_LIGHTBAR".to_owned(),
            crate::config::normalize_controller_lightbar(&cfg.controller_lightbar).to_owned(),
        ));
        // INVARIANT (#219, #457): always push an explicit `BOXON_XDSP`; PortWatch and the locked
        // 1:1 Series profiles run the console's convolution reverb (`on`), while Whiskey (non-1:1)
        // and Custom honor `cfg.xdsp_reverb` (`bypass` when `false`).
        let xdsp = if is_pw || cfg.is_console_locked_profile() || cfg.xdsp_reverb {
            "on"
        } else {
            "bypass"
        };
        env.push(("BOXON_XDSP".to_owned(), xdsp.to_owned()));
        // INVARIANT (#274): always push an explicit `BOXON_KEY_BINDINGS` (empty = `auto` and the
        // default scancode bindings, `layout=<id>` when the layout is set) so a stale shell value
        // never changes a launcher run, and a CLI run without it presses the same keys as the
        // launcher on `auto` (Rule 10). `boxon-hle` `gameinput::bindings` reads it.
        env.push((
            "BOXON_KEY_BINDINGS".to_owned(),
            cfg.key_bindings_env.clone(),
        ));
        // INVARIANT (#515): always export explicit KB+M mouse camera & control-legend variables
        // alongside `overlay.conf` so launcher and CLI runs share identical defaults (Rule 10).
        let ms = cfg.mouse_stick.sanitized();
        env.push((
            "BOXON_MOUSE_CAMERA".to_owned(),
            if ms.enabled { "1" } else { "0" }.to_owned(),
        ));
        env.push(("BOXON_MOUSE_SENS".to_owned(), format!("{:.2}", ms.sensitivity)));
        env.push((
            "BOXON_MOUSE_ADS_SCALE".to_owned(),
            format!("{:.2}", ms.ads_sensitivity_scale),
        ));
        env.push((
            "BOXON_MOUSE_DEADZONE".to_owned(),
            format!("{:.2}", ms.deadzone_comp),
        ));
        env.push(("BOXON_MOUSE_CURVE".to_owned(), format!("{:.2}", ms.exponent)));
        env.push((
            "BOXON_MOUSE_SMOOTHING_MS".to_owned(),
            format!("{:.1}", ms.smoothing_ms),
        ));
        env.push((
            "BOXON_MOUSE_INVERT_Y".to_owned(),
            if ms.invert_y { "1" } else { "0" }.to_owned(),
        ));
        env.push((
            "BOXON_SPRINT_MODE".to_owned(),
            if ms.sprint_toggle { "toggle" } else { "hold" }.to_owned(),
        ));
        env.push((
            "BOXON_CONTROL_LEGEND".to_owned(),
            if cfg.control_legend { "1" } else { "0" }.to_owned(),
        ));
        // INVARIANT (#284): always push every controller variable (`ControllerSettings::to_env`,
        // empty / identity values for the defaults), the rumble gain and the prompt-style file, so
        // a stale shell value never changes a launcher run and a CLI run without them maps pads
        // the same way (Rule 10). `boxon-hle` `pad_map` and `dualsense_output::Haptics` read them.
        for (key, value) in &cfg.controller_env {
            env.push(((*key).to_owned(), value.clone()));
        }
        env.push((
            "BOXON_HAPTICS_GAIN_DB".to_owned(),
            crate::config::normalize_rumble_gain(cfg.rumble_gain_db).to_string(),
        ));
        env.push((
            "BOXON_PROMPT_STYLE_FILE".to_owned(),
            cfg.prompt_style_file.clone(),
        ));
        // INVARIANT (#217): always push explicit HDR settings so a launcher run never inherits a
        // stale `BOXON_HDR*` from the shell; vkback reads these first, then `overlay.conf`.
        env.push(("BOXON_HDR".to_owned(), hdr_mode.to_owned()));
        env.push((
            "BOXON_HDR_NITS".to_owned(),
            crate::config::normalize_hdr_peak_nits(cfg.hdr_peak_nits).to_string(),
        ));
        let window_mode = match cfg.window_mode.trim().to_ascii_lowercase().as_str() {
            "fullscreen" => "fullscreen",
            "windowed" => "windowed",
            _ => "borderless",
        };
        env.push(("BOXON_WINDOW_MODE".to_owned(), window_mode.to_owned()));
        if !cfg.cache_dir.is_empty() {
            env.push((
                "BOXON_CACHE_DIR".to_owned(),
                path_for(Path::new(&cfg.cache_dir)),
            ));
        }
        if !cfg.data_dir.is_empty() {
            env.push((
                "BOXON_DATA_DIR".to_owned(),
                path_for(Path::new(&cfg.data_dir)),
            ));
        }
        env.extend(wine_runtime_env(runtime));

        for (k, v) in flags_defaults {
            if !env.iter().any(|(ek, _)| ek == &k) {
                env.push((k, v));
            }
        }

        let use_vk_store = runtime.vk_store_bin.is_some();

        let (warm_cmd, warm_env) = if use_vk_store {
            let mut w_env = base_env;
            w_env.extend(auto_radv_icd_env_from_host());
            if !cfg.cache_dir.is_empty() {
                w_env.push(("BOXON_CACHE_DIR".to_owned(), cfg.cache_dir.clone()));
            }
            if !cfg.data_dir.is_empty() {
                w_env.push(("BOXON_DATA_DIR".to_owned(), cfg.data_dir.clone()));
            }
            (None, w_env)
        } else if let Some(ref host_bin) = runtime.host_boxon_bin {
            let mut w_env = base_env;
            if !cfg.cache_dir.is_empty() {
                w_env.push(("BOXON_CACHE_DIR".to_owned(), cfg.cache_dir.clone()));
            }
            if !cfg.data_dir.is_empty() {
                w_env.push(("BOXON_DATA_DIR".to_owned(), cfg.data_dir.clone()));
            }
            let w_cmd = shaders_dir.map(|sdir| {
                let mut cmd = vec![
                    host_bin.display().to_string(),
                    "translate".to_owned(),
                    sdir.display().to_string(),
                    "--cache".to_owned(),
                ];
                if !cfg.cache_dir.is_empty() {
                    cmd.push("--cache-dir".to_owned());
                    cmd.push(cfg.cache_dir.clone());
                }
                cmd
            });
            (w_cmd, w_env)
        } else {
            let w_cmd = shaders_dir.map(|sdir| {
                let mut cmd = wine_prefix.clone();
                cmd.push("translate".to_owned());
                cmd.push(path_for(sdir));
                cmd.push("--cache".to_owned());
                if !cfg.cache_dir.is_empty() {
                    cmd.push("--cache-dir".to_owned());
                    cmd.push(path_for(Path::new(&cfg.cache_dir)));
                }
                cmd
            });
            (w_cmd, env.clone())
        };

        let mut pipeline_steps = Vec::new();
        if let Some(sdir) = shaders_dir
            && let Some(ref vk_store) = runtime.vk_store_bin
        {
            let mut vk_env = Vec::new();
            if !cfg.gpu_selector.is_empty() {
                vk_env.push(("BOXON_GPU".to_owned(), cfg.gpu_selector.clone()));
            }
            // INVARIANT (#320): `vk-store` runs as a native host binary, so `BOXON_CACHE_DIR` and
            // `BOXON_DATA_DIR` must keep native host paths (never the Wine `Z:\...` paths in `env`).
            if !cfg.cache_dir.is_empty() {
                vk_env.push(("BOXON_CACHE_DIR".to_owned(), cfg.cache_dir.clone()));
            }
            if !cfg.data_dir.is_empty() {
                vk_env.push(("BOXON_DATA_DIR".to_owned(), cfg.data_dir.clone()));
            }
            // INVARIANT (#443, #538, Rule 10): Propagate `VK_DRIVER_FILES` / `VK_ICD_FILENAMES`,
            // `VKB_PIPELINE_CACHE`, and `VKB_LIVE_CACHE` into `vk-store` `pipeline_steps`
            // (`bake-compute` / `bake-pipelines`) so dual RADV+AMDVLK hosts and custom cache paths
            // bake pipelines against the exact same ICD and store/cache files as the title launch.
            for (key, val) in &env {
                let keep = key.starts_with("BOXON_")
                    || matches!(
                        key.as_str(),
                        "VKB_HW_RT"
                            | "VKB_SHADER_STORE"
                            | "VKB_LIVE_CACHE"
                            | "VKB_PIPELINE_CACHE"
                            | "VKB_TRANSLATE_DIR"
                            | "VKB_DXIL_PROBE"
                            | "VK_DRIVER_FILES"
                            | "VK_ICD_FILENAMES"
                    );
                if keep
                    && !matches!(
                        key.as_str(),
                        "BOXON_GPU" | "BOXON_CACHE_DIR" | "BOXON_DATA_DIR"
                    )
                {
                    vk_env.push((key.clone(), val.clone()));
                }
            }
            let vk_store_str = vk_store.display().to_string();
            let sdir_str = sdir.display().to_string();
            pipeline_steps.push(PipelineWarmStep {
                label: "Scanning game shaders".to_owned(),
                cmd: vec![vk_store_str.clone(), "seed-game".to_owned(), sdir_str],
                env: vk_env.clone(),
            });
            pipeline_steps.push(PipelineWarmStep {
                label: "Translating Vulkan shaders".to_owned(),
                cmd: vec![vk_store_str.clone(), "warm".to_owned()],
                env: vk_env.clone(),
            });
            pipeline_steps.push(PipelineWarmStep {
                label: "Baking Vulkan compute pipelines".to_owned(),
                cmd: vec![vk_store_str.clone(), "bake-compute".to_owned()],
                env: vk_env.clone(),
            });
            pipeline_steps.push(PipelineWarmStep {
                label: "Baking Vulkan graphics & compute pipelines".to_owned(),
                cmd: vec![vk_store_str, "bake-pipelines".to_owned()],
                env: vk_env,
            });
        }

        let prefix_bootstrap = match (&runtime.runner_bin, &runtime.compat_data_path) {
            (Some(runner), Some(compat))
                if is_proton_runner(runner) && !proton_prefix_ready(compat) =>
            {
                Some(prefix_bootstrap_step(runner, &env))
            }
            _ => None,
        };

        Self {
            prefix_bootstrap,
            warm_cmd,
            warm_env,
            pipeline_steps,
            run_cmd,
            env,
        }
    }

    /// Attaches an external Slint overlay shared-memory path (`VKB_OVERLAY_SHM`) to this plan's
    /// launch environment so `vkback` composites the Pit wall Quick Menu panel (#339, #405).
    pub fn attach_overlay_shm(&mut self, shm_path: &Path) {
        let val = shm_path.display().to_string();
        for list in [&mut self.env, &mut self.warm_env] {
            list.retain(|(k, _)| k != "VKB_OVERLAY_SHM");
            list.push(("VKB_OVERLAY_SHM".to_owned(), val.clone()));
        }
    }
}

/// Live shader/pipeline preloading progress state shared between the worker thread and UI.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct WarmProgress {
    pub active: bool,
    pub title_name: String,
    pub stage: String,
    pub files_done: usize,
    pub files_total: usize,
    pub shaders_done: usize,
    pub shaders_total: usize,
    pub current_file: String,
    pub detail: String,
    pub finished_ok: Option<bool>,
    #[serde(skip)]
    pub started_at: Option<Instant>,
    pub elapsed_secs: f32,
}

impl WarmProgress {
    /// Initializes a new active preloading progress state.
    pub fn start(title_name: impl Into<String>, stage: impl Into<String>) -> Self {
        Self {
            active: true,
            title_name: title_name.into(),
            stage: stage.into(),
            started_at: Some(Instant::now()),
            ..Self::default()
        }
    }

    /// Returns normalized completion fraction (`0.0..=1.0`), or `None` when still scanning.
    #[cfg(test)]
    pub fn fraction(&self) -> Option<f32> {
        if self.finished_ok == Some(true) {
            return Some(1.0);
        }
        if self.files_total == 1 && self.shaders_total > 0 {
            return Some((self.shaders_done as f32 / self.shaders_total as f32).clamp(0.0, 1.0));
        }
        if self.files_total > 0 {
            return Some((self.files_done as f32 / self.files_total as f32).clamp(0.0, 1.0));
        }
        None
    }

    /// Returns elapsed seconds for the active or completed preload pass.
    pub fn elapsed(&self) -> f32 {
        if self.active {
            self.started_at
                .map_or(self.elapsed_secs, |s| s.elapsed().as_secs_f32())
        } else {
            self.elapsed_secs
        }
    }

    /// Returns a serializable snapshot with `elapsed_secs` synced to the live clock.
    pub fn snapshot(&self) -> Self {
        let mut copy = self.clone();
        copy.elapsed_secs = self.elapsed();
        copy
    }
}

/// Parses one stdout/stderr line from `boxon translate`, `vk-store`, or `boxon warm` into `WarmProgress`.
pub(crate) fn parse_progress_line(line: &str, prog: &mut WarmProgress) -> bool {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix("progress ") {
        if let Some(after_files) = rest.strip_prefix("files ")
            && let Some((files_part, after_f)) = after_files.split_once(' ')
            && let Some((fd, ft)) = files_part.split_once('/')
            && let (Ok(fd), Ok(ft)) = (fd.parse::<usize>(), ft.parse::<usize>())
        {
            prog.files_done = fd;
            prog.files_total = ft;
            let after_f = after_f.trim_start();
            if let Some(after_shaders) = after_f.strip_prefix("shaders ") {
                let (shaders_part, tail) = after_shaders
                    .split_once(' ')
                    .unwrap_or((after_shaders, ""));
                if let Some((sd, st)) = shaders_part.split_once('/')
                    && let (Ok(sd), Ok(st)) = (sd.parse::<usize>(), st.parse::<usize>())
                {
                    prog.shaders_done = sd;
                    prog.shaders_total = st;
                }
                let tail = tail.trim();
                if let Some(fname) = tail.strip_prefix("file ") {
                    prog.current_file = fname.trim().to_owned();
                    prog.stage = "Preloading shaders & pipelines".to_owned();
                } else if tail == "done" {
                    prog.stage = "Finalizing shader cache".to_owned();
                }
            }
            return true;
        }
        return false;
    }
    for (prefix, stage_label) in [
        ("vk-store seed-game:", "Scanning game shaders"),
        ("vk-store warm:", "Translating Vulkan shaders"),
        ("vk-store bake-compute:", "Baking Vulkan compute pipelines"),
        (
            "vk-store bake-pipelines:",
            "Baking Vulkan graphics & compute pipelines",
        ),
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let body = rest.trim();
            if body.contains("->") {
                prog.stage = stage_label.to_owned();
                if prog.files_total > 0 {
                    prog.files_done = prog.files_total;
                    prog.shaders_done = prog.shaders_total;
                }
                if prog.detail.is_empty() {
                    prog.detail = trimmed.to_owned();
                } else if !prog.detail.contains(trimmed) {
                    prog.detail.push_str(" | ");
                    prog.detail.push_str(trimmed);
                }
                return true;
            }
            if let Some((done_s, total_s)) = body.split_once('/')
                && let (Ok(done), Ok(total)) =
                    (done_s.trim().parse::<usize>(), total_s.trim().parse::<usize>())
            {
                prog.stage = stage_label.to_owned();
                prog.files_done = done;
                prog.files_total = total;
                prog.shaders_done = done;
                prog.shaders_total = total;
                prog.current_file.clear();
                return true;
            }
            prog.stage = stage_label.to_owned();
            return true;
        }
    }
    if trimmed.starts_with("shader cache ") {
        prog.stage = "Opening shader cache".to_owned();
        return true;
    }
    if trimmed.starts_with("warm:") {
        prog.stage = "Preloading pipelines".to_owned();
        prog.detail = trimmed.to_owned();
        return true;
    }
    if trimmed.starts_with("containers ") || trimmed.starts_with("programs ") {
        let compact: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
        if prog.detail.is_empty() {
            prog.detail = compact;
        } else if !prog.detail.contains(&compact) {
            prog.detail.push_str(" | ");
            prog.detail.push_str(&compact);
        }
        return true;
    }
    false
}

/// Runs a child process in isolation; child crashes or non-zero exits surface as [`LaunchStatus::Failed`].
#[cfg(test)]
pub fn run_isolated_child(
    program: &Path,
    args: &[&str],
    env: &[(String, String)],
    cwd: Option<&Path>,
) -> LaunchStatus {
    let ctrl = LaunchController::default();
    run_isolated_child_cancellable(program, args, env, cwd, &ctrl)
}

/// Runs a child process with cancellation support via [`LaunchController`].
#[cfg(test)]
pub fn run_isolated_child_cancellable(
    program: &Path,
    args: &[&str],
    env: &[(String, String)],
    cwd: Option<&Path>,
    ctrl: &LaunchController,
) -> LaunchStatus {
    run_isolated_child_with_output(program, args, env, cwd, ctrl).0
}

/// Runs a cancellable child process and returns both its [`LaunchStatus`] and captured stdout.
#[cfg(test)]
pub fn run_isolated_child_with_output(
    program: &Path,
    args: &[&str],
    env: &[(String, String)],
    cwd: Option<&Path>,
    ctrl: &LaunchController,
) -> (LaunchStatus, String) {
    run_isolated_child_streaming(program, args, env, cwd, ctrl, |_| {})
}

/// Returns `Some(("DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1", "1"))` when neither the parent
/// process environment nor the explicit child `env` overrides it (`#508`).
#[cfg(any(windows, test))]
pub(crate) fn default_windows_vk_layer_env(
    parent_lookup: impl FnOnce(&str) -> Option<std::ffi::OsString>,
    child_env: &[(String, String)],
) -> Option<(&'static str, &'static str)> {
    const KEY: &str = crate::gpu_bench::DISABLE_AMD_SWITCHABLE_LAYER_ENV;
    // INVARIANT (#508): Propagate `DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1=1` to Windows child
    // processes (`boxon.exe`, `vk-store.exe`, etc.) only when absent from both the parent
    // environment and explicit child env (case-insensitive on Windows), preserving user overrides.
    let in_child = child_env.iter().any(|(k, _)| k.eq_ignore_ascii_case(KEY));
    if !in_child && parent_lookup(KEY).is_none() {
        Some((KEY, "1"))
    } else {
        None
    }
}

/// Runs a cancellable child process, invoking `on_line` for each stdout or stderr line as it arrives.
pub fn run_isolated_child_streaming<F>(
    program: &Path,
    args: &[&str],
    env: &[(String, String)],
    cwd: Option<&Path>,
    ctrl: &LaunchController,
    on_line: F,
) -> (LaunchStatus, String)
where
    F: FnMut(&str) + Send + 'static,
{
    if ctrl.is_stop_requested() {
        return (LaunchStatus::Stopped, String::new());
    }
    // INVARIANT (#522): Suppress Win32 console-window allocation on GUI-spawned `vk-store.exe`
    // and `boxon.exe` children; coupled with `vkback::shader::no_window_command` so nested
    // `translate-dir.exe` / `dxil-probe.exe` / `rect-gs.exe` children do not flash consoles.
    let mut cmd = Command::new(program);
    crate::desktop::apply_no_window(&mut cmd);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    if let Some((k, v)) = default_windows_vk_layer_env(|k| std::env::var_os(k), env) {
        cmd.env(k, v);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
        // SAFETY: `prctl(PR_SET_PDEATHSIG, SIGKILL)` is async-signal-safe and ensures the
        // child dies immediately if the launcher crashes or is killed unexpectedly (#339).
        #[cfg(target_os = "linux")]
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                Ok(())
            });
        }
    }
    // INVARIANT (#328, #339, #538): Always clear inherited parent-shell `VKB_UPSCALER` unless the
    // launch plan explicitly sets it, so a stale shell override never overrides `overlay.conf`
    // (`present_filter = scale`) in PortWatch or Console-default scaling modes (Rule 10).
    if !env.iter().any(|(k, _)| k == "VKB_UPSCALER") {
        cmd.env_remove("VKB_UPSCALER");
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return (
                LaunchStatus::Failed(format!("could not start {}: {e}", program.display())),
                String::new(),
            );
        }
    };
    let mut supervisor = ProcessSupervisor::attach(&child);
    let pid = child.id();
    ctrl.active_pid.store(pid, Ordering::Release);

    let cb = Arc::new(Mutex::new(on_line));
    let cb_out = Arc::clone(&cb);
    // The first fatal line either stream prints (see `detect_fatal_line`): the wait loop below
    // ends the session on it at once, so a window that will never draw is reported as a failure
    // while the process is still alive instead of staying "Running" until the user closes it.
    let fatal: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let fatal_out = Arc::clone(&fatal);
    let fatal_err = Arc::clone(&fatal);
    let note_fatal = |slot: &Mutex<Option<String>>, line: &str| {
        if let Some(reason) = detect_fatal_line(line) {
            slot.lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert(reason);
        }
    };
    let stdout_handle = child.stdout.take().map(|pipe| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let reader = BufReader::new(pipe);
            for line in reader.lines().map_while(Result::ok) {
                (cb_out.lock().unwrap_or_else(|e| e.into_inner()))(&line);
                note_fatal(&fatal_out, &line);
                buf.push_str(&line);
                buf.push('\n');
            }
            buf
        })
    });

    let stderr_handle = child.stderr.take().map(|pipe| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let reader = BufReader::new(pipe);
            for line in reader.lines().map_while(Result::ok) {
                (cb.lock().unwrap_or_else(|e| e.into_inner()))(&line);
                note_fatal(&fatal_err, &line);
                buf.push_str(&line);
                buf.push('\n');
            }
            buf
        })
    });

    let exit_status = loop {
        if ctrl.is_stop_requested() {
            ctrl.active_pid.store(0, Ordering::Release);
            supervisor.terminate(&mut child, program, args, env);
            drop(stdout_handle);
            drop(stderr_handle);
            return (LaunchStatus::Stopped, String::new());
        }
        let fatal_reason = fatal.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(reason) = fatal_reason {
            ctrl.active_pid.store(0, Ordering::Release);
            supervisor.terminate(&mut child, program, args, env);
            drop(stdout_handle);
            drop(stderr_handle);
            return (LaunchStatus::Failed(reason), String::new());
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                ctrl.active_pid.store(0, Ordering::Release);
                supervisor.disarm();
                break Some(Ok(st));
            }
            Ok(None) => {}
            Err(e) => {
                ctrl.active_pid.store(0, Ordering::Release);
                supervisor.disarm();
                break Some(Err(e));
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    };

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if ctrl.is_stop_requested() {
        return (LaunchStatus::Stopped, stdout);
    }

    let status = match exit_status {
        Some(Ok(st)) if st.success() => {
            if let Some(reason) = detect_fatal_session_output(&stdout, &stderr) {
                LaunchStatus::Failed(reason)
            } else {
                LaunchStatus::Exited(0)
            }
        }
        Some(Ok(st)) => {
            let code = st.code().unwrap_or(-1);
            let detail = extract_failure_detail(&stderr);
            if detail.is_empty() {
                LaunchStatus::Failed(format!("process exited with code {code}"))
            } else {
                LaunchStatus::Failed(format!("process exited with code {code}: {detail}"))
            }
        }
        Some(Err(e)) => LaunchStatus::Failed(format!("failed waiting for process: {e}")),
        None => LaunchStatus::Stopped,
    };
    (status, stdout)
}

/// Extracts the highest-signal single failure line from a child process's `stderr` (`#528`).
///
/// Strips ANSI CSI escapes from every line and prefers, in order from the tail:
/// 1. The last line starting with `Boxon:` or containing `fatal` / `panic` (ASCII case-insensitive).
/// 2. The last line containing `ERROR`.
/// 3. The last non-empty line.
// INVARIANT (#528): `LaunchStatus::Failed` non-zero exit details prefer the tail fatal/`ERROR`
// line (ANSI-stripped) rather than line 1 (`INFO` startup chatter) of `stderr`.
pub(crate) fn extract_failure_detail(stderr: &str) -> String {
    let mut last_fatal: Option<String> = None;
    let mut last_error: Option<String> = None;
    let mut last_non_empty: Option<String> = None;

    for raw_line in stderr.lines() {
        let clean = crate::telemetry::strip_ansi_escapes(raw_line);
        let line = clean.trim();
        if line.is_empty() {
            continue;
        }
        let low = line.to_ascii_lowercase();
        if line.starts_with("Boxon:") || low.contains("fatal") || low.contains("panic") {
            last_fatal = Some(line.to_owned());
        } else if line.contains("ERROR") {
            last_error = Some(line.to_owned());
        }
        last_non_empty = Some(line.to_owned());
    }

    last_fatal
        .or(last_error)
        .or(last_non_empty)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file in this host's per-user diagnostic directory (`live_log_dir`).
    fn live_file(name: &str) -> String {
        live_log_dir().join(name).display().to_string()
    }
    use std::sync::Arc;

    #[test]
    fn hw_rt_env_value_defaults_to_off_and_opts_in_cleanly() {
        // INVARIANT (v0.9.0 `BOXON_HW_RT` default): mirrors `vkback::rtas::hw_rt_from`.
        assert_eq!(hw_rt_env_value(None, None), "0", "default is software traversal");
        assert_eq!(hw_rt_env_value(Some(""), Some("junk")), "0");
        for on in ["1", "true", " ON "] {
            assert_eq!(hw_rt_env_value(None, Some(on)), "1");
            assert_eq!(hw_rt_env_value(Some(on), None), "1");
        }
        assert_eq!(hw_rt_env_value(Some("0"), Some("1")), "0", "an explicit off wins");
        assert_eq!(hw_rt_env_value(Some("1"), Some("off")), "0");
    }

    #[test]
    fn warm_stamp_env_overrides_tracks_hw_rt_and_flags_file_433() {
        let dir = tempfile::tempdir().unwrap();
        let flags = dir.path().join("flags.env");
        std::fs::write(
            &flags,
            "VKB_SHADER_STORE=/tmp/custom-store.sqlite\nVKB_PIPELINE_CACHE=/tmp/custom-pipes.bin\n",
        )
        .unwrap();

        let (hw_rt, env) = warm_stamp_env_overrides_from(None, Some("1"), Some(&flags));
        assert!(hw_rt);
        assert!(env.iter().any(|(k, v)| k == "BOXON_HW_RT" && v == "1"));
        assert!(
            env.iter()
                .any(|(k, v)| k == "VKB_SHADER_STORE" && v == "/tmp/custom-store.sqlite")
        );
        assert!(
            env.iter()
                .any(|(k, v)| k == "VKB_PIPELINE_CACHE" && v == "/tmp/custom-pipes.bin")
        );

        let (hw_off, env_off) = warm_stamp_env_overrides_from(Some("0"), Some("1"), None);
        assert!(!hw_off);
        assert!(env_off.iter().any(|(k, v)| k == "BOXON_HW_RT" && v == "0"));
    }

    #[test]
    fn runner_warm_command_and_child_crash_isolation() {
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("boxon.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("wine")),
            umem_so: None,
            compat_data_path: None,
            compat_client_path: None,
        };
        let cfg = EffectiveConfig::resolve(&crate::config::GlobalConfig::default(), None);
        let plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("app.exe"),
            Some(Path::new("shaders")),
            &cfg,
        );
        let warm = plan.warm_cmd.expect("warm command");
        assert!(warm.contains(&"translate".to_owned()));
        assert!(warm.contains(&"--cache".to_owned()));
        assert!(plan.run_cmd.contains(&"run".to_owned()));
        assert!(plan.run_cmd.contains(&"--execute".to_owned()));
        assert!(plan.run_cmd.contains(&"--console".to_owned()));

        #[cfg(unix)]
        let status = run_isolated_child(Path::new("sh"), &["-c", "exit 42"], &[], None);
        #[cfg(windows)]
        let status = run_isolated_child(Path::new("cmd"), &["/C", "exit 42"], &[], None);

        match status {
            LaunchStatus::Failed(msg) => assert!(msg.contains("42"), "unexpected msg: {msg}"),
            other => panic!("expected LaunchStatus::Failed, got {other:?}"),
        }
    }

    fn probe_runtime(runner: Option<PathBuf>, compat: Option<PathBuf>) -> RuntimePaths {
        RuntimePaths {
            boxon_bin: PathBuf::from("/opt/boxon/boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: runner,
            umem_so: Some(PathBuf::from("/opt/boxon/libvkback_unix.so")),
            compat_data_path: compat,
            compat_client_path: None,
        }
    }

    #[test]
    fn gpu_json_line_skips_runner_noise() {
        let out = "ProtonFixes WARN: Skipping fix execution.\nntsync: up and running.\n  {\"devices\":[{\"name\":\"A\",\"able\":true}],\"hdr10\":null}  \nwine: done\n";
        assert_eq!(
            gpu_json_line(out).as_deref(),
            Some("{\"devices\":[{\"name\":\"A\",\"able\":true}],\"hdr10\":null}")
        );
        assert_eq!(gpu_json_line("{\"other\":1}\nnoise"), None);
        assert_eq!(gpu_json_line(""), None);
    }

    /// INVARIANT (#gui-gpu-report): the probe never bootstraps a prefix and never runs without a runner.
    #[test]
    fn gpu_report_needs_a_runner_and_a_ready_proton_prefix() {
        assert_eq!(query_gpu_report(&probe_runtime(None, None)), None);
        let dir = tempfile::tempdir().unwrap();
        let proton = dir.path().join("proton");
        assert!(!proton_prefix_ready(dir.path()));
        assert_eq!(
            query_gpu_report(&probe_runtime(Some(proton), Some(dir.path().to_path_buf()))),
            None,
            "a missing prefix is not created by a health check"
        );
        assert!(wine_runtime_env(&probe_runtime(None, None)).is_empty());
    }

    /// INVARIANT (#gui-gpu-report): the report is read from the runner's stdout (`runinprefix <exe>
    /// config --gpu-json`) with the launch plan's environment, whatever the runner prints around it.
    #[cfg(unix)]
    #[test]
    fn gpu_report_runs_the_windows_build_under_the_runner_with_the_launch_env() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let compat = dir.path().join("compat");
        std::fs::create_dir_all(compat.join("pfx")).unwrap();
        std::fs::write(compat.join("pfx/system.reg"), "").unwrap();
        let proton = dir.path().join("proton");
        std::fs::write(
            &proton,
            "#!/bin/sh\n[ \"$1\" = runinprefix ] && [ \"$3\" = config ] && [ \"$4\" = --gpu-json ] || exit 3\n\
             echo \"notice $STEAM_COMPAT_DATA_PATH\" >&2\n\
             echo \"{\\\"devices\\\":[{\\\"name\\\":\\\"$BOXON_UMEM_SO\\\",\\\"able\\\":true}]}\"\n",
        )
        .unwrap();
        std::fs::set_permissions(&proton, std::fs::Permissions::from_mode(0o755)).unwrap();
        let rt = probe_runtime(Some(proton), Some(compat));
        let report = query_gpu_report(&rt).expect("report");
        assert_eq!(
            report,
            "{\"devices\":[{\"name\":\"/opt/boxon/libvkback_unix.so\",\"able\":true}]}"
        );
    }

    #[test]
    fn proton_launch_plan_auto_configures_runinprefix_env_and_wine_paths() {
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/home/user/.cache/boxon-vulkan/bin/boxon.exe"),
            host_boxon_bin: Some(PathBuf::from("/usr/local/bin/boxon")),
            vk_store_bin: Some(PathBuf::from("/home/user/.cache/boxon-vulkan/bin/vk-store")),
            runner_bin: Some(PathBuf::from(
                "/home/user/.local/share/boxon-proton/proton-custom/proton",
            )),
            umem_so: Some(PathBuf::from(
                "/home/user/.cache/boxon-vulkan/bin/libvkback_unix.so",
            )),
            compat_data_path: Some(PathBuf::from(
                "/home/user/.local/share/boxon-proton-custom",
            )),
            compat_client_path: Some(PathBuf::from("/home/user/.local/share/boxon-proton")),
        };
        let global = crate::config::GlobalConfig {
            console_profile: "series-x".to_owned(),
            cache_dir: "/home/user/.cache/boxon".to_owned(),
            data_dir: "/home/user/.local/share/boxon/saves".to_owned(),
            ..Default::default()
        };
        let cfg = EffectiveConfig::resolve(&global, None);

        let plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            Some(Path::new("/path/to/shaders")),
            &cfg,
        );

        assert_eq!(
            plan.run_cmd,
            vec![
                "/home/user/.local/share/boxon-proton/proton-custom/proton",
                "runinprefix",
                "/home/user/.cache/boxon-vulkan/bin/boxon.exe",
                "run",
                "Z:\\path\\to\\game.exe",
                "--execute",
                "--console",
                "series-x",
            ]
        );
        assert_eq!(plan.warm_cmd, None);
        // The prefix does not exist yet: Proton must create it once before `runinprefix`.
        let boot = plan.prefix_bootstrap.as_ref().expect("fresh prefix is bootstrapped");
        assert_eq!(
            boot.cmd,
            vec![
                "/home/user/.local/share/boxon-proton/proton-custom/proton",
                "waitforexitandrun",
                "wineboot",
                "-u",
            ]
        );
        assert_eq!(boot.label, "Preparing Wine prefix\u{2026}");
        assert!(boot.env.iter().any(|(k, _)| k == "STEAM_COMPAT_DATA_PATH"));
        // Boxon presents through X11: Proton is steered off its Wayland driver.
        assert_eq!(env_of(&plan, "PROTON_ENABLE_WAYLAND").as_deref(), Some("0"));
        assert_eq!(env_of(&plan, "PROTON_USE_WINEWAYLAND").as_deref(), Some("0"));
        assert_eq!(plan.pipeline_steps.len(), 4);
        assert_eq!(
            plan.pipeline_steps[0].cmd,
            vec![
                "/home/user/.cache/boxon-vulkan/bin/vk-store",
                "seed-game",
                "/path/to/shaders",
            ]
        );
        assert_eq!(
            plan.pipeline_steps[1].cmd,
            vec!["/home/user/.cache/boxon-vulkan/bin/vk-store", "warm"]
        );
        assert_eq!(
            plan.pipeline_steps[2].cmd,
            vec![
                "/home/user/.cache/boxon-vulkan/bin/vk-store",
                "bake-compute"
            ]
        );
        assert_eq!(
            plan.pipeline_steps[3].cmd,
            vec![
                "/home/user/.cache/boxon-vulkan/bin/vk-store",
                "bake-pipelines"
            ]
        );

        let env_get = |list: &[(String, String)], key: &str| -> Option<String> {
            list.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
        };
        assert_eq!(
            env_get(&plan.env, "STEAM_COMPAT_DATA_PATH").as_deref(),
            Some("/home/user/.local/share/boxon-proton-custom")
        );
        assert_eq!(
            env_get(&plan.env, "STEAM_COMPAT_CLIENT_INSTALL_PATH").as_deref(),
            Some("/home/user/.local/share/boxon-proton")
        );
        assert_eq!(env_get(&plan.env, "SteamAppId").as_deref(), Some("0"));
        assert_eq!(
            env_get(&plan.env, "BOXON_UMEM_SO").as_deref(),
            Some("/home/user/.cache/boxon-vulkan/bin/libvkback_unix.so")
        );
        assert_eq!(
            env_get(&plan.env, "BOXON_CACHE_DIR").as_deref(),
            Some("Z:\\home\\user\\.cache\\boxon")
        );
        assert_eq!(
            env_get(&plan.env, "BOXON_DATA_DIR").as_deref(),
            Some("Z:\\home\\user\\.local\\share\\boxon\\saves")
        );
        assert_eq!(
            env_get(&plan.warm_env, "BOXON_CACHE_DIR").as_deref(),
            Some("/home/user/.cache/boxon")
        );
        assert_eq!(
            env_get(&plan.warm_env, "BOXON_DATA_DIR").as_deref(),
            Some("/home/user/.local/share/boxon/saves")
        );
        assert!(env_get(&plan.warm_env, "STEAM_COMPAT_DATA_PATH").is_none());
        if std::env::var_os("BOXON_VKBACK").is_none() {
            assert_eq!(env_get(&plan.env, "BOXON_VKBACK").as_deref(), Some("2"));
        }
        if std::env::var_os("WINEDLLOVERRIDES").is_none() {
            assert!(env_get(&plan.env, "WINEDLLOVERRIDES").is_none());
        }
        let legacy_vkd3d_cache = concat!("VKD3D_", "SHADER_CACHE_PATH");
        assert!(env_get(&plan.env, legacy_vkd3d_cache).is_none());
        if std::env::var_os("PROTON_NO_PROTONFIXES").is_none() {
            assert_eq!(
                env_get(&plan.env, "PROTON_NO_PROTONFIXES").as_deref(),
                Some("1")
            );
        }
        if std::env::var_os("PROTONFIXES_DISABLE").is_none() {
            assert_eq!(
                env_get(&plan.env, "PROTONFIXES_DISABLE").as_deref(),
                Some("1")
            );
        }
        if std::env::var_os("PROTON_FSR4_UPGRADE").is_none() {
            assert_eq!(
                env_get(&plan.env, "PROTON_FSR4_UPGRADE").as_deref(),
                Some("0")
            );
        }
        if std::env::var_os("WINE_UPSCALER_REPLACE").is_none() {
            assert_eq!(
                env_get(&plan.env, "WINE_UPSCALER_REPLACE").as_deref(),
                Some("0")
            );
        }

        let ov_global = crate::config::GlobalConfig {
            present_mode: "mailbox".to_owned(),
            shader_overlay: false,
            output_resolution: "2560x1440".to_owned(),
            diagnostic_log: true,
            use_gamescope: false,
            window_mode: "fullscreen".to_owned(),
            ..global.clone()
        };
        let ov_cfg = EffectiveConfig::resolve(&ov_global, None);
        let ov_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &ov_cfg,
        );
        assert_eq!(
            env_get(&ov_plan.env, "VKB_PRESENT_MODE").as_deref(),
            Some("mailbox")
        );
        assert_eq!(
            env_get(&ov_plan.env, "VKB_SHADER_OVERLAY").as_deref(),
            Some("0")
        );
        assert_eq!(
            env_get(&ov_plan.env, "BOXON_OUTPUT").as_deref(),
            Some("2560x1440")
        );
        assert_eq!(
            env_get(&ov_plan.env, "VKB_LIVE_LOG").as_deref(),
            Some(live_file("vk.log").as_str())
        );
        assert_eq!(
            env_get(&ov_plan.env, "BOXON_WINDOW_MODE").as_deref(),
            Some("fullscreen")
        );
        assert_eq!(env_get(&ov_plan.env, "BOXON_RENDER_SCALE").as_deref(), Some("0.67"));
        assert!(env_get(&ov_plan.env, "BOXON_UPSCALER").is_none());
        assert!(env_get(&ov_plan.env, "BOXON_BACKEND").is_none());
        assert!(env_get(&ov_plan.env, "BOXON_PROGRESS").is_none());

        // A brand-new profile launches the safe Series S at 0.67x, not Series X at "Max".
        let fresh = EffectiveConfig::resolve(&crate::config::GlobalConfig::default(), None);
        let fresh_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &fresh,
        );
        assert_eq!(env_get(&fresh_plan.env, "BOXON_CONSOLE").as_deref(), Some("series-s"));
        assert_eq!(env_get(&fresh_plan.env, "BOXON_RENDER_SCALE").as_deref(), Some("0.67"));

        let mut shm_plan = fresh_plan.clone();
        shm_plan.attach_overlay_shm(Path::new("/run/user/1000/boxon/overlay.shm"));
        assert_eq!(
            env_get(&shm_plan.env, "VKB_OVERLAY_SHM").as_deref(),
            Some("/run/user/1000/boxon/overlay.shm")
        );
        assert_eq!(
            env_get(&shm_plan.warm_env, "VKB_OVERLAY_SHM").as_deref(),
            Some("/run/user/1000/boxon/overlay.shm")
        );

        let diag_global = crate::config::GlobalConfig {
            launch_mode: "diagnostic".to_owned(),
            shader_overlay: false,
            ..global.clone()
        };
        let diag_cfg = EffectiveConfig::resolve(&diag_global, None);
        let diag_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &diag_cfg,
        );
        assert_eq!(
            env_get(&diag_plan.env, "VKB_LIVE_LOG").as_deref(),
            Some(live_file("vk.log").as_str())
        );
        assert_eq!(env_get(&diag_plan.env, "VKB_STATS").as_deref(), Some("1"));
        assert_eq!(env_get(&diag_plan.env, "VKB_MARKS").as_deref(), Some("1"));
        assert_eq!(
            env_get(&diag_plan.env, "VKB_LIVE_SHOT").as_deref(),
            Some(live_file("shot").as_str())
        );
        assert!(env_get(&diag_plan.env, "VKB_SHADER_OVERLAY").is_none());

        let pw_global = crate::config::GlobalConfig {
            launch_mode: "portwatch_rt_on".to_owned(),
            console_profile: "series-s".to_owned(),
            output_resolution: "1280x720".to_owned(),
            ..global.clone()
        };
        let pw_cfg = EffectiveConfig::resolve(&pw_global, None);
        let pw_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &pw_cfg,
        );
        assert!(pw_plan.run_cmd.windows(2).any(|w| w == ["--console", "series-x"]));
        assert_eq!(
            env_get(&pw_plan.env, "BOXON_OUTPUT").as_deref(),
            Some("3840x2160")
        );
        assert_eq!(
            env_get(&pw_plan.env, "BOXON_RENDER_SCALE").as_deref(),
            Some("0.67")
        );
        assert_eq!(env_get(&pw_plan.env, "BOXON_RT").as_deref(), Some("1"));
        assert_eq!(env_get(&pw_plan.env, "VKB_VRS_MODE").as_deref(), Some("native"));
        assert_eq!(env_get(&pw_plan.env, "BOXON_HDR").as_deref(), Some("sdr"));
        // Rule 10 (#217): the CLI harness (tools/run-env.sh: smoke-gate, playtest) exports the same
        // HDR settings as a PortWatch launch, so it never falls back to vkback's `auto`.
        let run_env = include_str!("../../../tools/run-env.sh");
        for k in ["BOXON_HDR", "BOXON_HDR_NITS"] {
            let v = env_get(&pw_plan.env, k).unwrap();
            assert!(
                run_env.contains(&format!("export {k}=\"{v}\"\n")),
                "tools/run-env.sh must export {k}=\"{v}\" (PortWatch)"
            );
        }
        assert_eq!(env_get(&pw_plan.env, "BOXON_FPS_LIMIT").as_deref(), Some("0"));
        assert_eq!(
            env_get(&pw_plan.env, "BOXON_FRAME_INTERVAL_MS").as_deref(),
            Some("0")
        );
        assert!(env_get(&pw_plan.env, "BOXON_UPSCALER").is_none());
        assert!(env_get(&pw_plan.env, "VKB_LIVE_LOG").is_none());
        assert!(env_get(&pw_plan.env, "VKB_STATS").is_none());
        assert!(env_get(&pw_plan.env, "VKB_MARKS").is_none());
        assert!(env_get(&pw_plan.env, "VKB_LIVE_SHOT").is_none());
        assert_eq!(
            env_get(&pw_plan.env, "VKB_PORTWATCH_CSV").as_deref(),
            Some(live_file("portwatch-frametimes.csv").as_str())
        );

        let pw_diag_global = crate::config::GlobalConfig {
            launch_mode: "portwatch_rt_off".to_owned(),
            scaling_filter: "spatial".to_owned(),
            diagnostic_log: true,
            use_gamescope: true,
            ..global
        };
        let mut pw_diag_cfg = EffectiveConfig::resolve(&pw_diag_global, None);
        pw_diag_cfg.monitor_size = Some((3840, 2160));
        let pw_diag_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &pw_diag_cfg,
        );
        assert!(env_get(&pw_diag_plan.env, "BOXON_UPSCALER").is_none());
        assert!(env_get(&pw_diag_plan.env, "VKB_UPSCALER").is_none());
        assert_eq!(
            env_get(&pw_diag_plan.env, "BOXON_RENDER_SCALE").as_deref(),
            Some("0.67")
        );
        assert_eq!(env_get(&pw_diag_plan.env, "BOXON_RT").as_deref(), Some("0"));
        assert_eq!(
            env_get(&pw_diag_plan.env, "VKB_LIVE_LOG").as_deref(),
            Some(live_file("vk.log").as_str())
        );
        assert_eq!(
            env_get(&pw_diag_plan.env, "VKB_STATS").as_deref(),
            Some("1")
        );
        assert_eq!(
            env_get(&pw_diag_plan.env, "VKB_MARKS").as_deref(),
            Some("1")
        );
        assert_eq!(
            env_get(&pw_diag_plan.env, "VKB_LIVE_SHOT").as_deref(),
            Some(live_file("shot").as_str())
        );
        assert!(!pw_diag_plan.run_cmd.iter().any(|a| a == "gamescope"));

        assert_eq!(env_get(&ov_plan.env, "BOXON_RT").as_deref(), Some("1"));
        let rt_off_global = crate::config::GlobalConfig {
            rt_enabled: false,
            ..ov_global
        };
        let rt_off_cfg = EffectiveConfig::resolve(&rt_off_global, None);
        let rt_off_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &rt_off_cfg,
        );
        assert_eq!(env_get(&rt_off_plan.env, "BOXON_RT").as_deref(), Some("0"));
        // INVARIANT (v0.9.0 `BOXON_HW_RT` default): hardware RT is opt-in, title RT is not. Both the
        // run env and the warm env carry the same explicit value (`"0"` unless the launcher itself
        // was started with `BOXON_HW_RT=1`), whatever the title-RT switch says.
        let hw_expected = hw_rt_env_value(
            std::env::var("VKB_HW_RT").ok().as_deref(),
            std::env::var("BOXON_HW_RT").ok().as_deref(),
        );
        for plan in [&pw_plan, &rt_off_plan, &ov_plan] {
            assert_eq!(env_get(&plan.env, "BOXON_HW_RT").as_deref(), Some(hw_expected));
            assert_eq!(env_get(&plan.warm_env, "BOXON_HW_RT").as_deref(), Some(hw_expected));
        }
        // VRS (#214): Custom chooses; the explicit env is always pushed.
        assert_eq!(env_get(&rt_off_plan.env, "VKB_VRS_MODE").as_deref(), Some("native"));
        let vrs_off_cfg = EffectiveConfig::resolve(&crate::config::GlobalConfig { vrs_mode: "off".to_owned(), ..rt_off_global.clone() }, None);
        let vrs_off_plan = LaunchPlan::build_warm_and_run_commands(&rt, Path::new("/path/to/game.exe"), None, &vrs_off_cfg);
        assert_eq!(env_get(&vrs_off_plan.env, "VKB_VRS_MODE").as_deref(), Some("off"));
        // HDR (#217): defaults (and the locked Series profiles) run auto/1000; Custom passes its own
        // normalized values; PortWatch is forced to SDR (asserted above). SDR white is fixed (no
        // `BOXON_HDR_PAPER_WHITE` is exported by the launcher or the CLI harness).
        assert!(env_get(&pw_plan.env, "BOXON_HDR_PAPER_WHITE").is_none());
        assert!(!include_str!("../../../tools/run-env.sh").contains("BOXON_HDR_PAPER_WHITE"));
        for plan in [&rt_off_plan, &ov_plan] {
            assert_eq!(env_get(&plan.env, "BOXON_HDR").as_deref(), Some("auto"));
            assert_eq!(
                env_get(&plan.env, "BOXON_HDR_NITS").as_deref(),
                Some("1000")
            );
            assert!(env_get(&plan.env, "BOXON_HDR_PAPER_WHITE").is_none());
        }
        let hdr_custom_cfg = EffectiveConfig::resolve(
            &crate::config::GlobalConfig {
                hdr_mode: "HDR10".to_owned(),
                hdr_peak_nits: 1449,
                ..rt_off_global.clone()
            },
            None,
        );
        assert!(hdr_custom_cfg.locked_profile().is_none());
        let hdr_custom_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &hdr_custom_cfg,
        );
        assert_eq!(
            env_get(&hdr_custom_plan.env, "BOXON_HDR").as_deref(),
            Some("hdr10")
        );
        assert_eq!(
            env_get(&hdr_custom_plan.env, "BOXON_HDR_NITS").as_deref(),
            Some("1400")
        );
        assert!(env_get(&hdr_custom_plan.env, "BOXON_HDR_PAPER_WHITE").is_none());

        let manual_scale_global = crate::config::GlobalConfig {
            scaling_filter: "scale".to_owned(),
            render_scale: 0.75,
            output_resolution: "1920x1080".to_owned(),
            window_mode: "fullscreen".to_owned(),
            rt_enabled: false,
            ..rt_off_global
        };
        let manual_scale_cfg = EffectiveConfig::resolve(&manual_scale_global, None);
        let manual_scale_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &manual_scale_cfg,
        );
        assert_eq!(
            env_get(&manual_scale_plan.env, "BOXON_RENDER_SCALE").as_deref(),
            Some("0.75")
        );
        assert_eq!(
            env_get(&manual_scale_plan.env, "BOXON_OUTPUT").as_deref(),
            Some("1920x1080")
        );
        assert_eq!(
            env_get(&manual_scale_plan.env, "BOXON_DISPLAY_MODE").as_deref(),
            Some("1920x1080")
        );
        assert_eq!(
            env_get(&manual_scale_plan.env, "BOXON_WINDOW_MODE").as_deref(),
            Some("fullscreen")
        );
        assert_eq!(
            env_get(&manual_scale_plan.env, "BOXON_RT").as_deref(),
            Some("0")
        );

        let uncapped_global = crate::config::GlobalConfig {
            fps_limit: 0,
            fps_title_native: false,
            ..Default::default()
        };
        let uncapped_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &EffectiveConfig::resolve(&uncapped_global, None),
        );
        assert_eq!(
            env_get(&uncapped_plan.env, "BOXON_FPS_LIMIT").as_deref(),
            Some("0")
        );
        assert_eq!(
            env_get(&uncapped_plan.env, "BOXON_FRAME_INTERVAL_MS").as_deref(),
            Some("0")
        );

        let native_global = crate::config::GlobalConfig {
            fps_limit: 60,
            fps_title_native: true,
            ..Default::default()
        };
        let native_plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &EffectiveConfig::resolve(&native_global, None),
        );
        assert_eq!(
            env_get(&native_plan.env, "BOXON_FPS_LIMIT").as_deref(),
            Some("native")
        );
        assert_eq!(
            env_get(&native_plan.env, "BOXON_FRAME_INTERVAL_MS").as_deref(),
            Some("native")
        );
    }

    #[test]
    fn wine_path_and_windows_exe_filter() {
        assert_eq!(
            to_wine_path(Path::new("/home/user/game.exe")),
            "Z:\\home\\user\\game.exe"
        );
        assert_eq!(
            to_wine_path(Path::new("Z:\\already\\win.exe")),
            "Z:\\already\\win.exe"
        );
        assert_eq!(to_wine_path(Path::new("app.exe")), "app.exe");

        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::write(bin_dir.join("boxon"), b"elf").unwrap();
        let mut searched = Vec::new();
        assert_eq!(
            find_boxon_in_dirs(
                &[bin_dir],
                &["boxon.exe", "boxon-release.exe", "boxon-diag.exe"],
                &mut searched,
            ),
            None
        );
    }

    #[test]
    fn missing_runtime_surfaces_actionable_error() {
        let bogus_boxon = PathBuf::from("/nonexistent-boxon-dir-check/missing_boxon");
        let err = RuntimeProbe::find_runtime(Some(&bogus_boxon), None)
            .expect_err("expected missing runtime error");
        let msg = err.to_string();
        assert!(
            msg.contains("Missing") && msg.contains("Settings"),
            "error must be actionable, got: {msg}"
        );

        #[cfg(not(windows))]
        {
            let tmp = tempfile::tempdir().unwrap();
            let fake_exe = tmp.path().join("boxon-release.exe");
            std::fs::write(&fake_exe, b"MZ").unwrap();
            let bogus_wine = PathBuf::from("/nonexistent-wine-dir-check/proton");
            let werr = RuntimeProbe::find_runtime(Some(&fake_exe), Some(&bogus_wine))
                .expect_err("expected missing Wine/Proton error");
            let wmsg = werr.to_string();
            assert!(
                wmsg.contains("Wine/Proton") && wmsg.contains("Settings"),
                "Wine/Proton error must be actionable, got: {wmsg}"
            );
        }
    }

    #[test]
    fn sibling_boxon_and_steam_proton_discovery() {
        let tmp = tempfile::tempdir().unwrap();
        let app_dir = tmp.path().join("bin");
        std::fs::create_dir_all(&app_dir).unwrap();
        let boxon_bin = app_dir.join("boxon");
        std::fs::write(&boxon_bin, b"stub").unwrap();

        let mut searched = Vec::new();
        let found = find_boxon_in_dirs(
            std::slice::from_ref(&app_dir),
            &["boxon.exe", "boxon"],
            &mut searched,
        )
        .expect("sibling boxon should resolve");
        assert_eq!(found, boxon_bin);

        let steam_common = tmp.path().join("steamapps/common");
        let old_p = steam_common.join("Proton 8.0");
        let new_p = steam_common.join("Proton 9.0");
        std::fs::create_dir_all(&old_p).unwrap();
        std::fs::create_dir_all(&new_p).unwrap();
        std::fs::write(old_p.join("proton"), b"#!/bin/sh").unwrap();
        std::fs::write(new_p.join("proton"), b"#!/bin/sh").unwrap();

        let mut p_searched = Vec::new();
        let proton = find_proton_under_roots(&[steam_common], &mut p_searched)
            .expect("Steam Proton should be found");
        assert_eq!(proton, new_p.join("proton"));
    }

    #[test]
    fn cancellable_child_can_be_stopped() {
        let ctrl = Arc::new(LaunchController::default());
        let stopper = Arc::clone(&ctrl);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            stopper.request_stop();
        });
        #[cfg(unix)]
        let st = run_isolated_child_cancellable(Path::new("sleep"), &["5"], &[], None, &ctrl);
        #[cfg(windows)]
        let st = run_isolated_child_cancellable(
            Path::new("cmd"),
            &["/C", "ping -n 6 127.0.0.1 >nul"],
            &[],
            None,
            &ctrl,
        );
        assert_eq!(st, LaunchStatus::Stopped);
        assert!(!LaunchStatus::Stopped.is_active());
    }

    #[test]
    fn parse_progress_line_and_fraction_behave_as_expected() {
        let mut p = WarmProgress::start("TestGame", "Scanning...");
        assert_eq!(p.fraction(), None);

        assert!(parse_progress_line("shader cache /tmp/cache (key 1)", &mut p));
        assert_eq!(p.stage, "Opening shader cache");

        assert!(parse_progress_line(
            "progress files 2/4 shaders 128/256 file common_shaders.pak",
            &mut p
        ));
        assert_eq!(p.files_done, 2);
        assert_eq!(p.files_total, 4);
        assert_eq!(p.shaders_done, 128);
        assert_eq!(p.shaders_total, 256);
        assert_eq!(p.current_file, "common_shaders.pak");
        assert_eq!(p.stage, "Preloading shaders & pipelines");
        assert_eq!(p.fraction(), Some(0.5));

        p.files_total = 1;
        p.files_done = 0;
        p.shaders_done = 64;
        p.shaders_total = 256;
        assert_eq!(p.fraction(), Some(0.25));

        assert!(parse_progress_line("containers   10 (2 duplicates skipped)", &mut p));
        assert!(parse_progress_line("programs     90 translated of 100", &mut p));
        assert!(p.detail.contains("containers 10"));
        assert!(p.detail.contains("programs 90"));

        assert!(parse_progress_line(
            "progress files 4/4 shaders 90/100 done",
            &mut p
        ));
        assert_eq!(p.stage, "Finalizing shader cache");

        assert!(parse_progress_line("vk-store seed-game: 1/2", &mut p));
        assert_eq!(p.stage, "Scanning game shaders");
        assert_eq!(p.files_done, 1);
        assert_eq!(p.files_total, 2);

        assert!(parse_progress_line("vk-store warm: 50/100", &mut p));
        assert_eq!(p.stage, "Translating Vulkan shaders");
        assert_eq!(p.files_done, 50);
        assert_eq!(p.files_total, 100);

        assert!(parse_progress_line("vk-store bake-compute: 250/1000", &mut p));
        assert_eq!(p.stage, "Baking Vulkan compute pipelines");
        assert_eq!(p.files_done, 250);
        assert_eq!(p.files_total, 1000);
        assert_eq!(p.fraction(), Some(0.25));

        assert!(parse_progress_line("vk-store bake-pipelines: 500/1000", &mut p));
        assert_eq!(p.stage, "Baking Vulkan graphics & compute pipelines");
        assert_eq!(p.fraction(), Some(0.5));

        assert!(parse_progress_line(
            "vk-store bake-pipelines: 1000 recorded pipelines -> 800 graphics + 200 compute compiled, 0 untranslated, 0 failed; cache /tmp/pcache: 1.0 -> 5.0 MB in 2.0 s",
            &mut p
        ));
        assert_eq!(p.files_done, 1000);
        assert_eq!(p.files_total, 1000);
        assert!(p.detail.contains("800 graphics + 200 compute compiled"));

        p.finished_ok = Some(true);
        assert_eq!(p.fraction(), Some(1.0));
        assert!(!parse_progress_line("unrelated log output", &mut p));
    }

    #[test]
    fn streaming_child_emits_lines_in_order() {
        let ctrl = LaunchController::default();
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&lines);

        #[cfg(unix)]
        let (st, stdout) = run_isolated_child_streaming(
            Path::new("sh"),
            &["-c", "printf 'first\\nsecond\\n'; printf 'err_line\\n' >&2"],
            &[],
            None,
            &ctrl,
            move |line| {
                sink.lock().unwrap().push(line.to_owned());
            },
        );
        #[cfg(windows)]
        let (st, stdout) = run_isolated_child_streaming(
            Path::new("cmd"),
            &["/C", "echo first& echo second& echo err_line 1>&2"],
            &[],
            None,
            &ctrl,
            move |line| {
                sink.lock().unwrap().push(line.trim().to_owned());
            },
        );

        assert_eq!(st, LaunchStatus::Exited(0));
        let recorded = lines.lock().unwrap();
        assert!(recorded.contains(&"first".to_owned()));
        assert!(recorded.contains(&"second".to_owned()));
        assert!(recorded.contains(&"err_line".to_owned()));
        assert!(stdout.contains("first") && stdout.contains("second"));
    }

    #[test]
    fn baseline_flags_parse_and_do_not_clobber_gui_env() {
        let parsed = parse_env_defaults(
            r#"
# comment
export BOXON_OUTPUT=1920x1080
export BOXON_AMBIENT_SPECULAR="0.5,0.6"
BOXON_THIN='1'
INVALID_LINE
"#,
        );
        assert_eq!(
            parsed,
            vec![
                ("BOXON_OUTPUT".to_owned(), "1920x1080".to_owned()),
                ("BOXON_AMBIENT_SPECULAR".to_owned(), "0.5,0.6".to_owned()),
                ("BOXON_THIN".to_owned(), "1".to_owned()),
            ]
        );

        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/home/user/.cache/boxon-vulkan/bin/boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("proton")),
            umem_so: None,
            compat_data_path: Some(PathBuf::from("/tmp/compat-data")),
            compat_client_path: None,
        };
        let global = crate::config::GlobalConfig {
            output_resolution: "2560x1440".to_owned(),
            fps_limit: 60,
            ..Default::default()
        };
        let cfg = EffectiveConfig::resolve(&global, None);
        let plan = LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &cfg);

        let env_get = |key: &str| -> Option<String> {
            plan.env
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
        };
        assert_eq!(env_get("BOXON_OUTPUT").as_deref(), Some("2560x1440"));
        assert_eq!(
            env_get("BOXON_FRAME_INTERVAL_MS").as_deref(),
            Some("16.667")
        );
        let legacy_vkd3d_cache = concat!("VKD3D_", "SHADER_CACHE_PATH");
        assert_eq!(env_get(legacy_vkd3d_cache), None);
        assert_eq!(env_get("WINEDLLOVERRIDES"), None);
        if std::env::var_os("PROTON_NO_PROTONFIXES").is_none() {
            assert_eq!(env_get("PROTON_NO_PROTONFIXES").as_deref(), Some("1"));
        }
        if std::env::var_os("PROTONFIXES_DISABLE").is_none() {
            assert_eq!(env_get("PROTONFIXES_DISABLE").as_deref(), Some("1"));
        }
        if std::env::var_os("PROTON_FSR4_UPGRADE").is_none() {
            assert_eq!(env_get("PROTON_FSR4_UPGRADE").as_deref(), Some("0"));
        }
        if std::env::var_os("WINE_UPSCALER_REPLACE").is_none() {
            assert_eq!(env_get("WINE_UPSCALER_REPLACE").as_deref(), Some("0"));
        }
        if find_baseline_flags_file().is_some() {
            assert_eq!(env_get("BOXON_OUTPUT").as_deref(), Some("2560x1440"));
        } else {
            assert_eq!(env_get("BOXON_VRAM_TILES_MB"), None);
            assert_eq!(env_get("BOXON_AMBIENT_SPECULAR"), None);
        }
    }

    /// #274: the launcher always exports `BOXON_KEY_BINDINGS`; empty for the defaults (what a CLI
    /// run without it uses, Rule 10), the saved scancodes otherwise.
    #[test]
    fn key_bindings_env_is_always_exported() {
        use boxon_core::key_bindings::{Action, Bindings, KeyEntry, sc};
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/home/user/.cache/boxon-vulkan/bin/boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("proton")),
            umem_so: None,
            compat_data_path: Some(PathBuf::from("/tmp/compat-data")),
            compat_client_path: None,
        };
        let env_of = |global: &crate::config::GlobalConfig| -> Option<String> {
            let cfg = EffectiveConfig::resolve(global, None);
            let plan =
                LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &cfg);
            plan.env
                .iter()
                .find(|(k, _)| k == "BOXON_KEY_BINDINGS")
                .map(|(_, v)| v.clone())
        };
        assert_eq!(
            env_of(&crate::config::GlobalConfig::default()).as_deref(),
            Some("")
        );

        let mut global = crate::config::GlobalConfig {
            key_layout: "azerty".to_owned(),
            ..Default::default()
        };
        global
            .key_bindings
            .insert("a".to_owned(), vec![KeyEntry::Scancode(sc::SPACE)]);
        // A legacy label-based entry resolves through the layout on its way out too.
        global
            .key_bindings
            .insert("x".to_owned(), vec![KeyEntry::Legacy("M".to_owned())]);
        let value = env_of(&global).unwrap();
        // On AZERTY the key labelled M is the one right of L (QWERTY `;`), not QWERTY's M;
        // the explicit layout is forwarded so the runtime builds the same defaults.
        assert_eq!(value, "layout=azerty;a=39;x=27");
        let runtime = Bindings::from_env_spec(&value, || None);
        assert!(runtime.notes.is_empty());
        assert_eq!(
            runtime.bindings.layout(),
            boxon_core::key_bindings::Layout::Azerty
        );
        assert_eq!(runtime.bindings.keys(Action::A), &[sc::SPACE]);
        assert_eq!(runtime.bindings.keys(Action::X), &[0x27]);

        // `auto` with a rebind exports no layout, like a CLI run without the variable.
        global.key_layout = "auto".to_owned();
        assert_eq!(env_of(&global).as_deref(), Some("a=39;x=32"));
    }

    /// #284: every controller variable is always exported (identity values by default), and a
    /// remap saved in the launcher reaches the HLE's mapper unchanged: config -> launch env ->
    /// `ControllerSettings::from_vars` (what `pad_map::settings` runs) -> `Mapper`.
    #[test]
    fn controller_settings_round_trip_through_the_launch_env() {
        use boxon_core::controller::remap::PlayerLeds;
        use boxon_core::controller::{Control, ControllerSettings, Family, LogicalPad};
        use boxon_core::key_bindings::Action;
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/home/user/.cache/boxon-vulkan/bin/boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("proton")),
            umem_so: None,
            compat_data_path: Some(PathBuf::from("/tmp/compat-data")),
            compat_client_path: None,
        };
        let env_of = |global: &crate::config::GlobalConfig, prompt_file: &str| {
            let mut cfg = EffectiveConfig::resolve(global, None);
            cfg.prompt_style_file = prompt_file.to_owned();
            LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &cfg).env
        };
        let get = |env: &[(String, String)], key: &str| {
            env.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
        };

        let defaults = env_of(&crate::config::GlobalConfig::default(), "");
        for (key, value) in ControllerSettings::default().to_env() {
            assert_eq!(get(&defaults, key), Some(value), "{key}");
        }
        assert_eq!(get(&defaults, "BOXON_PAD_REMAP").as_deref(), Some(""));
        assert_eq!(
            get(&defaults, "BOXON_HAPTICS_GAIN_DB").as_deref(),
            Some("0")
        );
        assert_eq!(
            get(&defaults, "BOXON_PROMPT_STYLE_FILE").as_deref(),
            Some("")
        );

        let mut global = crate::config::GlobalConfig {
            rumble_gain_db: -6.0,
            ..Default::default()
        };
        global.controller.bind("all", "paddle1", "a").unwrap();
        global
            .controller
            .bind("dualsense", "touchpad", "view")
            .unwrap();
        global.controller.player_leds = PlayerLeds::Off;
        // #297: a device's calibration reaches the run (Rule 10).
        let mut cal = boxon_core::controller::PadCal::default();
        cal.left.deadzone = 0.1;
        global
            .controller
            .set_calibration("054c:0ce6:a0ab51123456", cal)
            .unwrap();
        let env = env_of(&global, "/cfg/prompt-style.txt");
        assert_eq!(
            get(&env, "BOXON_PAD_CAL").as_deref(),
            Some("054c:0ce6:a0ab51123456=ls:0.1/0/1/circle")
        );
        assert_eq!(
            get(&env, "BOXON_PAD_REMAP").as_deref(),
            Some("all:paddle1=a|dualsense:touchpad=view")
        );
        assert_eq!(get(&env, "BOXON_HAPTICS_GAIN_DB").as_deref(), Some("-6"));
        assert_eq!(
            get(&env, "BOXON_PROMPT_STYLE_FILE").as_deref(),
            Some("/cfg/prompt-style.txt")
        );
        let (runtime, notes) = ControllerSettings::from_vars(|k| get(&env, k));
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(runtime, global.controller.normalized());
        let mut pad = LogicalPad::default();
        pad.press(Control::Paddle1);
        pad.press(Control::Touchpad);
        let id = boxon_core::controller::PadCal::default();
        let out = runtime.mapper(Family::DualSense).apply(pad, &id);
        assert!(out.holds(Action::A) && out.holds(Action::View));
        let cals = runtime.calibrations();
        let (own, _) = cals.lookup(0x054c, 0x0ce6, Some("A0:AB:51:12:34:56"));
        assert_eq!(*own, cal);
        let out = runtime.mapper(Family::XboxSeries).apply(pad, &id);
        assert!(out.holds(Action::A) && !out.holds(Action::View));
    }

    #[test]
    fn locked_series_profiles_export_native_pacing_and_safe_scale() {
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/home/user/.cache/boxon-vulkan/bin/boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("proton")),
            umem_so: None,
            compat_data_path: Some(PathBuf::from("/tmp/compat-data")),
            compat_client_path: None,
        };
        for (console, output) in [("series-s", "1920x1080"), ("series-x", "3840x2160")] {
            let global = crate::config::GlobalConfig {
                console_profile: console.to_owned(),
                output_resolution: output.to_owned(),
                present_mode: "mailbox".to_owned(),
                render_scale: 0.67,
                fps_title_native: true,
                sharpen: 0.0,
                aniso: "off".to_owned(),
                scaling_filter: "scale".to_owned(),
                ..Default::default()
            };
            let cfg = EffectiveConfig::resolve(&global, None);
            assert_eq!(cfg.locked_profile(), Some(console));
            let plan =
                LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &cfg);
            let env_get = |key: &str| -> Option<String> {
                plan.env
                    .iter()
                    .find(|(k, _)| k == key)
                    .map(|(_, v)| v.clone())
            };
            assert_eq!(env_get("BOXON_PROFILE_MODE").as_deref(), Some(console));
            assert_eq!(env_get("VKB_QUAD_SAMPLE_FADES").as_deref(), Some("on"));
            // #222: a locked profile carries the console's controller haptics.
            let strength = env_get("BOXON_DS_TRIGGER_STRENGTH");
            assert_eq!(strength.as_deref(), Some("medium"));
            assert_eq!(env_get("BOXON_DS_LIGHTBAR").as_deref(), Some("dynamic"));
            assert_eq!(env_get("BOXON_XDSP").as_deref(), Some("on"));
            assert_eq!(env_get("BOXON_FPS_LIMIT").as_deref(), Some("native"));
            assert_eq!(
                env_get("BOXON_FRAME_INTERVAL_MS").as_deref(),
                Some("native")
            );
            assert_eq!(env_get("BOXON_RENDER_SCALE").as_deref(), Some("0.67"));
            assert_eq!(env_get("VKB_UPSCALER"), None);
            assert_eq!(env_get("VKB_DYNAMIC_PROFILE").as_deref(), Some("off"));
        }

        // Custom still exports an explicit render scale and frame cap.
        let custom = crate::config::GlobalConfig {
            present_mode: "mailbox".to_owned(),
            render_scale: 0.75,
            fps_title_native: false,
            fps_limit: 30,
            ..Default::default()
        };
        let cfg = EffectiveConfig::resolve(&custom, None);
        assert_eq!(cfg.locked_profile(), None);
        let plan = LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &cfg);
        let env_get = |key: &str| -> Option<String> {
            plan.env
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
        };
        assert_eq!(env_get("BOXON_PROFILE_MODE").as_deref(), Some("custom"));
        let strength = env_get("BOXON_DS_TRIGGER_STRENGTH");
        assert_eq!(strength.as_deref(), Some("medium"));
        assert_eq!(env_get("BOXON_DS_LIGHTBAR").as_deref(), Some("dynamic"));
        assert_eq!(env_get("BOXON_RENDER_SCALE").as_deref(), Some("0.75"));
        assert_eq!(env_get("BOXON_FPS_LIMIT").as_deref(), Some("30"));
        assert_eq!(env_get("BOXON_XDSP").as_deref(), Some("on"));
        assert_eq!(env_get("VKB_DYNAMIC_PROFILE").as_deref(), Some("off"));

        // #211: Custom exports normalized VKB_DYNAMIC_PROFILE target, while PortWatch forces off.
        for (dyn_mode, launch_mode, want) in [
            ("45", "normal", "45"),
            ("on", "normal", "60"),
            ("45", "portwatch_rt_on", "off"),
        ] {
            let dyn_cfg = crate::config::GlobalConfig {
                dynamic_profile: dyn_mode.to_owned(),
                launch_mode: launch_mode.to_owned(),
                ..custom.clone()
            };
            let eff = EffectiveConfig::resolve(&dyn_cfg, None);
            let plan =
                LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &eff);
            let got = plan
                .env
                .iter()
                .find(|(k, _)| k == "VKB_DYNAMIC_PROFILE")
                .map(|(_, v)| v.as_str());
            assert_eq!(got, Some(want), "{dyn_mode} / {launch_mode}");
        }

        // #219: Custom may bypass the hardware convolution reverb; PortWatch always runs it.
        for (launch_mode, want) in [("normal", "bypass"), ("portwatch_rt_on", "on")] {
            let dry = crate::config::GlobalConfig {
                xdsp_reverb: false,
                launch_mode: launch_mode.to_owned(),
                ..custom.clone()
            };
            let cfg = EffectiveConfig::resolve(&dry, None);
            let plan =
                LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &cfg);
            let xdsp = plan
                .env
                .iter()
                .find(|(k, _)| k == "BOXON_XDSP")
                .map(|(_, v)| v.as_str());
            assert_eq!(xdsp, Some(want), "{launch_mode}");
        }
    }

    /// #222: a Custom launcher choice reaches the title's environment, and unknown values fall back
    /// to the console default.
    #[test]
    fn custom_controller_haptics_reach_the_run_environment() {
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/home/user/.cache/boxon-vulkan/bin/boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("proton")),
            umem_so: None,
            compat_data_path: Some(PathBuf::from("/tmp/compat-data")),
            compat_client_path: None,
        };
        for (haptics, lightbar, want_haptics, want_lightbar) in [
            ("strong", "purple", "strong", "purple"),
            ("off", "off", "off", "off"),
            ("weak", "Blue", "weak", "blue"),
            ("bogus", "bogus", "medium", "dynamic"),
        ] {
            let global = crate::config::GlobalConfig {
                trigger_haptics: haptics.to_owned(),
                controller_lightbar: lightbar.to_owned(),
                ..Default::default()
            };
            let cfg = EffectiveConfig::resolve(&global, None);
            let plan =
                LaunchPlan::build_warm_and_run_commands(&rt, Path::new("app.exe"), None, &cfg);
            let get = |key: &str| {
                plan.env
                    .iter()
                    .find(|(k, _)| k == key)
                    .map(|(_, v)| v.as_str())
            };
            assert_eq!(get("BOXON_DS_TRIGGER_STRENGTH"), Some(want_haptics));
            assert_eq!(get("BOXON_DS_LIGHTBAR"), Some(want_lightbar));
        }
    }

    #[test]
    fn launch_mode_selects_expected_windows_binary_and_explicit_flags_only() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path();
        let diag = bin.join("boxon-diag.exe");
        let rel = bin.join("boxon-release.exe");
        std::fs::write(&diag, b"diag").unwrap();
        std::fs::write(&rel, b"rel").unwrap();
        let mut searched = Vec::new();
        assert_eq!(
            find_boxon_in_dirs(&[bin.to_path_buf()], preferred_win_names(false), &mut searched),
            Some(rel)
        );
        assert_eq!(
            find_boxon_in_dirs(&[bin.to_path_buf()], preferred_win_names(true), &mut searched),
            Some(diag)
        );
        let flags = bin.join("custom.env");
        std::fs::write(&flags, "BOXON_VRAM_TILES_MB=768\n").unwrap();
        assert_eq!(find_baseline_flags_file_from(None), None);
        assert_eq!(
            find_baseline_flags_file_from(Some(flags.as_os_str())),
            Some(flags)
        );
    }

    #[cfg(unix)]
    #[test]
    fn stop_kills_process_group_and_grandchild_without_orphans() {
        let ctrl = Arc::new(LaunchController::default());
        let (tx, rx) = std::sync::mpsc::channel::<i32>();
        let ctrl_bg = Arc::clone(&ctrl);
        let (done_tx, done_rx) = std::sync::mpsc::channel::<i32>();
        std::thread::spawn(move || {
            if let Ok(grandchild_pid) = rx.recv_timeout(Duration::from_secs(3)) {
                ctrl_bg.request_stop();
                let _ = done_tx.send(grandchild_pid);
            }
        });

        let started = Instant::now();
        let args = ["-c", "sleep 30 & echo $!; wait"];
        let (status, _out) = run_isolated_child_streaming(
            Path::new("sh"),
            &args,
            &[],
            None,
            &ctrl,
            move |line| {
                if let Ok(gpid) = line.trim().parse::<i32>() {
                    let _ = tx.send(gpid);
                }
            },
        );
        assert_eq!(status, LaunchStatus::Stopped);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "stop took too long: {:?}",
            started.elapsed()
        );
        let grandchild_pid = done_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("grandchild pid captured");
        let reap_deadline = Instant::now() + Duration::from_millis(500);
        let mut grandchild_gone = false;
        while Instant::now() < reap_deadline {
            // SAFETY: signal 0 probes whether the grandchild PID still exists.
            if unsafe { libc::kill(grandchild_pid, 0) } != 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
            {
                grandchild_gone = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(
            grandchild_gone,
            "grandchild process {grandchild_pid} leaked as an orphan after stop"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_system_lib_dirs_fall_back_after_dev_dirs() {
        let mut dirs = vec![PathBuf::from("/tmp/dev-bin")];
        push_unix_system_lib_dirs(&mut dirs);
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/tmp/dev-bin"),
                PathBuf::from("/usr/lib/boxon"),
                PathBuf::from("/usr/local/lib/boxon"),
            ]
        );
    }

    fn scaling_filter_test_plan(scaling_filter: &str, render_scale: f32) -> LaunchPlan {
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/home/user/.cache/boxon-vulkan/bin/boxon.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("/opt/proton/proton")),
            umem_so: None,
            compat_data_path: None,
            compat_client_path: None,
        };
        let global = crate::config::GlobalConfig {
            scaling_filter: scaling_filter.to_owned(),
            render_scale,
            ..Default::default()
        };
        LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/path/to/game.exe"),
            None,
            &EffectiveConfig::resolve(&global, None),
        )
    }

    fn plan_env(plan: &LaunchPlan, key: &str) -> Option<String> {
        plan.env.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    #[test]
    fn scaling_filter_options_map_to_vkb_upscaler_without_legacy_fsr() {
        let spatial = scaling_filter_test_plan("spatial", 0.75);
        assert_eq!(plan_env(&spatial, "VKB_UPSCALER").as_deref(), Some("spatial"));
        assert!(plan_env(&spatial, "BOXON_UPSCALER").is_none());
        assert!(plan_env(&spatial, "BOXON_FFX_SCALE").is_none());
        assert_eq!(plan_env(&spatial, "BOXON_RENDER_SCALE").as_deref(), Some("0.75"));

        let blit = scaling_filter_test_plan("blit", 0.75);
        assert_eq!(plan_env(&blit, "VKB_UPSCALER").as_deref(), Some("bilinear"));
        assert!(plan_env(&blit, "BOXON_UPSCALER").is_none());
        assert!(plan_env(&blit, "BOXON_FFX_SCALE").is_none());
        assert_eq!(plan_env(&blit, "BOXON_RENDER_SCALE").as_deref(), Some("0.75"));

        let scale = scaling_filter_test_plan("scale", 0.75);
        assert!(plan_env(&scale, "VKB_UPSCALER").is_none());
        assert!(plan_env(&scale, "BOXON_UPSCALER").is_none());
        assert_eq!(plan_env(&scale, "BOXON_RENDER_SCALE").as_deref(), Some("0.75"));
    }

    #[test]
    fn scaling_filter_config_round_trips_and_unknown_normalizes_to_scale() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("boxon-gui.toml");
        for value in ["scale", "spatial", "blit"] {
            let cfg = crate::config::GlobalConfig {
                scaling_filter: value.to_owned(),
                ..Default::default()
            };
            crate::config::save_global_config(&path, &cfg).unwrap();
            let loaded = crate::config::load_global_config(&path).unwrap();
            assert_eq!(loaded.scaling_filter, value);
            assert_eq!(EffectiveConfig::resolve(&loaded, None).scaling_filter, value);
        }
        std::fs::write(&path, "scaling_filter = \"dlss\"\n").unwrap();
        let loaded = crate::config::load_global_config(&path).unwrap();
        assert_eq!(loaded.scaling_filter, "scale");
        let unknown = crate::config::GlobalConfig {
            scaling_filter: "bogus".to_owned(),
            ..Default::default()
        };
        assert_eq!(EffectiveConfig::resolve(&unknown, None).scaling_filter, "scale");
    }

    #[cfg(unix)]
    #[test]
    fn portable_tarball_sibling_lib_boxon_and_non_exe_override_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let bin_dir = tmp.path().join("bin");
        let lib_dir = tmp.path().join("lib/boxon");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&lib_dir).unwrap();
        let gui = bin_dir.join("boxon-gui");
        let cli = bin_dir.join("boxon");
        let win_exe = lib_dir.join("boxon-release.exe");
        std::fs::write(&gui, b"elf").unwrap();
        std::fs::write(&cli, b"elf").unwrap();
        std::fs::write(&win_exe, b"MZ").unwrap();

        let dirs = sibling_search_dirs(&gui);
        assert!(dirs.contains(&lib_dir), "expected {lib_dir:?} in {dirs:?}");
        let mut searched = Vec::new();
        assert_eq!(
            find_boxon_in_dirs(&dirs, preferred_win_names(false), &mut searched),
            Some(win_exe.clone())
        );

        // Pointing override_boxon at `<tarball>/bin/boxon` auto-resolves sibling `lib/boxon/boxon-release.exe`.
        let fake_wine = bin_dir.join("wine");
        std::fs::write(&fake_wine, b"#!/bin/sh").unwrap();
        let rt = RuntimeProbe::find_runtime(Some(&cli), Some(&fake_wine)).unwrap();
        assert_eq!(rt.boxon_bin, win_exe);

        // Pointing override_boxon at an isolated non-.exe without sibling .exe returns an actionable error.
        let lonely_tmp = tempfile::tempdir().unwrap();
        let lonely = lonely_tmp.path().join("isolated/boxon");
        std::fs::create_dir_all(lonely.parent().unwrap()).unwrap();
        std::fs::write(&lonely, b"elf").unwrap();
        let err = RuntimeProbe::find_runtime(Some(&lonely), Some(&fake_wine))
            .expect_err("non-.exe without sibling .exe must fail");
        assert!(
            err.to_string().contains("native Linux CLI binary"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn detect_fatal_session_output_catches_masked_proton_aborts() {
        assert!(detect_fatal_session_output("ok\n", "").is_none());
        assert!(detect_fatal_session_output(
            "",
            "thread caused non-unwinding panic. aborting.\n"
        )
        .is_some());
        assert!(detect_fatal_session_output(
            "WARN unixgate: vkback: the unix library did not load status=0xc0000003\n",
            ""
        )
        .is_some());
        assert!(detect_fatal_session_output(
            "Boxon: unhandled exception 0xc0000005 at foo+0x1\n",
            ""
        )
        .is_some());
    }

    /// `#296` P9: the launch and the Controllers panel share one lookup: a library next to the
    /// runtime (or the vkback library) a launch of the saved paths would find.
    #[test]
    fn the_panel_and_the_launch_find_the_same_input_library() {
        if std::env::var_os("BOXON_INPUT_SO").is_some() {
            return; // an explicit path wins by design
        }
        let tmp = tempfile::tempdir().unwrap();
        let (bin, vk) = (tmp.path().join("bin"), tmp.path().join("vk"));
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&vk).unwrap();
        let exe = bin.join("boxon-release.exe");
        let wine = bin.join("wine");
        std::fs::write(&exe, b"MZ").unwrap();
        std::fs::write(&wine, b"#!/bin/sh").unwrap();
        let rt = |umem_so: Option<PathBuf>| RuntimePaths {
            boxon_bin: exe.clone(),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: None,
            umem_so,
            compat_data_path: None,
            compat_client_path: None,
        };
        // Next to the vkback library.
        let by_vk = vk.join("libboxon_input_unix.so");
        std::fs::write(&by_vk, b"").unwrap();
        let with_vk = rt(Some(vk.join("libvkback_unix.so")));
        assert_eq!(launch_input_so(Some(&with_vk)), Some(by_vk.clone()));
        // Next to the runtime binary first.
        let by_bin = bin.join("libboxon_input_unix.so");
        std::fs::write(&by_bin, b"").unwrap();
        assert_eq!(launch_input_so(Some(&with_vk)), Some(by_bin.clone()));
        // The panel's lookup from the saved paths gives the launch's answer.
        let (exe_s, wine_s) = (exe.display().to_string(), wine.display().to_string());
        if cfg!(unix) {
            let found = RuntimeProbe::find_runtime(Some(&exe), Some(&wine)).unwrap();
            assert_eq!(found.boxon_bin, exe);
            assert_eq!(
                configured_input_so(&exe_s, &wine_s, false),
                launch_input_so(Some(&found))
            );
            assert_eq!(configured_input_so(&exe_s, &wine_s, false), Some(by_bin));
        }
        // Without a runtime: the search alone.
        assert_eq!(launch_input_so(None), find_input_so(&[]));
    }

    /// `#296`: the input library is found next to the runtime or the vkback library first.
    #[test]
    fn the_input_library_is_found_next_to_the_runtime() {
        if std::env::var_os("BOXON_INPUT_SO").is_some() {
            return; // an explicit path wins by design
        }
        let tmp = tempfile::tempdir().unwrap();
        let so = tmp.path().join("libboxon_input_unix.so");
        std::fs::write(&so, b"").unwrap();
        assert_eq!(
            find_input_so(&[Path::new("/nonexistent"), tmp.path()]),
            Some(so)
        );
    }

    fn env_of(plan: &LaunchPlan, key: &str) -> Option<String> {
        plan.env.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    }

    fn fake_proton(root: &Path, name: &str) -> PathBuf {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("proton"), b"#!/bin/sh").unwrap();
        dir.join("proton")
    }

    #[test]
    fn proton_versions_sort_numerically_and_official_beats_hotfix() {
        let tmp = tempfile::tempdir().unwrap();
        let common = tmp.path().join("common");
        for name in ["Proton 9.0", "Proton 10.0", "Proton 9.0-4", "Proton Hotfix"] {
            fake_proton(&common, name);
        }
        let mut searched = Vec::new();
        assert_eq!(
            find_proton_under_roots(std::slice::from_ref(&common), &mut searched),
            Some(common.join("Proton 10.0/proton")),
            "10.0 outranks 9.0 (a string sort puts `Proton 9.0` last)"
        );

        let only_old = tmp.path().join("old");
        for name in ["Proton Hotfix", "Proton 9.0-4", "Proton 9.0"] {
            fake_proton(&only_old, name);
        }
        assert_eq!(
            find_proton_under_roots(std::slice::from_ref(&only_old), &mut searched),
            Some(only_old.join("Proton 9.0-4/proton")),
            "official stable beats Proton Hotfix; 9.0-4 is newer than 9.0"
        );

        let ge = tmp.path().join("compatibilitytools.d");
        for name in ["GE-Proton9-27", "GE-Proton10-4", "GE-Proton10-12", "GE-Proton9-5"] {
            fake_proton(&ge, name);
        }
        assert_eq!(
            find_proton_under_roots(std::slice::from_ref(&ge), &mut searched),
            Some(ge.join("GE-Proton10-12/proton")),
            "GE-Proton10-12 > 10-4 > 9-27"
        );
        assert!(proton_rank("Proton - Experimental") < proton_rank("GE-Proton9-1"));
        assert!(proton_rank("GE-Proton9-1") < proton_rank("Proton 8.0"));
        assert!(proton_rank("Proton Hotfix") < proton_rank("Proton - Experimental"));
    }

    #[test]
    fn steam_proton_roots_include_flatpak_steam() {
        let roots = steam_proton_roots(Some(Path::new("/home/u")));
        for want in [
            "/home/u/.local/share/Steam/steamapps/common",
            "/home/u/.steam/steam/compatibilitytools.d",
            "/home/u/.var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common",
            "/home/u/.var/app/com.valvesoftware.Steam/.local/share/Steam/compatibilitytools.d",
            "/usr/share/steam/compatibilitytools.d",
        ] {
            assert!(roots.contains(&PathBuf::from(want)), "missing {want}");
        }

        // A Flatpak Steam's Proton is found through those roots.
        let tmp = tempfile::tempdir().unwrap();
        let flatpak = tmp
            .path()
            .join(".var/app/com.valvesoftware.Steam/.local/share/Steam/steamapps/common");
        let proton = fake_proton(&flatpak, "Proton 10.0");
        let mut searched = Vec::new();
        assert_eq!(
            find_proton_under_roots(&steam_proton_roots(Some(tmp.path())), &mut searched),
            Some(proton)
        );
    }

    #[test]
    fn boxon_prefix_is_preferred_over_the_legacy_one_unless_configured() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let own = home.join(".local/share/boxon/proton-compat");
        let legacy = home.join(".local/share/legacy-proton-custom");

        // Nothing exists: Boxon's own (to be created and bootstrapped).
        assert_eq!(compat_data_path_from(None, Some(home), None), own);
        // A pre-rename prefix is never adopted (#267).
        std::fs::create_dir_all(&legacy).unwrap();
        assert_eq!(compat_data_path_from(None, Some(home), None), own);
        // Both exist: Boxon's own wins.
        std::fs::create_dir_all(&own).unwrap();
        assert_eq!(compat_data_path_from(None, Some(home), None), own);
        // A `boxon-proton-custom` set up by the user outranks the default location.
        let custom = home.join(".local/share/boxon-proton-custom");
        std::fs::create_dir_all(&custom).unwrap();
        assert_eq!(compat_data_path_from(None, Some(home), None), custom);
        // An explicit `STEAM_COMPAT_DATA_PATH` outranks all of them.
        assert_eq!(
            compat_data_path_from(Some(legacy.clone()), Some(home), None),
            legacy
        );
        // XDG data home places Boxon's own prefix.
        let xdg = home.join("xdg");
        assert_eq!(
            compat_data_path_from(None, None, Some(&xdg)),
            xdg.join("boxon/proton-compat")
        );
    }

    #[test]
    fn an_uninitialised_proton_prefix_is_bootstrapped_once() {
        let tmp = tempfile::tempdir().unwrap();
        let compat = tmp.path().join("compat");
        std::fs::create_dir_all(&compat).unwrap();
        assert!(!proton_prefix_ready(&compat));
        std::fs::create_dir_all(compat.join("pfx")).unwrap();
        assert!(!proton_prefix_ready(&compat), "an empty pfx is not initialised");
        std::fs::write(compat.join("pfx/system.reg"), b"WINE REGISTRY").unwrap();
        assert!(proton_prefix_ready(&compat));

        let rt = |compat: &Path| RuntimePaths {
            boxon_bin: PathBuf::from("/b/boxon.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("/p/proton")),
            umem_so: None,
            compat_data_path: Some(compat.to_path_buf()),
            compat_client_path: None,
        };
        let cfg = EffectiveConfig::resolve(&crate::config::GlobalConfig::default(), None);
        let plan = |compat: &Path| {
            LaunchPlan::build_warm_and_run_commands(&rt(compat), Path::new("/g.exe"), None, &cfg)
        };
        assert!(plan(&compat).prefix_bootstrap.is_none(), "ready prefix: no bootstrap");
        let fresh = tmp.path().join("fresh");
        let boot = plan(&fresh).prefix_bootstrap.expect("fresh prefix");
        assert_eq!(boot.cmd, vec!["/p/proton", "waitforexitandrun", "wineboot", "-u"]);
        // The run itself still goes through `runinprefix`, after the bootstrap.
        assert_eq!(plan(&fresh).run_cmd[1], "runinprefix");
    }

    #[test]
    fn x11_preflight_and_winewayland_steering() {
        assert!(check_x11_display(Some(":0")).is_ok());
        let err = check_x11_display(None).unwrap_err();
        assert!(err.contains("DISPLAY") && err.contains("XWayland"), "{err}");
        assert!(check_x11_display(Some("  ")).is_err());

        assert_eq!(steer_wine_to_x11(None), "winewayland.drv=d");
        assert_eq!(
            steer_wine_to_x11(Some("mscoree,mshtml=")),
            "mscoree,mshtml=;winewayland.drv=d"
        );
        assert_eq!(
            steer_wine_to_x11(Some("winewayland.drv=n")),
            "winewayland.drv=n",
            "an explicit user choice is kept"
        );

        // A stock-wine launch carries the guard together with the Mono/Gecko opt-out.
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/b/boxon.exe"),
            host_boxon_bin: None,
            vk_store_bin: None,
            runner_bin: Some(PathBuf::from("/usr/bin/wine")),
            umem_so: None,
            compat_data_path: None,
            compat_client_path: None,
        };
        let cfg = EffectiveConfig::resolve(&crate::config::GlobalConfig::default(), None);
        let plan = LaunchPlan::build_warm_and_run_commands(&rt, Path::new("/g.exe"), None, &cfg);
        let overrides = plan
            .env
            .iter()
            .find(|(k, _)| k == "WINEDLLOVERRIDES")
            .map(|(_, v)| v.clone())
            .unwrap_or_default();
        assert!(overrides.contains("winewayland.drv=d"), "{overrides}");
        // Gamescope brings its own X server; a plain Wine launch needs the host's.
        assert!(plan_needs_host_x11(&plan, &rt));
        let mut gs = plan.clone();
        gs.run_cmd.insert(0, "gamescope".to_owned());
        assert!(!plan_needs_host_x11(&gs, &rt));
    }

    #[test]
    fn diagnostic_logs_live_in_a_per_user_directory() {
        assert_eq!(
            live_log_dir_from(Some("/run/user/1000"), Some(1000)),
            PathBuf::from("/run/user/1000/boxon")
        );
        assert_eq!(
            live_log_dir_from(None, Some(1000)),
            PathBuf::from("/tmp/boxon-1000")
        );
        assert_eq!(
            live_log_dir_from(Some(" "), Some(7)),
            PathBuf::from("/tmp/boxon-7")
        );
        assert_ne!(live_log_dir(), PathBuf::from("/tmp/vkback-live"));
    }

    #[test]
    fn missing_runtime_tools_names_every_absent_helper() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path();
        let rt = RuntimePaths {
            boxon_bin: bin.join("boxon-release.exe"),
            host_boxon_bin: None,
            vk_store_bin: Some(bin.join("vk-store")),
            runner_bin: Some(PathBuf::from("/p/proton")),
            umem_so: None,
            compat_data_path: None,
            compat_client_path: None,
        };
        assert_eq!(
            missing_runtime_tools(&rt),
            vec!["libvkback_unix.so", "translate-dir", "dxil-probe", "rect-gs"]
        );
        let mut full = RuntimePaths {
            umem_so: Some(bin.join("libvkback_unix.so")),
            ..rt
        };
        for f in ["translate-dir", "dxil-probe", "rect-gs"] {
            std::fs::write(bin.join(f), b"x").unwrap();
        }
        assert!(missing_runtime_tools(&full).is_empty());
        full.vk_store_bin = None;
        assert_eq!(missing_runtime_tools(&full), vec!["vk-store"]);
    }

    #[test]
    fn renderer_start_failure_is_fatal_but_recoverable_errors_are_not() {
        let why = detect_fatal_session_output(
            "",
            "vkback live: ERROR renderer did not start: no shader cache key: boom\n",
        )
        .expect("renderer did not start is fatal");
        assert!(why.contains("renderer did not start") && why.contains("no shader cache key"), "{why}");
        assert!(
            detect_fatal_session_output("vkback live: renderer did not start: no thread\n", "")
                .is_some()
        );
        assert!(detect_fatal_session_output(
            "vkback live: ERROR page-mapping copy 3 of queue 0x1 not done after 5 s; its queue goes on without it (map-order)\n",
            ""
        )
        .is_none());
    }

    #[test]
    fn a_renderer_that_never_starts_fails_the_session_while_the_process_is_alive() {
        let ctrl = LaunchController::default();
        let started = Instant::now();
        let (st, _) = run_isolated_child_streaming(
            Path::new("/bin/sh"),
            &["-c", "echo 'vkback live: ERROR renderer did not start: no device' >&2; sleep 30"],
            &[],
            None,
            &ctrl,
            |_| {},
        );
        assert!(started.elapsed() < Duration::from_secs(20), "waited for the process");
        match st {
            LaunchStatus::Failed(msg) => assert!(msg.contains("renderer did not start"), "{msg}"),
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    #[test]
    fn pipeline_steps_keep_native_host_cache_and_data_paths_under_wine() {
        let env_val = |env: &[(String, String)], key: &str| -> Option<String> {
            env.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.clone())
        };
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/opt/boxon/boxon.exe"),
            runner_bin: Some(PathBuf::from("/usr/bin/wine")),
            host_boxon_bin: None,
            vk_store_bin: Some(PathBuf::from("/opt/boxon/vk-store")),
            umem_so: Some(PathBuf::from("/opt/boxon/libvkback_unix.so")),
            compat_data_path: None,
            compat_client_path: None,
        };
        let global = crate::config::GlobalConfig {
            cache_dir: "/var/tmp/boxon-cache".to_owned(),
            data_dir: "/var/tmp/boxon-data".to_owned(),
            ..crate::config::GlobalConfig::default()
        };
        let eff = EffectiveConfig::resolve(&global, None);
        let plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/games/demo/game.exe"),
            Some(Path::new("/games/demo/shaders")),
            &eff,
        );
        // Wine launch env translates paths to Z:\...
        assert_eq!(
            env_val(&plan.env, "BOXON_CACHE_DIR").as_deref(),
            Some("Z:\\var\\tmp\\boxon-cache")
        );
        assert_eq!(
            env_val(&plan.env, "BOXON_DATA_DIR").as_deref(),
            Some("Z:\\var\\tmp\\boxon-data")
        );
        // Native Linux vk-store steps MUST receive native host paths (never Z:\...).
        assert!(!plan.pipeline_steps.is_empty());
        for step in &plan.pipeline_steps {
            assert_eq!(
                env_val(&step.env, "BOXON_CACHE_DIR").as_deref(),
                Some("/var/tmp/boxon-cache"),
                "step {} leaked Wine path",
                step.label
            );
            assert_eq!(
                env_val(&step.env, "BOXON_DATA_DIR").as_deref(),
                Some("/var/tmp/boxon-data"),
                "step {} leaked Wine path",
                step.label
            );
        }
    }

    #[test]
    fn portwatch_does_not_leak_vkb_upscaler_env() {
        // INVARIANT (#328): PortWatch locks present-scaling to `"auto"` unless `"fsr"` is active.
        let env_val = |env: &[(String, String)], key: &str| -> Option<String> {
            env.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.clone())
        };
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("/opt/boxon/boxon.exe"),
            runner_bin: Some(PathBuf::from("/usr/bin/wine")),
            host_boxon_bin: None,
            vk_store_bin: Some(PathBuf::from("/opt/boxon/vk-store")),
            umem_so: Some(PathBuf::from("/opt/boxon/libvkback_unix.so")),
            compat_data_path: None,
            compat_client_path: None,
        };
        for mode in ["portwatch_rt_on", "portwatch_rt_off"] {
            for scaling_filter in ["spatial", "blit"] {
                let global = crate::config::GlobalConfig {
                    launch_mode: mode.to_owned(),
                    scaling_filter: scaling_filter.to_owned(),
                    ..crate::config::GlobalConfig::default()
                };
                let eff = EffectiveConfig::resolve(&global, None);
                let plan = LaunchPlan::build_warm_and_run_commands(
                    &rt,
                    Path::new("/games/demo/game.exe"),
                    None,
                    &eff,
                );
                assert_eq!(
                    env_val(&plan.env, "VKB_UPSCALER"),
                    None,
                    "{mode} leaked VKB_UPSCALER for scaling_filter={scaling_filter}"
                );
            }
        }
        // Standard release mode still exports VKB_UPSCALER as configured.
        let global_rel = crate::config::GlobalConfig {
            launch_mode: "release".to_owned(),
            scaling_filter: "blit".to_owned(),
            ..crate::config::GlobalConfig::default()
        };
        let eff_rel = EffectiveConfig::resolve(&global_rel, None);
        let plan_rel = LaunchPlan::build_warm_and_run_commands(
            &rt,
            Path::new("/games/demo/game.exe"),
            None,
            &eff_rel,
        );
        assert_eq!(env_val(&plan_rel.env, "VKB_UPSCALER").as_deref(), Some("bilinear"));
    }

    #[test]
    fn auto_radv_icd_selects_radv_only_when_amdvlk_coexists_and_preserves_overrides_372() {
        let dir1 = tempfile::tempdir().expect("dir1");
        let dir2 = tempfile::tempdir().expect("dir2");
        let dirs = [dir1.path(), dir2.path()];

        // Neither ICD present -> no-op.
        assert!(auto_radv_icd_env(None, None, &dirs).is_none());

        // RADV-only -> no-op (no conflict with AMDVLK).
        let radv = dir1.path().join("radeon_icd.x86_64.json");
        std::fs::write(&radv, "{}").expect("write radv");
        assert!(auto_radv_icd_env(None, None, &dirs).is_none());

        // RADV + AMDVLK (even across separate search dirs) -> pin both VK_DRIVER_FILES and VK_ICD_FILENAMES to RADV.
        let amdvlk = dir2.path().join("amd_icd64.json");
        std::fs::write(&amdvlk, "{}").expect("write amdvlk");
        let env = auto_radv_icd_env(None, None, &dirs).expect("should select radv");
        let radv_str = radv.display().to_string();
        assert_eq!(
            env.iter().find(|(k, _)| k == "VK_DRIVER_FILES").map(|(_, v)| v.as_str()),
            Some(radv_str.as_str())
        );
        assert_eq!(
            env.iter().find(|(k, _)| k == "VK_ICD_FILENAMES").map(|(_, v)| v.as_str()),
            Some(radv_str.as_str())
        );

        // Explicit user overrides must be preserved untouched.
        assert!(auto_radv_icd_env(Some("/custom/icd.json"), None, &dirs).is_none());
        assert!(auto_radv_icd_env(None, Some("/custom/icd.json"), &dirs).is_none());
    }

    #[test]
    fn windows_bundle_resolves_sibling_runtime_and_shader_tools_370() {
        let dir = tempfile::tempdir().expect("windows bundle dir");
        for file in [
            "boxon-gui.exe",
            "boxon.exe",
            "vk-store.exe",
            "translate-dir.exe",
            "rect-gs.exe",
            "dxil-probe.exe",
            "dxil-spirv-c-shared.dll",
        ] {
            std::fs::write(dir.path().join(file), b"pe").expect("write bundle file");
        }

        let gui_exe = dir.path().join("boxon-gui.exe");
        let search_dirs = sibling_search_dirs(&gui_exe);
        let mut searched = Vec::new();
        let boxon_bin = find_boxon_in_dirs(&search_dirs, preferred_win_names(false), &mut searched)
            .expect("should resolve sibling boxon.exe");
        assert_eq!(boxon_bin, dir.path().join("boxon.exe"));

        let vk_store_bin =
            find_vk_store_named(&boxon_bin, "vk-store.exe").expect("should resolve sibling vk-store.exe");
        assert_eq!(vk_store_bin, dir.path().join("vk-store.exe"));

        let rt = RuntimePaths {
            boxon_bin,
            host_boxon_bin: None,
            runner_bin: None,
            compat_data_path: None,
            compat_client_path: None,
            umem_so: None,
            vk_store_bin: Some(vk_store_bin),
        };
        assert!(
            missing_runtime_tools_for(&rt, true).is_empty(),
            "complete Windows zip bundle must report zero missing tools"
        );
    }

    #[test]
    fn custom_profile_emits_explicit_custom_mode_and_vk_store_keeps_radv_icd_443() {
        let dir = tempfile::tempdir().expect("tempdir");
        let exe = dir.path().join("title.exe");
        let shaders = dir.path().join("shaders");
        let vk_store = dir.path().join("vk-store");
        let boxon = dir.path().join("boxon-release.exe");
        std::fs::create_dir_all(&shaders).unwrap();
        std::fs::write(&exe, b"pe").unwrap();
        std::fs::write(&vk_store, b"elf").unwrap();
        std::fs::write(&boxon, b"pe").unwrap();

        let cfg = crate::config::GlobalConfig {
            console_profile: "custom".to_owned(),
            dynamic_profile: "60".to_owned(),
            ..Default::default()
        };
        let eff = EffectiveConfig::resolve(&cfg, None);
        let rt = RuntimePaths {
            boxon_bin: boxon,
            host_boxon_bin: None,
            runner_bin: Some(PathBuf::from("/usr/bin/wine")),
            compat_data_path: None,
            compat_client_path: None,
            umem_so: None,
            vk_store_bin: Some(vk_store),
        };
        let plan =
            LaunchPlan::build_warm_and_run_commands(&rt, &exe, Some(&shaders), &eff);
        assert!(
            plan.env
                .iter()
                .any(|(k, v)| k == "BOXON_PROFILE_MODE" && v == "custom"),
            "Custom launch must push BOXON_PROFILE_MODE=custom so parent shell cannot lock profile (#443): {:?}",
            plan.env
        );
        // When the run env carries VK_DRIVER_FILES / VK_ICD_FILENAMES (e.g. RADV auto-selection),
        // every vk-store pipeline step must inherit the same ICD env.
        let run_icd_keys: Vec<(&str, &str)> = plan
            .env
            .iter()
            .filter(|(k, _)| matches!(k.as_str(), "VK_DRIVER_FILES" | "VK_ICD_FILENAMES"))
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        assert!(!plan.pipeline_steps.is_empty());
        for step in &plan.pipeline_steps {
            for (k, v) in &run_icd_keys {
                assert!(
                    step.env.iter().any(|(sk, sv)| sk == k && sv == v),
                    "vk-store step {:?} missing {k}={v} from run env (#443)",
                    step.label
                );
            }
        }
    }

    #[test]
    fn whiskey_profile_exports_exact_non_1_to_1_runtime_env_457() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("title.exe");
        std::fs::write(&exe, b"MZ").unwrap();
        let boxon = dir.path().join("boxon-release.exe");
        std::fs::write(&boxon, b"MZ").unwrap();

        let mut cfg = crate::config::GlobalConfig::default();
        assert!(cfg.apply_locked_profile("whiskey"));
        let eff = EffectiveConfig::resolve(&cfg, None);
        let rt = RuntimePaths {
            boxon_bin: boxon,
            host_boxon_bin: None,
            runner_bin: Some(PathBuf::from("/usr/bin/wine")),
            compat_data_path: None,
            compat_client_path: None,
            umem_so: None,
            vk_store_bin: None,
        };
        let plan = LaunchPlan::build_warm_and_run_commands(&rt, &exe, None, &eff);
        let env_get = |k: &str| {
            plan.env
                .iter()
                .rev()
                .find(|(ek, _)| ek == k)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(env_get("BOXON_PROFILE_MODE"), Some("whiskey"));
        assert_eq!(env_get("BOXON_CONSOLE"), Some("series-s"));
        assert_eq!(env_get("BOXON_OUTPUT"), Some("1920x1080"));
        assert_eq!(env_get("BOXON_RENDER_SCALE"), Some("0.50"));
        assert_eq!(env_get("BOXON_RT"), Some("0"));
        assert_eq!(env_get("BOXON_XDSP"), Some("bypass"));
        assert_eq!(env_get("VKB_QUAD_SAMPLE_FADES"), Some("off"));
        assert_eq!(env_get("VKB_UPSCALER"), Some("bilinear"));
        assert_eq!(env_get("VKB_PRESENT_MODE"), Some("immediate"));
        assert_eq!(env_get("BOXON_FRAME_INTERVAL_MS"), Some("0"));
        assert_eq!(env_get("VKB_VRS_MODE"), Some("native"));
        assert_eq!(env_get("VKB_DYNAMIC_PROFILE"), Some("off"));
    }

    #[test]
    fn default_windows_vk_layer_env_sets_when_unset_and_respects_overrides_508() {
        use crate::gpu_bench::DISABLE_AMD_SWITCHABLE_LAYER_ENV as KEY;
        use std::ffi::OsString;

        assert_eq!(default_windows_vk_layer_env(|_| None, &[]), Some((KEY, "1")));
        assert_eq!(
            default_windows_vk_layer_env(|_| Some(OsString::from("0")), &[]),
            None,
            "explicit parent env override must be preserved"
        );
        assert_eq!(
            default_windows_vk_layer_env(|_| None, &[(KEY.to_owned(), "0".to_owned())]),
            None,
            "explicit child env override must be preserved"
        );
        assert_eq!(
            default_windows_vk_layer_env(
                |_| None,
                &[(KEY.to_ascii_lowercase(), "0".to_owned())]
            ),
            None,
            "case-insensitive Windows env override must be preserved"
        );
    }

    #[test]
    fn extract_failure_detail_prefers_tail_fatal_and_strips_ansi_528() {
        let stderr = "\x1b[2m2026-12-15T19:09:59.778034Z\x1b[0m \x1b[32mINFO\x1b[0m boxon_loader: image mapped\n\
            \x1b[2m2026-12-15T19:09:59.848140Z\x1b[0m \x1b[31mERROR\x1b[0m boxon_loader::thunks: unimplemented import called dll=VCRUNTIME140.dll symbol=memset\n\
            Boxon: unimplemented import VCRUNTIME140.dll!memset called\n";
        assert_eq!(
            extract_failure_detail(stderr),
            "Boxon: unimplemented import VCRUNTIME140.dll!memset called"
        );

        let error_only = "INFO starting\n\x1b[31mERROR\x1b[0m vk-store: setup failed\nINFO cleanup done\n";
        assert_eq!(extract_failure_detail(error_only), "ERROR vk-store: setup failed");

        let plain_tail = "line 1\n\x1b[2mline 2\x1b[0m\n   \n";
        assert_eq!(extract_failure_detail(plain_tail), "line 2");
        assert_eq!(extract_failure_detail("  \n  "), "");
    }

    #[test]
    fn flags_file_hw_rt_dir_runtime_path_and_portwatch_profile_mode_538() {
        let tmp = tempfile::tempdir().unwrap();

        // 1. BOXON_FLAGS_FILE with BOXON_HW_RT=1 or VKB_HW_RT=1 enables hw_rt when process env is unset.
        let flags_boxon = tmp.path().join("flags_boxon.env");
        std::fs::write(&flags_boxon, "BOXON_HW_RT=1\nVKB_LIVE_CACHE=/tmp/custom-live\n").unwrap();
        let (hw_rt, env) = warm_stamp_env_overrides_from(None, None, Some(&flags_boxon));
        assert!(hw_rt, "BOXON_HW_RT=1 in BOXON_FLAGS_FILE must enable hw_rt (#538)");
        assert_eq!(
            env.iter().find(|(k, _)| k == "BOXON_HW_RT").map(|(_, v)| v.as_str()),
            Some("1")
        );
        let flags_vkb = tmp.path().join("flags_vkb.env");
        std::fs::write(&flags_vkb, "VKB_HW_RT=1\n").unwrap();
        let (hw_rt_vkb, _) = warm_stamp_env_overrides_from(None, None, Some(&flags_vkb));
        assert!(hw_rt_vkb, "VKB_HW_RT=1 in BOXON_FLAGS_FILE must enable hw_rt (#538)");

        // 2. RuntimeProbe resolves boxon-release.exe when override_boxon is a directory (#538).
        let rt_dir = tmp.path().join("custom-rt");
        std::fs::create_dir_all(&rt_dir).unwrap();
        let rt_exe = rt_dir.join("boxon-release.exe");
        std::fs::write(&rt_exe, b"MZ").unwrap();
        let fake_wine = tmp.path().join("wine64");
        std::fs::write(&fake_wine, b"#!/bin/sh\n").unwrap();
        let probed = RuntimeProbe::find_runtime_for_mode(Some(&rt_dir), Some(&fake_wine), false)
            .expect("directory runtime_path containing boxon-release.exe must resolve (#538)");
        assert_eq!(probed.boxon_bin, rt_exe);

        // 3. PortWatch emits BOXON_PROFILE_MODE=custom even when cfg had Series X locked,
        //    and vk-store pipeline_steps carry VKB_PIPELINE_CACHE / VKB_LIVE_CACHE if present.
        let mut g = crate::config::GlobalConfig::default();
        g.apply_locked_profile("series-x");
        g.launch_mode = "portwatch_rt_on".to_owned();
        let eff = EffectiveConfig::resolve(&g, None);
        let vk_store = rt_dir.join("vk-store");
        std::fs::write(&vk_store, b"bin").unwrap();
        let rt = RuntimePaths {
            boxon_bin: rt_exe,
            host_boxon_bin: None,
            vk_store_bin: Some(vk_store),
            runner_bin: None,
            umem_so: None,
            compat_data_path: None,
            compat_client_path: None,
        };
        let shaders_dir = tmp.path().join("shaders");
        std::fs::create_dir_all(&shaders_dir).unwrap();
        let plan = LaunchPlan::build_warm_and_run_commands(
            &rt,
            &tmp.path().join("game.exe"),
            Some(&shaders_dir),
            &eff,
        );
        assert_eq!(
            plan.env
                .iter()
                .rev()
                .find(|(k, _)| k == "BOXON_PROFILE_MODE")
                .map(|(_, v)| v.as_str()),
            Some("custom"),
            "PortWatch must emit BOXON_PROFILE_MODE=custom matching overlay.conf (#538)"
        );
    }
}

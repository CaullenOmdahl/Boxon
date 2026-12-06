//! Runtime binary probing, warm-and-launch command generation, and isolated child execution.

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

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
    pub runner_bin: Option<PathBuf>,
}

/// Probes sibling directories, standard Steam Proton locations, overrides, and `PATH`.
pub struct RuntimeProbe;

impl RuntimeProbe {
    /// Resolves Boxon (and Wine/Proton on non-Windows hosts) or returns an actionable [`RuntimeError`].
    pub fn find_runtime(
        override_boxon: Option<&Path>,
        override_wine: Option<&Path>,
    ) -> Result<RuntimePaths, RuntimeError> {
        let mut searched_boxon = Vec::new();
        let boxon_bin = if let Some(explicit) = override_boxon.filter(|p| !p.as_os_str().is_empty())
        {
            searched_boxon.push(explicit.to_path_buf());
            if explicit.is_file() {
                explicit.to_path_buf()
            } else {
                return Err(RuntimeError::MissingRuntime {
                    component: "boxon".to_owned(),
                    searched: searched_boxon,
                    hint: "Select the Boxon runtime file in Settings -> Developer options, or place it in the same folder as Boxon Launcher.".to_owned(),
                });
            }
        } else {
            let names: &[&str] = if cfg!(windows) {
                &["boxon.exe"]
            } else {
                &["boxon.exe", "boxon"]
            };
            find_sibling_boxon(names, &mut searched_boxon)
                .or_else(|| find_in_path(names, &mut searched_boxon))
                .ok_or_else(|| RuntimeError::MissingRuntime {
                    component: "boxon".to_owned(),
                    searched: searched_boxon,
                    hint: "Make sure boxon sits next to Boxon Launcher, or choose it in Settings -> Developer options.".to_owned(),
                })?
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
                    hint: "Choose a working Wine or Proton runner in Settings -> Developer options, or install Steam Proton / Wine.".to_owned(),
                });
            }
        } else if boxon_bin
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        {
            let mut searched_wine = Vec::new();
            let wine = find_in_path(&["proton", "wine64", "wine"], &mut searched_wine)
                .or_else(|| find_steam_proton(&mut searched_wine))
                .ok_or_else(|| RuntimeError::MissingRuntime {
                    component: "Wine/Proton".to_owned(),
                    searched: searched_wine,
                    hint: "Install Steam Proton or Wine, or choose the runner executable in Settings -> Developer options.".to_owned(),
                })?;
            Some(wine)
        } else {
            None
        };

        Ok(RuntimePaths {
            boxon_bin,
            runner_bin,
        })
    }
}

fn find_sibling_boxon(names: &[&str], searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let mut dirs = Vec::new();
    if let Some(dir) = exe.parent() {
        dirs.push(dir.to_path_buf());
        if let Some(parent) = dir.parent() {
            let sibling_bin = parent.join("bin");
            if sibling_bin.is_dir() {
                dirs.push(sibling_bin);
            }
        }
    }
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

fn find_steam_proton(searched: &mut Vec<PathBuf>) -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        let home = PathBuf::from(home);
        roots.push(home.join(".local/share/Steam/steamapps/common"));
        roots.push(home.join(".steam/steam/steamapps/common"));
        roots.push(home.join(".steam/root/steamapps/common"));
        roots.push(home.join(".steam/root/compatibilitytools.d"));
    }
    roots.push(PathBuf::from("/usr/share/steam/compatibilitytools.d"));
    find_proton_under_roots(&roots, searched)
}

pub(crate) fn find_proton_under_roots(
    roots: &[PathBuf],
    searched: &mut Vec<PathBuf>,
) -> Option<PathBuf> {
    let mut candidates = Vec::new();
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
                candidates.push(proton_bin);
            }
        }
    }
    candidates.sort();
    candidates.pop()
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
#[derive(Debug, Clone, PartialEq, Eq)]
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

/// Shared stop signal and active child handle for cancelling an in-flight launch or warm step.
#[derive(Debug, Default)]
pub struct LaunchController {
    stop_requested: AtomicBool,
    active_child: Mutex<Option<Child>>,
}

impl LaunchController {
    /// Clears any prior stop request before starting a new child process.
    pub fn reset(&self) {
        self.stop_requested.store(false, Ordering::Release);
    }

    /// Returns whether cancellation has been requested.
    pub fn is_stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    /// Requests cancellation and terminates the active child process if one is running.
    pub fn request_stop(&self) {
        self.stop_requested.store(true, Ordering::Release);
        if let Ok(mut guard) = self.active_child.lock()
            && let Some(ref mut child) = *guard
        {
            let _ = child.kill();
        }
    }
}

/// Pre-computed warm + launch invocation plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPlan {
    pub warm_cmd: Option<Vec<String>>,
    pub run_cmd: Vec<String>,
    pub env: Vec<(String, String)>,
}

impl LaunchPlan {
    /// Builds one-click shader-cache warm and execution commands for `exe_path`.
    pub fn build_warm_and_run_commands(
        runtime: &RuntimePaths,
        exe_path: &Path,
        shaders_dir: Option<&Path>,
        cfg: &EffectiveConfig,
    ) -> Self {
        let mut prefix = Vec::new();
        if let Some(ref runner) = runtime.runner_bin {
            prefix.push(runner.display().to_string());
        }
        prefix.push(runtime.boxon_bin.display().to_string());

        let warm_cmd = shaders_dir.map(|sdir| {
            let mut cmd = prefix.clone();
            cmd.push("translate".to_owned());
            cmd.push(sdir.display().to_string());
            cmd.push("--cache".to_owned());
            if !cfg.cache_dir.is_empty() {
                cmd.push("--cache-dir".to_owned());
                cmd.push(cfg.cache_dir.clone());
            }
            cmd
        });

        let mut run_cmd = prefix;
        run_cmd.push("run".to_owned());
        run_cmd.push(exe_path.display().to_string());
        run_cmd.push("--execute".to_owned());
        if !cfg.extra_args.is_empty() {
            run_cmd.push("--".to_owned());
            run_cmd.extend(cfg.extra_args.iter().cloned());
        }

        let mut env = vec![
            ("BOXON_BACKEND".to_owned(), cfg.backend.clone()),
            ("BOXON_CONSOLE".to_owned(), cfg.console_profile.clone()),
            (
                "BOXON_RENDER_SCALE".to_owned(),
                format!("{:.2}", cfg.render_scale),
            ),
            ("BOXON_FPS_LIMIT".to_owned(), cfg.fps_limit.to_string()),
        ];
        if !cfg.gpu_selector.is_empty() {
            env.push(("BOXON_GPU".to_owned(), cfg.gpu_selector.clone()));
        }
        if !cfg.cache_dir.is_empty() {
            env.push(("BOXON_CACHE_DIR".to_owned(), cfg.cache_dir.clone()));
        }
        if !cfg.data_dir.is_empty() {
            env.push(("BOXON_DATA_DIR".to_owned(), cfg.data_dir.clone()));
        }

        Self {
            warm_cmd,
            run_cmd,
            env,
        }
    }
}

/// Runs a child process in isolation; child crashes or non-zero exits surface as [`LaunchStatus::Failed`].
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
pub fn run_isolated_child_with_output(
    program: &Path,
    args: &[&str],
    env: &[(String, String)],
    cwd: Option<&Path>,
    ctrl: &LaunchController,
) -> (LaunchStatus, String) {
    if ctrl.is_stop_requested() {
        return (LaunchStatus::Stopped, String::new());
    }
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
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

    let stdout_handle = child.stdout.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = pipe.read_to_string(&mut buf);
            buf
        })
    });

    let stderr_handle = child.stderr.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = pipe.read_to_string(&mut buf);
            buf
        })
    });

    *ctrl.active_child.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);

    let exit_status = loop {
        let exited = {
            let mut guard = ctrl.active_child.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref mut c) = *guard else {
                break None;
            };
            if ctrl.is_stop_requested() {
                let _ = c.kill();
                let _ = c.wait();
                *guard = None;
                let stdout = stdout_handle
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                return (LaunchStatus::Stopped, stdout);
            }
            match c.try_wait() {
                Ok(Some(st)) => {
                    *guard = None;
                    Some(Ok(st))
                }
                Ok(None) => None,
                Err(e) => {
                    *guard = None;
                    Some(Err(e))
                }
            }
        };
        if let Some(res) = exited {
            break Some(res);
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
        Some(Ok(st)) if st.success() => LaunchStatus::Exited(0),
        Some(Ok(st)) => {
            let code = st.code().unwrap_or(-1);
            let detail = stderr.trim();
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn runner_warm_command_and_child_crash_isolation() {
        let rt = RuntimePaths {
            boxon_bin: PathBuf::from("boxon.exe"),
            runner_bin: Some(PathBuf::from("wine")),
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

        #[cfg(unix)]
        let status = run_isolated_child(Path::new("sh"), &["-c", "exit 42"], &[], None);
        #[cfg(windows)]
        let status = run_isolated_child(Path::new("cmd"), &["/C", "exit 42"], &[], None);

        match status {
            LaunchStatus::Failed(msg) => assert!(msg.contains("42"), "unexpected msg: {msg}"),
            other => panic!("expected LaunchStatus::Failed, got {other:?}"),
        }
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
            let existing = std::env::current_exe().unwrap();
            let bogus_wine = PathBuf::from("/nonexistent-wine-dir-check/proton");
            let werr = RuntimeProbe::find_runtime(Some(&existing), Some(&bogus_wine))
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
        let found = find_boxon_in_dirs(&[app_dir.clone()], &["boxon.exe", "boxon"], &mut searched)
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
}

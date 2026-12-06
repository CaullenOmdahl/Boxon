//! Runtime binary probing, warm-and-launch command generation, and isolated child execution.

use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::config::EffectiveConfig;

/// Actionable error surfaced when `boxon` or the host Wine/Proton runtime cannot be located.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    MissingRuntime {
        component: String,
        searched: Vec<PathBuf>,
        hint: String,
    },
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRuntime {
                component,
                searched,
                hint,
            } => write!(
                f,
                "Missing {component} runtime (searched {:?}). {hint}",
                searched
            ),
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

/// Probes configured overrides and system `PATH` for Boxon and Wine/Proton runtimes.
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
                    hint: "Set a valid Boxon executable path in Settings or rebuild with `cargo build --release -p boxon`.".to_owned(),
                });
            }
        } else {
            let names: &[&str] = if cfg!(windows) {
                &["boxon.exe"]
            } else {
                &["boxon.exe", "boxon"]
            };
            find_in_path(names, &mut searched_boxon).ok_or_else(|| RuntimeError::MissingRuntime {
                component: "boxon".to_owned(),
                searched: searched_boxon,
                hint: "Install Boxon or add its binary directory to PATH / Settings.".to_owned(),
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
                    hint: "Configure a valid Wine or Proton runner path in Settings or install Wine 9+/Proton.".to_owned(),
                });
            }
        } else if boxon_bin
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        {
            let mut searched_wine = Vec::new();
            let wine = find_in_path(&["proton", "wine64", "wine"], &mut searched_wine)
                .ok_or_else(|| RuntimeError::MissingRuntime {
                    component: "Wine/Proton".to_owned(),
                    searched: searched_wine,
                    hint: "Install Wine or Steam Proton and configure its binary path in Settings.".to_owned(),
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
    Exited(i32),
    Failed(String),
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
    let mut cmd = Command::new(program);
    cmd.args(args);
    for (k, v) in env {
        cmd.env(k, v);
    }
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    match cmd.output() {
        Ok(out) => {
            if out.status.success() {
                LaunchStatus::Exited(0)
            } else {
                let code = out.status.code().unwrap_or(-1);
                let stderr = String::from_utf8_lossy(&out.stderr);
                let detail = stderr.trim();
                if detail.is_empty() {
                    LaunchStatus::Failed(format!("child exited with code {code}"))
                } else {
                    LaunchStatus::Failed(format!("child exited with code {code}: {detail}"))
                }
            }
        }
        Err(e) => LaunchStatus::Failed(format!("failed to spawn {}: {e}", program.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

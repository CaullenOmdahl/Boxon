//! Where the user's files live.
//!
//! Resolution order for each value: `BOXON_*` environment variable,
//! then the config file (`BOXON_CONFIG`, `./boxon.toml`),
//! then the default. See `boxon.example.toml` at the repository root.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// Path to the user's D3D12.X target binary / custom software directory.
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data. Always outside the repository.
    pub cache_dir: PathBuf,
    /// Persistent local storage written by target workloads. Never
    /// inside the cache, which may be deleted at any time.
    pub data_dir: PathBuf,
    /// Additional target binaries / homebrew test workloads used to exercise platform-level code.
    pub test_titles: Vec<PathBuf>,
    /// The GPU the direct Vulkan engine runs on (`BOXON_GPU`, else `[gpu] device`); None: its default.
    pub gpu: Option<GpuSetting>,
    /// The config file that was read, if any.
    pub source: Option<PathBuf>,
}

/// A GPU named by the user. The engine's unix side parses and matches it (greenfield/umem/src/gpusel.rs,
/// docs/gpu-selection.md): a PCI address (`pci:0000:03:00.0`), a device UUID (`uuid:...`) or a piece of
/// the device name (`name:780M`); `auto` is the default rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSetting {
    pub selector: String,
    /// Where it was set: `BOXON_GPU` or `config file`.
    pub from: &'static str,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
    #[serde(default)]
    gpu: FileGpu,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileGpu {
    device: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
}

impl Config {
    /// Loads configuration from the environment and the config file.
    pub fn load() -> Result<Self> {
        let explicit = std::env::var_os("BOXON_CONFIG")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let path = explicit.clone().unwrap_or_else(|| PathBuf::from("boxon.toml"));
        let file = if path.is_file() {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            Some((path, text))
        } else if let Some(p) = explicit {
            anyhow::bail!(
                "BOXON_CONFIG points at {}, which does not exist",
                p.display()
            );
        } else {
            None
        };
        let (source, parsed) = match file {
            Some((path, text)) => {
                let parsed: FileConfig =
                    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
                (Some(path), parsed)
            }
            None => (None, FileConfig::default()),
        };
        let env = |k: &str| {
            let suffix = k.strip_prefix("BOXON_").unwrap_or(k);
            std::env::var_os(format!("BOXON_{suffix}")).filter(|v| !v.is_empty())
        };
        let mut cfg = Self::resolve(parsed.paths, source, env)?;
        cfg.gpu = resolve_gpu(parsed.gpu.device, env);
        Ok(cfg)
    }

    fn resolve(
        file: FilePaths,
        source: Option<PathBuf>,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let env_pair = |suffix: &str| env(&format!("BOXON_{suffix}")).filter(|v| !v.is_empty());
        let env_path = |suffix: &str| env_pair(suffix).and_then(clean_env_path);
        let test_titles = match env_pair("TEST_TITLES") {
            Some(v) => std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect(),
            None => file.test_titles,
        };
        let cache_dir = env_path("CACHE_DIR")
            .or(file.cache_dir)
            .map_or_else(|| default_dir("cache"), Ok)?;
        let data_dir = env_path("DATA_DIR")
            .or(file.data_dir)
            .map_or_else(|| default_dir("data"), Ok)?;
        Ok(Config {
            game_dir: env_path("GAME_DIR").or(file.game_dir),
            cache_dir,
            data_dir,
            test_titles,
            gpu: None,
            source,
        })
    }

    /// The target software directory, or a helpful error if it is not configured.
    pub fn require_game_dir(&self) -> Result<&Path> {
        self.game_dir.as_deref().context(
            "no target software directory configured: set BOXON_GAME_DIR or \
             [paths].game_dir in boxon.toml (see boxon.example.toml)",
        )
    }

    /// Returns `<cache>/<sub>`, creating it, after checking the asset policy.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking the asset policy.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

/// Trims whitespace and strips matching surrounding `"..."` or `'...'` quotes
/// from UTF-8 environment path values; empty/blank values become `None`.
/// Non-UTF-8 `OsString` values pass through unchanged.
fn clean_env_path(v: std::ffi::OsString) -> Option<PathBuf> {
    if v.is_empty() {
        return None;
    }
    let Some(raw) = v.to_str() else {
        return Some(PathBuf::from(v));
    };
    let mut s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s = s[1..s.len() - 1].trim();
    }
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

/// `BOXON_GPU`, else the file's `[gpu] device`; blanks are unset.
fn resolve_gpu(
    file: Option<String>,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<GpuSetting> {
    let set = |v: String| Some(v.trim().to_owned()).filter(|v| !v.is_empty());
    if let Some(selector) = env("BOXON_GPU").and_then(|v| set(v.to_string_lossy().into_owned())) {
        return Some(GpuSetting {
            selector,
            from: "BOXON_GPU",
        });
    }
    file.and_then(set).map(|selector| GpuSetting {
        selector,
        from: "config file",
    })
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// The default persistent data (save) directory: the one [`Config::load`] uses when neither
/// `BOXON_DATA_DIR` nor `[paths].data_dir` is set. The launcher, the CLI and the title's Wine
/// run (`BOXON_DATA_DIR`) all take it from here so they agree on one location
/// (`$XDG_DATA_HOME/boxon/data`, else `~/.local/share/boxon/data`).
pub fn default_data_dir() -> Result<PathBuf> {
    default_dir("data")
}

/// Default per-user directory for `"data"` or `"cache"`:
/// - Windows/Proton (`LOCALAPPDATA` set): `%LOCALAPPDATA%\Boxon\<name>`.
/// - Linux: `$XDG_DATA_HOME/boxon/data` (else `$HOME/.local/share/boxon/data`)
///   and `$XDG_CACHE_HOME/boxon/cache` (else `$HOME/.cache/boxon/cache`).
///
/// For `"data"`, if the primary directory does not exist yet, an existing
/// legacy `victory/data` directory is reused so existing saves continue working.
/// For `"cache"`, the primary `Boxon/cache` / `boxon/cache` path is always
/// returned (read-only legacy fallback lives in `boxon-pipeline::Cache`).
fn default_dir(name: &str) -> Result<PathBuf> {
    default_dir_with(name, |k| std::env::var_os(k).filter(|v| !v.is_empty()))
}

fn default_dir_with(
    name: &str,
    env: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Result<PathBuf> {
    let non_empty = |k: &str| env(k).filter(|v| !v.is_empty());
    if let Some(local) = non_empty("LOCALAPPDATA") {
        let base = PathBuf::from(local);
        let primary = base.join("Boxon").join(name);
        if name == "data" && !primary.exists() {
            let legacy = base.join("victory").join("data");
            if legacy.exists() {
                return Ok(legacy);
            }
        }
        return Ok(primary);
    }
    if name == "data" {
        let xdg_data = non_empty("XDG_DATA_HOME").map(PathBuf::from);
        let home = non_empty("HOME").map(PathBuf::from);
        let primary = match (&xdg_data, &home) {
            (Some(data), _) => data.join("boxon").join("data"),
            (None, Some(h)) => h.join(".local").join("share").join("boxon").join("data"),
            (None, None) => anyhow::bail!(
                "cannot determine a user directory; set BOXON_CACHE_DIR and BOXON_DATA_DIR"
            ),
        };
        if !primary.exists() {
            let mut legacy_candidates = Vec::new();
            if let Some(data) = &xdg_data {
                legacy_candidates.push(data.join("victory").join("data"));
            } else {
                if let Some(h) = &home {
                    legacy_candidates.push(h.join(".local").join("share").join("victory").join("data"));
                }
                if let Some(xdg_cache) = non_empty("XDG_CACHE_HOME").map(PathBuf::from) {
                    legacy_candidates.push(xdg_cache.join("victory").join("data"));
                }
                if let Some(h) = &home {
                    legacy_candidates.push(h.join(".cache").join("victory").join("data"));
                }
            }
            if let Some(found) = legacy_candidates.into_iter().find(|p| p.exists()) {
                return Ok(found);
            }
        }
        return Ok(primary);
    }
    let primary = if let Some(xdg_cache) = non_empty("XDG_CACHE_HOME") {
        PathBuf::from(xdg_cache).join("boxon").join(name)
    } else if let Some(home) = non_empty("HOME") {
        PathBuf::from(home).join(".cache").join("boxon").join(name)
    } else {
        anyhow::bail!("cannot determine a user directory; set BOXON_CACHE_DIR and BOXON_DATA_DIR");
    };
    Ok(primary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    #[test]
    fn environment_overrides_file() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            cache_dir: Some("cache-from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "BOXON_GAME_DIR").then(|| OsString::from("from-env"));
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-env"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache-from-file"));
    }

    #[test]
    fn empty_env_values_are_ignored() {
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| (k == "BOXON_GAME_DIR").then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-file"));
    }

    #[test]
    fn empty_test_titles_env_is_ignored() {
        let file = FilePaths {
            test_titles: vec!["from-file".into()],
            ..Default::default()
        };
        let env = |k: &str| (k == "BOXON_TEST_TITLES").then(OsString::new);
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.test_titles, vec![PathBuf::from("from-file")]);
    }

    #[test]
    fn test_titles_env_splits_paths() {
        let value = std::env::join_paths(["first", "second"]).unwrap();
        let file = FilePaths::default();
        let env = |k: &str| (k == "BOXON_TEST_TITLES").then(|| value.clone());
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../../boxon.example.toml");
        let parsed: FileConfig = toml::from_str(text).unwrap();
        assert!(parsed.paths.game_dir.is_some());
        // The [gpu] example, uncommented, parses too.
        let gpu = text
            .replace("# [gpu]", "[gpu]")
            .replace("# device = ", "device = ");
        let parsed: FileConfig = toml::from_str(&gpu).unwrap();
        assert_eq!(parsed.gpu.device.as_deref(), Some("pci:0000:03:00.0"));
    }

    #[test]
    fn gpu_setting_env_overrides_file_and_blanks_are_unset() {
        let file = || Some("name:780M".to_owned());
        let none = |_: &str| None;
        assert_eq!(
            resolve_gpu(file(), none),
            Some(GpuSetting {
                selector: "name:780M".into(),
                from: "config file"
            })
        );
        let env = |k: &str| (k == "BOXON_GPU").then(|| OsString::from(" pci:0000:03:00.0 "));
        assert_eq!(
            resolve_gpu(file(), env),
            Some(GpuSetting {
                selector: "pci:0000:03:00.0".into(),
                from: "BOXON_GPU"
            })
        );
        let blank = |k: &str| (k == "BOXON_GPU").then(|| OsString::from("  "));
        assert_eq!(resolve_gpu(file(), blank).unwrap().from, "config file");
        assert_eq!(resolve_gpu(Some("   ".into()), none), None);
        assert_eq!(resolve_gpu(None, none), None);
    }

    #[test]
    fn unknown_gpu_keys_are_refused() {
        assert!(toml::from_str::<FileConfig>("[gpu]\nindex = 1\n").is_err());
    }

    #[test]
    fn cache_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        let cfg = Config {
            cache_dir: inside,
            ..Default::default()
        };
        assert!(cfg.cache_subdir("x").is_err());
    }

    #[test]
    fn data_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let cfg = Config {
            data_dir: inside,
            ..Default::default()
        };
        assert!(cfg.data_subdir("x").is_err());
    }

    #[test]
    fn default_dir_uses_localappdata_when_set_and_reuses_legacy_data_only() {
        let tmp = tempfile::tempdir().unwrap();
        let local = tmp.path().join("Local");
        std::fs::create_dir_all(local.join("victory/data")).unwrap();
        std::fs::create_dir_all(local.join("victory/cache")).unwrap();
        let env = |k: &str| match k {
            "LOCALAPPDATA" => Some(local.as_os_str().to_owned()),
            "HOME" => Some(OsString::from("/ignored-home")),
            _ => None,
        };
        assert_eq!(
            default_dir_with("data", env).unwrap(),
            local.join("victory").join("data")
        );
        assert_eq!(
            default_dir_with("cache", env).unwrap(),
            local.join("Boxon").join("cache")
        );

        std::fs::create_dir_all(local.join("Boxon/data")).unwrap();
        assert_eq!(
            default_dir_with("data", env).unwrap(),
            local.join("Boxon").join("data")
        );
    }

    #[test]
    fn launcher_and_cli_share_one_default_data_dir() {
        // The launcher asks `default_data_dir`; the CLI (`Config::load`) resolves its default
        // the same way, so saves are never split between two directories.
        let cli = Config::resolve(FilePaths::default(), None, |_| None)
            .ok()
            .map(|c| c.data_dir);
        assert_eq!(default_data_dir().ok(), cli);
        if let Ok(dir) = default_data_dir() {
            assert!(
                dir.ends_with("data") || dir.ends_with("Boxon/data") || dir.ends_with("victory/data"),
                "{}",
                dir.display()
            );
        }
    }

    #[test]
    fn default_dir_linux_xdg_and_legacy_data_fallbacks() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        std::fs::create_dir_all(&home).unwrap();
        let empty_local_env = |k: &str| match k {
            "LOCALAPPDATA" => None,
            "HOME" => Some(home.as_os_str().to_owned()),
            _ => None,
        };
        assert_eq!(
            default_dir_with("data", empty_local_env).unwrap(),
            home.join(".local/share/boxon/data")
        );
        assert_eq!(
            default_dir_with("cache", empty_local_env).unwrap(),
            home.join(".cache/boxon/cache")
        );

        // Legacy ~/.cache/victory/data is reused when ~/.local/share/boxon/data is absent.
        std::fs::create_dir_all(home.join(".cache/victory/data")).unwrap();
        assert_eq!(
            default_dir_with("data", empty_local_env).unwrap(),
            home.join(".cache/victory/data")
        );

        // Legacy ~/.local/share/victory/data takes priority over ~/.cache/victory/data.
        std::fs::create_dir_all(home.join(".local/share/victory/data")).unwrap();
        assert_eq!(
            default_dir_with("data", empty_local_env).unwrap(),
            home.join(".local/share/victory/data")
        );

        // Cache never falls back to legacy victory/cache in config.rs.
        std::fs::create_dir_all(home.join(".cache/victory/cache")).unwrap();
        assert_eq!(
            default_dir_with("cache", empty_local_env).unwrap(),
            home.join(".cache/boxon/cache")
        );

        // XDG overrides take precedence over HOME defaults.
        let xdg_data = tmp.path().join("xdg-data");
        let xdg_cache = tmp.path().join("xdg-cache");
        std::fs::create_dir_all(xdg_cache.join("victory/data")).unwrap();
        let xdg_env = |k: &str| match k {
            "XDG_DATA_HOME" => Some(xdg_data.as_os_str().to_owned()),
            "XDG_CACHE_HOME" => Some(xdg_cache.as_os_str().to_owned()),
            "HOME" => Some(home.as_os_str().to_owned()),
            _ => None,
        };
        assert_eq!(
            default_dir_with("data", xdg_env).unwrap(),
            xdg_data.join("boxon/data")
        );
        assert_eq!(
            default_dir_with("cache", xdg_env).unwrap(),
            xdg_cache.join("boxon/cache")
        );

        // Explicit XDG_DATA_HOME reuses xdg_data/victory/data when present, ignoring HOME/XDG_CACHE_HOME.
        std::fs::create_dir_all(xdg_data.join("victory/data")).unwrap();
        assert_eq!(
            default_dir_with("data", xdg_env).unwrap(),
            xdg_data.join("victory/data")
        );

        // Empty LOCALAPPDATA, XDG_DATA_HOME, and XDG_CACHE_HOME fall back to HOME.
        let empty_overrides = |k: &str| match k {
            "LOCALAPPDATA" | "XDG_DATA_HOME" | "XDG_CACHE_HOME" => Some(OsString::new()),
            "HOME" => Some(home.as_os_str().to_owned()),
            _ => None,
        };
        assert_eq!(
            default_dir_with("data", empty_overrides).unwrap(),
            home.join(".local/share/victory/data")
        );
        assert_eq!(
            default_dir_with("cache", empty_overrides).unwrap(),
            home.join(".cache/boxon/cache")
        );

        // All empty or unset bails cleanly.
        assert!(default_dir_with("data", |_| Some(OsString::new())).is_err());
        assert!(default_dir_with("cache", |_| Some(OsString::new())).is_err());
    }

    #[test]
    fn clean_env_path_unquotes_trims_and_preserves_non_utf8() {
        assert_eq!(
            clean_env_path(OsString::from("\"/path/with spaces\"")),
            Some(PathBuf::from("/path/with spaces"))
        );
        assert_eq!(
            clean_env_path(OsString::from("'/quoted'")),
            Some(PathBuf::from("/quoted"))
        );
        assert_eq!(clean_env_path(OsString::from("  \"\"  ")), None);
        assert_eq!(clean_env_path(OsString::from("   ")), None);
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let raw = OsString::from_vec(vec![b'/', b't', b'm', b'p', b'/', 0xff, b'a']);
            assert_eq!(clean_env_path(raw.clone()), Some(PathBuf::from(raw)));
        }
    }
}

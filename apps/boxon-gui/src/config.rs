//! Global launcher settings and per-title override inheritance.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Default runtime configuration shared across all discovered titles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalConfig {
    pub library_root: String,
    pub runtime_path: String,
    pub wine_path: String,
    pub backend: String,
    pub console_profile: String,
    pub gpu_selector: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    pub cache_dir: String,
    pub data_dir: String,
    pub dark_theme: bool,
    pub setup_completed: bool,
    pub developer_mode: bool,
    pub extra_args: Vec<String>,
}

impl Default for GlobalConfig {
    fn default() -> Self {
        Self {
            library_root: String::new(),
            runtime_path: String::new(),
            wine_path: String::new(),
            backend: "vulkan".to_owned(),
            console_profile: "series-x".to_owned(),
            gpu_selector: String::new(),
            render_scale: 1.0,
            fps_limit: 60,
            cache_dir: String::new(),
            data_dir: String::new(),
            dark_theme: true,
            setup_completed: false,
            developer_mode: false,
            extra_args: Vec::new(),
        }
    }
}

/// Optional per-title overrides layered over [`GlobalConfig`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TitleOverrideConfig {
    pub backend: Option<String>,
    pub console_profile: Option<String>,
    pub render_scale: Option<f32>,
    pub fps_limit: Option<u32>,
    pub cache_dir: Option<String>,
    pub data_dir: Option<String>,
    pub extra_args: Option<Vec<String>>,
}

/// Resolved launch configuration computed from global defaults and per-title overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveConfig {
    pub backend: String,
    pub console_profile: String,
    pub gpu_selector: String,
    pub render_scale: f32,
    pub fps_limit: u32,
    pub cache_dir: String,
    pub data_dir: String,
    pub extra_args: Vec<String>,
}

impl EffectiveConfig {
    /// Resolves effective runtime settings, letting non-empty per-title overrides win over global values.
    pub fn resolve(global: &GlobalConfig, per_title: Option<&TitleOverrideConfig>) -> Self {
        let ov = per_title.cloned().unwrap_or_default();
        Self {
            backend: ov.backend.unwrap_or_else(|| global.backend.clone()),
            console_profile: ov
                .console_profile
                .unwrap_or_else(|| global.console_profile.clone()),
            gpu_selector: global.gpu_selector.clone(),
            render_scale: ov.render_scale.unwrap_or(global.render_scale).clamp(0.5, 1.0),
            fps_limit: ov.fps_limit.unwrap_or(global.fps_limit),
            cache_dir: ov.cache_dir.unwrap_or_else(|| global.cache_dir.clone()),
            data_dir: ov.data_dir.unwrap_or_else(|| global.data_dir.clone()),
            extra_args: ov.extra_args.unwrap_or_else(|| global.extra_args.clone()),
        }
    }
}

/// Loads [`GlobalConfig`] from TOML, returning defaults if the file is absent.
pub fn load_global_config(path: &Path) -> Result<GlobalConfig> {
    match std::fs::read_to_string(path) {
        Ok(text) => toml::from_str(&text)
            .with_context(|| format!("parsing global config {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(GlobalConfig::default()),
        Err(e) => Err(e).with_context(|| format!("reading global config {}", path.display())),
    }
}

/// Atomically writes [`GlobalConfig`] as TOML.
pub fn save_global_config(path: &Path, cfg: &GlobalConfig) -> Result<()> {
    write_toml_atomic(path, cfg)
}

/// Loads per-title overrides for `title_id` from `<dir>/<TITLE_ID>.toml`.
pub fn load_title_override(dir: &Path, title_id: &str) -> Result<TitleOverrideConfig> {
    let path = dir.join(format!("{title_id}.toml"));
    match std::fs::read_to_string(&path) {
        Ok(text) => toml::from_str(&text)
            .with_context(|| format!("parsing title override {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(TitleOverrideConfig::default()),
        Err(e) => Err(e).with_context(|| format!("reading title override {}", path.display())),
    }
}

/// Atomically writes per-title overrides for `title_id` into `<dir>/<TITLE_ID>.toml`.
pub fn save_title_override(dir: &Path, title_id: &str, ov: &TitleOverrideConfig) -> Result<()> {
    let path = dir.join(format!("{title_id}.toml"));
    write_toml_atomic(&path, ov)
}

/// Deletes any saved per-title override file so `title_id` inherits global defaults again.
pub fn reset_title_override(dir: &Path, title_id: &str) -> Result<()> {
    let path = dir.join(format!("{title_id}.toml"));
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("removing title override {}", path.display())),
    }
}

fn write_toml_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let text = toml::to_string_pretty(value)?;
    let tmp = path.with_extension(format!("toml.tmp.{}", std::process::id()));
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, path))
        .with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inheritance_global_defaults_and_per_title_overrides_and_reset() {
        let dir = tempfile::tempdir().unwrap();
        let global_path = dir.path().join("boxon-gui.toml");
        let titles_dir = dir.path().join("titles");

        let global = GlobalConfig {
            backend: "vulkan".to_owned(),
            console_profile: "series-x".to_owned(),
            render_scale: 0.85,
            fps_limit: 60,
            extra_args: vec!["--global-flag".to_owned()],
            ..GlobalConfig::default()
        };
        save_global_config(&global_path, &global).unwrap();
        let loaded_global = load_global_config(&global_path).unwrap();
        assert_eq!(loaded_global, global);

        let ov = TitleOverrideConfig {
            fps_limit: Some(120),
            console_profile: Some("series-s".to_owned()),
            ..TitleOverrideConfig::default()
        };
        save_title_override(&titles_dir, "CAFE1111", &ov).unwrap();
        let loaded_ov = load_title_override(&titles_dir, "CAFE1111").unwrap();

        let eff = EffectiveConfig::resolve(&loaded_global, Some(&loaded_ov));
        assert_eq!(eff.backend, "vulkan");
        assert_eq!(eff.render_scale, 0.85);
        assert_eq!(eff.fps_limit, 120);
        assert_eq!(eff.console_profile, "series-s");
        assert_eq!(eff.extra_args, vec!["--global-flag"]);

        reset_title_override(&titles_dir, "CAFE1111").unwrap();
        let after_reset = load_title_override(&titles_dir, "CAFE1111").unwrap();
        let eff_reset = EffectiveConfig::resolve(&loaded_global, Some(&after_reset));
        assert_eq!(eff_reset.fps_limit, 60);
        assert_eq!(eff_reset.console_profile, "series-x");
    }
}

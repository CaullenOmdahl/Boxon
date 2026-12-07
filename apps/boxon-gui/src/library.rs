//! Library discovery for `MicrosoftGame.config` packages and executable entrypoints.

use std::path::{Path, PathBuf};

use boxon_formats::manifest::GameManifest;
use serde::Serialize;
use walkdir::WalkDir;

/// One valid discovered title entry in a library directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TitleEntry {
    pub title_id: String,
    pub display_name: String,
    pub version: String,
    pub root_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub executable: Option<PathBuf>,
    pub splash_image: Option<PathBuf>,
    pub cover_image: Option<PathBuf>,
    pub warnings: Vec<String>,
}

/// Result of scanning a library directory, isolating malformed manifests cleanly.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct DiscoveryReport {
    pub entries: Vec<TitleEntry>,
    pub skipped: Vec<(PathBuf, String)>,
}

fn validate_manifest_xml(text: &str) -> Result<(), String> {
    let trimmed = text.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Err("empty MicrosoftGame.config".to_owned());
    }
    if !trimmed.contains("<Game") || !trimmed.contains("</Game>") {
        return Err("malformed MicrosoftGame.config: missing balanced <Game>...</Game>".to_owned());
    }
    let open_angles = trimmed.bytes().filter(|&b| b == b'<').count();
    let close_angles = trimmed.bytes().filter(|&b| b == b'>').count();
    if open_angles == 0 || open_angles != close_angles {
        return Err("malformed XML tag syntax in MicrosoftGame.config".to_owned());
    }
    Ok(())
}

/// Scans `root` (up to depth 3) for `MicrosoftGame.config` manifests without panicking on corrupt data.
pub fn discover_library(root: &Path) -> DiscoveryReport {
    let mut report = DiscoveryReport::default();
    if !root.is_dir() {
        if !root.as_os_str().is_empty() {
            report.skipped.push((
                root.to_path_buf(),
                "library directory does not exist or is not a directory".to_owned(),
            ));
        }
        return report;
    }

    for entry in WalkDir::new(root)
        .max_depth(3)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let Some(fname) = entry.file_name().to_str() else {
            continue;
        };
        if !fname.eq_ignore_ascii_case("MicrosoftGame.config") {
            continue;
        }
        let manifest_path = entry.path().to_path_buf();
        let raw = match std::fs::read_to_string(&manifest_path) {
            Ok(s) => s,
            Err(e) => {
                report.skipped.push((manifest_path, format!("read error: {e}")));
                continue;
            }
        };
        if let Err(reason) = validate_manifest_xml(&raw) {
            report.skipped.push((manifest_path, reason));
            continue;
        }

        let parsed = GameManifest::parse(&raw);
        if parsed.title_id == 0 {
            report.skipped.push((
                manifest_path,
                "missing or zero <TitleId> in MicrosoftGame.config".to_owned(),
            ));
            continue;
        }

        let root_dir = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let mut warnings = Vec::new();
        let executable = parsed
            .executables
            .first()
            .map(|e| root_dir.join(e.name.replace('\\', "/")))
            .filter(|p| {
                let exists = p.is_file();
                if !exists {
                    warnings.push(format!("declared executable not found: {}", p.display()));
                }
                exists
            });

        let display_name = if !parsed.visuals.default_display_name.is_empty() {
            parsed.visuals.default_display_name.clone()
        } else if !parsed.identity.name.is_empty() {
            parsed.identity.name.clone()
        } else {
            format!("{:08X}", parsed.title_id)
        };

        let splash_image = find_first_image(
            &root_dir,
            &[
                parsed.visuals.splash_screen_image.as_str(),
                "xbs_splash.png",
                "SplashScreenImage.png",
                "splash.png",
            ],
        );
        let cover_image = find_first_image(
            &root_dir,
            &[
                "xbs_logo_480.png",
                parsed.visuals.square_150x150_logo.as_str(),
                parsed.visuals.store_logo.as_str(),
                "xbs_logo_150.png",
                "xbs_logo_store.png",
            ],
        );

        report.entries.push(TitleEntry {
            title_id: format!("{:08X}", parsed.title_id),
            display_name,
            version: parsed.identity.version,
            root_dir,
            manifest_path,
            executable,
            splash_image,
            cover_image,
            warnings,
        });
    }

    report
        .entries
        .sort_by(|a, b| a.display_name.cmp(&b.display_name).then(a.title_id.cmp(&b.title_id)));
    report
}

fn find_first_image(root_dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    for raw in candidates {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let candidate = root_dir.join(trimmed.replace('\\', "/"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_scans_library_titles_and_ignores_unrelated() {
        if let Some(ext_lib) = std::env::var_os("BOXON_TEST_LIBRARY") {
            let report = discover_library(Path::new(&ext_lib));
            assert!(report.skipped.is_empty(), "unexpected skipped: {:?}", report.skipped);
            assert!(
                report.entries.len() >= 2,
                "expected at least 2 titles in BOXON_TEST_LIBRARY, got {:?}",
                report.entries
            );
            assert!(report.entries.iter().any(|e| e.title_id == "CAFE1111"));
            assert!(report.entries.iter().any(|e| e.title_id == "BEEF2222"));
            assert!(report.entries.iter().all(|e| e.executable.is_some()));
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        for (tid, name) in [("CAFE1111", "Title One"), ("BEEF2222", "Title Two")] {
            let sub = dir.path().join(tid);
            std::fs::create_dir_all(&sub).unwrap();
            let xml = format!(
                "<Game configVersion=\"0\"><Identity Name=\"{tid}\" Version=\"1.0.0.0\"/><TitleId>{tid}</TitleId><ShellVisuals DefaultDisplayName=\"{name}\"/><ExecutableList><Executable Name=\"app.exe\"/></ExecutableList></Game>"
            );
            std::fs::write(sub.join("MicrosoftGame.config"), xml).unwrap();
            std::fs::write(sub.join("app.exe"), b"MZ").unwrap();
        }
        let unrelated = dir.path().join("unrelated");
        std::fs::create_dir_all(&unrelated).unwrap();
        std::fs::write(unrelated.join("readme.txt"), b"ignore").unwrap();

        let report = discover_library(dir.path());
        assert_eq!(report.entries.len(), 2);
        assert!(report.skipped.is_empty());
    }

    #[test]
    fn corrupt_or_empty_library_dir_handled_gracefully() {
        if let Some(ext_lib) = std::env::var_os("BOXON_TEST_LIBRARY") {
            let report = discover_library(Path::new(&ext_lib));
            assert!(
                !report.skipped.is_empty(),
                "expected corrupt manifest to be skipped gracefully"
            );
            assert!(report.entries.is_empty());
            return;
        }

        let empty = tempfile::tempdir().unwrap();
        let rep_empty = discover_library(empty.path());
        assert!(rep_empty.entries.is_empty());
        assert!(rep_empty.skipped.is_empty());

        let sub = empty.path().join("BAD00001");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join("MicrosoftGame.config"), "<Game><TitleId>BAD").unwrap();
        let rep_corrupt = discover_library(empty.path());
        assert!(rep_corrupt.entries.is_empty());
        assert_eq!(rep_corrupt.skipped.len(), 1);

        let missing = empty.path().join("nonexistent");
        let rep_missing = discover_library(&missing);
        assert!(rep_missing.entries.is_empty());
        assert_eq!(rep_missing.skipped.len(), 1);
    }
}

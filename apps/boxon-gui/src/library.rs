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
        let canonical_root = root_dir.canonicalize().ok();
        // INVARIANT (#538): Resolve `<Executable Name="...">` through `resolve_contained_file`
        // so manifests cannot escape `root_dir` via `..`, absolute paths, or external symlinks,
        // and casing differences resolve cleanly on case-sensitive Linux filesystems.
        let executable = parsed.executables.first().and_then(|e| {
            let normalized = e.name.trim().replace('\\', "/");
            let found = resolve_contained_file(&root_dir, canonical_root.as_deref(), &normalized);
            if found.is_none() {
                warnings.push(format!(
                    "declared executable not found or outside title folder: {}",
                    e.name
                ));
            }
            found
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
                parsed.visuals.square_480x480_logo.as_str(),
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

/// GDK MRT scale qualifiers tried in descending resolution order when an exact manifest image path
/// does not exist on disk (#358).
const MRT_SCALE_SUFFIXES: &[&str] = &[
    ".scale-400",
    ".scale-200",
    ".scale-150",
    ".scale-125",
    ".scale-100",
];

// INVARIANT (#358): `find_first_image` never escapes `TitleEntry.root_dir` (rejecting `..`,
// absolute/prefixed paths, and symlinks pointing outside `root_dir`) and never panics or drops a
// valid `TitleEntry` on missing or malformed image paths.
fn find_first_image(root_dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    let canonical_root = root_dir.canonicalize().ok();
    for raw in candidates {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let normalized = trimmed.replace('\\', "/");
        if let Some(found) = resolve_contained_file(root_dir, canonical_root.as_deref(), &normalized) {
            return Some(found);
        }
        // GDK MRT scale-qualified fallback (e.g. `Assets/Logo.png` -> `Assets/Logo.scale-200.png`).
        if let Some((stem, ext)) = split_path_stem_ext(&normalized) {
            for scale in MRT_SCALE_SUFFIXES {
                let scaled = format!("{stem}{scale}.{ext}");
                if let Some(found) =
                    resolve_contained_file(root_dir, canonical_root.as_deref(), &scaled)
                {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn split_path_stem_ext(rel: &str) -> Option<(&str, &str)> {
    let slash = rel.rfind('/').map_or(0, |i| i + 1);
    let file = &rel[slash..];
    let dot = file.rfind('.')?;
    if dot == 0 || dot + 1 >= file.len() {
        return None;
    }
    Some((&rel[..slash + dot], &file[dot + 1..]))
}

fn resolve_contained_file(
    root_dir: &Path,
    canonical_root: Option<&Path>,
    rel: &str,
) -> Option<PathBuf> {
    let mut segments = Vec::new();
    for comp in Path::new(rel).components() {
        match comp {
            std::path::Component::Normal(seg) => {
                let s = seg.to_str()?;
                if s.is_empty() || s.contains('\0') {
                    return None;
                }
                segments.push(s);
            }
            std::path::Component::CurDir => {}
            // Reject absolute paths, drive prefixes, and `..` traversal components.
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => return None,
        }
    }
    if segments.is_empty() {
        return None;
    }

    // Fast path: exact match.
    let mut exact = root_dir.to_path_buf();
    for seg in &segments {
        exact.push(seg);
    }
    let resolved = if exact.is_file() {
        exact
    } else {
        resolve_case_insensitive(root_dir, &segments)?
    };

    if !resolved.is_file() {
        return None;
    }
    if let Some(canon_root) = canonical_root {
        let canon_file = resolved.canonicalize().ok()?;
        if !canon_file.starts_with(canon_root) {
            return None;
        }
    }
    Some(resolved)
}

fn resolve_case_insensitive(root_dir: &Path, segments: &[&str]) -> Option<PathBuf> {
    let mut cur = root_dir.to_path_buf();
    for (idx, seg) in segments.iter().enumerate() {
        let direct = cur.join(seg);
        if (idx + 1 < segments.len() && direct.is_dir())
            || (idx + 1 == segments.len() && direct.is_file())
        {
            cur = direct;
            continue;
        }
        let entries = std::fs::read_dir(&cur).ok()?;
        let mut matched = None;
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && name.eq_ignore_ascii_case(seg)
            {
                matched = Some(entry.path());
                break;
            }
        }
        cur = matched?;
    }
    Some(cur)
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

    #[test]
    fn artwork_discovery_prioritizes_square480_resolves_case_and_mrt_and_rejects_traversal_358() {
        let dir = tempfile::tempdir().unwrap();
        let outside_png = dir.path().join("outside.png");
        std::fs::write(&outside_png, b"PNG").unwrap();

        // 1. Square480x480Logo takes priority over xbs_logo_480.png and resolves case-insensitively.
        let t1 = dir.path().join("T1");
        std::fs::create_dir_all(t1.join("assets")).unwrap();
        std::fs::write(t1.join("assets/hero_480.png"), b"PNG480").unwrap();
        std::fs::write(t1.join("xbs_logo_480.png"), b"PNGFALLBACK").unwrap();
        std::fs::write(
            t1.join("MicrosoftGame.config"),
            "<Game configVersion=\"0\"><Identity Name=\"T1\" Version=\"1.0\"/><TitleId>AAAA1111</TitleId><ShellVisuals DefaultDisplayName=\"Alpha\" Square480x480Logo=\"ASSETS\\HERO_480.PNG\"/><ExecutableList><Executable Name=\"a.exe\"/></ExecutableList></Game>",
        )
        .unwrap();

        // 2. MRT `.scale-200` fallback resolves when the base filename is absent.
        let t2 = dir.path().join("T2");
        std::fs::create_dir_all(t2.join("Art")).unwrap();
        std::fs::write(t2.join("Art/Logo.scale-200.png"), b"PNG200").unwrap();
        std::fs::write(
            t2.join("MicrosoftGame.config"),
            "<Game configVersion=\"0\"><Identity Name=\"T2\" Version=\"1.0\"/><TitleId>BBBB2222</TitleId><ShellVisuals DefaultDisplayName=\"Beta\" Square480x480Logo=\"art\\logo.png\"/><ExecutableList><Executable Name=\"b.exe\"/></ExecutableList></Game>",
        )
        .unwrap();

        // 3. Path traversal (`../outside.png`) and absolute paths are rejected without dropping the title.
        let t3 = dir.path().join("T3");
        std::fs::create_dir_all(&t3).unwrap();
        std::fs::write(
            t3.join("MicrosoftGame.config"),
            format!(
                "<Game configVersion=\"0\"><Identity Name=\"T3\" Version=\"1.0\"/><TitleId>CCCC3333</TitleId><ShellVisuals DefaultDisplayName=\"Gamma\" Square480x480Logo=\"../outside.png\" StoreLogo=\"{}\"/><ExecutableList><Executable Name=\"c.exe\"/></ExecutableList></Game>",
                outside_png.display()
            ),
        )
        .unwrap();

        let rep = discover_library(dir.path());
        assert_eq!(rep.entries.len(), 3);
        let e1 = rep.entries.iter().find(|e| e.title_id == "AAAA1111").unwrap();
        assert_eq!(e1.cover_image.as_deref(), Some(t1.join("assets/hero_480.png").as_path()));
        let e2 = rep.entries.iter().find(|e| e.title_id == "BBBB2222").unwrap();
        assert_eq!(e2.cover_image.as_deref(), Some(t2.join("Art/Logo.scale-200.png").as_path()));
        let e3 = rep.entries.iter().find(|e| e.title_id == "CCCC3333").unwrap();
        assert_eq!(e3.cover_image, None);
    }

    #[test]
    fn discover_library_rejects_escaping_executable_and_resolves_case_insensitive_538() {
        let dir = tempfile::tempdir().unwrap();
        let outside_exe = dir.path().join("outside.exe");
        std::fs::write(&outside_exe, b"MZ").unwrap();

        // 1. Escaping `../outside.exe` must be rejected (executable = None, warning recorded).
        let t_esc = dir.path().join("title_escape");
        std::fs::create_dir_all(&t_esc).unwrap();
        std::fs::write(
            t_esc.join("MicrosoftGame.config"),
            r#"<Game><Identity Name="Escape"/><TitleId>DDDD4444</TitleId><ExecutableList><Executable Name="../outside.exe"/></ExecutableList></Game>"#,
        )
        .unwrap();

        // 2. Case-insensitive match (`Bin/Game.EXE` vs `bin/game.exe`) resolves on Linux ext4.
        let t_case = dir.path().join("title_case");
        std::fs::create_dir_all(t_case.join("bin")).unwrap();
        std::fs::write(t_case.join("bin/game.exe"), b"MZ").unwrap();
        std::fs::write(
            t_case.join("MicrosoftGame.config"),
            r#"<Game><Identity Name="CaseMatch"/><TitleId>EEEE5555</TitleId><ExecutableList><Executable Name="Bin\Game.EXE"/></ExecutableList></Game>"#,
        )
        .unwrap();

        let rep = discover_library(dir.path());
        let e_esc = rep.entries.iter().find(|e| e.title_id == "DDDD4444").unwrap();
        assert_eq!(
            e_esc.executable, None,
            "manifest executable escaping root_dir must be rejected (#538)"
        );
        let e_case = rep.entries.iter().find(|e| e.title_id == "EEEE5555").unwrap();
        assert_eq!(
            e_case.executable.as_deref(),
            Some(t_case.join("bin/game.exe").as_path()),
            "manifest executable should resolve case-insensitively inside root_dir (#538)"
        );
    }
}

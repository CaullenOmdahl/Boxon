//! Rule #1, statically: the repository only ever contains small text files
//! that we wrote. See docs/asset-policy.md.
//!
//! This is an allowlist, not a blocklist: a file passes only if its name is
//! on the list, it is not too big, it is text, and it does not smuggle data
//! inside text (long hex/base64 runs).

use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result, bail};

const MAX_FILE_SIZE: usize = 512 * 1024;
const MAX_ENCODED_RUN: usize = 512;

const ALLOWED_EXTENSIONS: &[&str] = &[
    "rs", "toml", "md", "txt", "lock", "yml", "yaml", "json", "hlsl", "hlsli", "ps1", "cmd", "sh",
    "comp", "vert", "frag", "glsl", "cpp", "c", "h", "in", "py", "css", "html", "js", "svg",
    // services/telemetry-worker/: Cloudflare Worker TypeScript source & D1 SQL migrations (#318).
    "ts", "sql",
    // crates/boxon-ui/: declarative Pit wall Slint UI sources (#339, #405).
    "slint",
];
const ALLOWED_NAMES: &[&str] = &[
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".boxon-root",
    "pre-commit",
    "LICENSE",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "CREDITS.md",
    // packaging/: the Ubuntu 22.04 release-build container recipe (a text file we wrote).
    "Dockerfile.ubuntu2204",
];

/// Paths explicitly exempted, with a reason. Keep this empty if at all possible.
/// Why the Pit wall brand faces ship in the repository (#405).
const BRAND_FONT_REASON: &str = "Pit wall brand typeface (SIL Open Font License 1.1, licence text beside it in crates/boxon-ui/ui/fonts/): embedded into the Slint UI so the launcher, Leanback and the in-game Quick Menu render the brand type on every host (owner's decision, 2026-12-15; docs/asset-policy.md)";

const EXCEPTIONS: &[(&str, &str)] = &[
    (
        "crates/boxon-formats/src/bcpack-tables.bin",
        "DirectStorage BCPack codec constant tables (128 rANS models, 5 rank tables, 512 BC7 control words, BCn dictionaries; 77,982 bytes, zero target binary or asset data): required to decode BCPack streams and cannot be derived (owner's decision, 2026-11-23; docs/asset-policy.md)",
    ),    (
        "crates/boxon-ui/ui/fonts/BarlowCondensed-Bold.ttf",
        BRAND_FONT_REASON,
    ),
    (
        "crates/boxon-ui/ui/fonts/BarlowCondensed-ExtraBold.ttf",
        BRAND_FONT_REASON,
    ),
    (
        "crates/boxon-ui/ui/fonts/Inter-Medium.ttf",
        BRAND_FONT_REASON,
    ),
    (
        "crates/boxon-ui/ui/fonts/Inter-SemiBold.ttf",
        BRAND_FONT_REASON,
    ),
    (
        "crates/boxon-ui/ui/fonts/Inter-Bold.ttf",
        BRAND_FONT_REASON,
    ),
    (
        "crates/boxon-ui/ui/fonts/JetBrainsMono-SemiBold.ttf",
        BRAND_FONT_REASON,
    ),
    (
        "crates/boxon-ui/ui/fonts/JetBrainsMono-Bold.ttf",
        BRAND_FONT_REASON,
    ),
];

/// Text source files exempted only from the 512 KiB size limit (magic/NUL/encoded-run checks still run).
const SIZE_EXCEPTIONS: &[&str] = &[];

/// Names retired by #267 that must not come back: (lower-case needle, whether the match ignores
/// ASCII case, what it was). The needles are assembled at run time so this file does not contain
/// them itself. There is no exemption: the capture file's pre-rename magic (format `02`, read-only
/// compatibility) is built from bytes in `boxrec/src/event.rs`, so the retired crate name is
/// rejected in any case, in any tracked text file or path.
fn retired_names() -> [(String, bool, &'static str); 2] {
    [
        (
            ["vic", "tory"].concat(),
            true,
            "legacy upstream name (paths, env vars, markers)",
        ),
        (
            ["vic", "rec"].concat(),
            true,
            "pre-rename capture crate name or magic (now `boxrec` / `BOXREC03`)",
        ),
    ]
}

/// Signatures of formats that must never be committed.
const FORBIDDEN_MAGIC: &[(&[u8], &str)] = &[
    (b"MZ", "PE executable"),
    (b"DXBC", "shader container"),
    (b"DDS ", "DDS texture"),
    (b"RIFF", "RIFF (audio/video)"),
    (b"BC\xC0\xDE", "LLVM bitcode"),
    (b"Microsoft C/C++ MSF", "PDB"),
    (b"!<arch>", "library archive"),
    (b"PK\x03\x04", "zip"),
    (b"7z\xBC\xAF", "7-zip"),
    (b"MSCF", "cabinet"),
    (b"\xD0\xCF\x11\xE0", "MSI/OLE"),
];

pub fn run(root: &Path, staged: bool) -> Result<()> {
    let files = list_files(root, staged)?;
    let mut violations = Vec::new();
    for path in &files {
        if EXCEPTIONS.iter().any(|(p, _)| p == path) {
            continue;
        }
        let content = if staged {
            let out = Command::new("git")
                .args(["show", &format!(":{path}")])
                .current_dir(root)
                .output()?;
            if !out.status.success() {
                continue; // deleted in the index
            }
            out.stdout
        } else {
            match std::fs::read(root.join(path)) {
                Ok(c) => c,
                Err(_) => continue,
            }
        };
        for problem in check(path, &content) {
            violations.push(format!("{path}: {problem}"));
        }
    }
    if violations.is_empty() {
        println!("asset policy: {} files ok", files.len());
        return Ok(());
    }
    for v in &violations {
        eprintln!("POLICY: {v}");
    }
    bail!(
        "{} asset-policy violation(s). No external target binaries, proprietary assets, or \
         derived artifacts may be committed; see docs/asset-policy.md",
        violations.len()
    )
}

fn list_files(root: &Path, staged: bool) -> Result<Vec<String>> {
    let git = |args: &[&str]| -> Result<Option<Vec<String>>> {
        let out = Command::new("git")
            .args(args)
            .current_dir(root)
            .output()
            .context("running git")?;
        if !out.status.success() {
            return Ok(None);
        }
        Ok(Some(
            out.stdout
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).replace('\\', "/"))
                .collect(),
        ))
    };
    if staged {
        return git(&[
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMR",
            "-z",
        ])?
        .context("--staged needs a git repository");
    }
    if let Some(mut tracked) = git(&[
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    ])? {
        tracked.sort();
        tracked.dedup();
        return Ok(tracked);
    }
    // Not a git repository: walk everything except build output.
    Ok(walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| !matches!(e.file_name().to_str(), Some("target" | ".git")))
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .filter_map(|e| {
            e.path()
                .strip_prefix(root)
                .ok()
                .map(|p| p.to_string_lossy().replace('\\', "/"))
        })
        .collect())
}

/// All problems with one file. Pure, for testing.
pub fn check(path: &str, content: &[u8]) -> Vec<String> {
    let mut problems = Vec::new();
    let name = path.rsplit('/').next().unwrap_or(path);
    let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase());
    let allowed = ALLOWED_NAMES.contains(&name)
        || ext
            .as_deref()
            .is_some_and(|e| ALLOWED_EXTENSIONS.contains(&e));
    if !allowed {
        problems.push("file type not on the allowlist".to_owned());
    }
    if content.len() > MAX_FILE_SIZE && !SIZE_EXCEPTIONS.contains(&path) {
        problems.push(format!(
            "{} bytes exceeds the {MAX_FILE_SIZE}-byte limit",
            content.len()
        ));
    }
    for (magic, what) in FORBIDDEN_MAGIC {
        if content.starts_with(magic) {
            problems.push(format!("looks like a {what}"));
        }
    }
    if content.contains(&0) {
        problems.push("binary content (NUL bytes)".to_owned());
    } else {
        problems.extend(retired_name_problems(path, content));
        if let Some(run) = longest_encoded_run(content)
            && run > MAX_ENCODED_RUN
        {
            problems.push(format!("{run}-character hex/base64 run (embedded data?)"));
        }
        problems.extend(pit_wall_slint_problems(path, content));
    }
    problems
}

/// Enforces Pit wall token discipline on `.slint` files outside `crates/boxon-ui/ui/tokens/` (#339, #405):
/// no raw colours, gradients or shadows, and corners no rounder than `radius-control` (4px).
fn pit_wall_slint_problems(path: &str, content: &[u8]) -> Vec<String> {
    if !path.starts_with("crates/boxon-ui/ui/")
        || !path.ends_with(".slint")
        || path.starts_with("crates/boxon-ui/ui/tokens/")
    {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(content);
    let mut problems = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        let line_no = idx + 1;
        if code.contains('#') {
            problems.push(format!(
                "line {line_no}: raw `#hex` colour outside `tokens/` (use Surface/Palette tokens)"
            ));
        }
        if code.contains("@linear-gradient") || code.contains("@radial-gradient") {
            problems.push(format!("line {line_no}: gradients are banned in Pit wall"));
        }
        if code.contains("drop-shadow") {
            problems.push(format!(
                "line {line_no}: drop-shadow is banned in Pit wall (panels are flat, bordered with `line`)"
            ));
        }
        if let Some(after) = code.split("border-radius:").nth(1) {
            let token = after.split([';', '}']).next().unwrap_or("").trim();
            if let Some(px_str) = token.strip_suffix("px")
                && let Ok(px) = px_str.trim().parse::<f32>()
                && px > 4.0
            {
                problems.push(format!(
                    "line {line_no}: border-radius {px}px exceeds the Pit wall `radius-control` 4px cap"
                ));
            }
        }
    }
    problems
}

/// Retired names (`retired_names`) found in `path` or `content`. Pure, for testing.
fn retired_name_problems(path: &str, content: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(content);
    let lower_text = text.to_ascii_lowercase();
    let lower_path = path.to_ascii_lowercase();
    retired_names()
        .into_iter()
        .filter(|(needle, any_case, _)| {
            if *any_case {
                lower_text.contains(needle.as_str()) || lower_path.contains(needle.as_str())
            } else {
                text.contains(needle.as_str()) || path.contains(needle.as_str())
            }
        })
        .map(|(_, _, what)| format!("contains a retired name: {what} (#267)"))
        .collect()
}

/// Longest run of characters that could be hex or base64 payload.
fn longest_encoded_run(content: &[u8]) -> Option<usize> {
    let is_payload = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=');
    content.split(|b| !is_payload(b)).map(<[u8]>::len).max()
}

#[cfg(test)]
mod tests {
    use super::{EXCEPTIONS, check};
    use std::path::Path;

    /// Enforces the policy wherever tests run, even in clones without the hook.
    #[test]
    fn repository_passes_policy() {
        super::run(&crate::workspace_root(), false).unwrap();
    }

    #[test]
    fn accepts_source() {
        assert!(check("crates/x/src/lib.rs", b"fn main() {}\n").is_empty());
        assert!(check("services/telemetry-worker/src/index.ts", b"export default {};\n").is_empty());
        assert!(check("services/telemetry-worker/migrations/0001_init.sql", b"CREATE TABLE t (id TEXT);\n").is_empty());
        assert!(check(".gitignore", b"/target/\n").is_empty());
        assert!(check(".githooks/pre-commit", b"#!/bin/sh\n").is_empty());
    }

    #[test]
    fn rejects_binary_and_asset_files() {
        assert!(!check("assets/tex.dds", b"DDS \x7c\0\0\0").is_empty());
        assert!(
            !check("notes.txt", b"MZ\x90\0").is_empty(),
            "magic wins over extension"
        );
        assert!(
            !check("data.bin", b"hello").is_empty(),
            "extension not allowed"
        );
        assert!(
            !check("a.rs", &vec![b'a'; 600 * 1024]).is_empty(),
            "too big"
        );
    }

    #[test]
    fn rejects_retired_names_in_any_case_with_no_magic_exemption() {
        // INVARIANT (#267): the retired upstream name and the pre-rename crate name stay out, in
        // any case. The capture format's old `02` magic is no exception: it is built from bytes.
        let upstream = ["Vic", "tory"].concat();
        let krate = ["vic", "rec"].concat();
        assert!(!check("a.rs", format!("// {upstream}-proton\n").as_bytes()).is_empty());
        assert!(
            !check(
                "a.sh",
                format!("x=~/.local/share/{}\n", upstream.to_ascii_uppercase()).as_bytes()
            )
            .is_empty()
        );
        assert!(!check(&format!("greenfield/{krate}/Cargo.toml"), b"[package]\n").is_empty());
        assert!(!check("a.rs", format!("use {krate}::event;\n").as_bytes()).is_empty());
        // The old on-disk magic spelled as text, in a literal or a doc line, is rejected too.
        let magic = [krate.to_ascii_uppercase().as_str(), "02"].concat();
        for text in [
            format!("const M: &[u8; 8] = b\"{magic}\";\n"),
            format!("//! the magic `{magic}`\n"),
        ] {
            assert!(!check("a.rs", text.as_bytes()).is_empty(), "{text}");
        }
        // What replaced it is fine, as is the byte-array form (ASCII values) the reader uses.
        assert!(check("a.rs", b"use boxrec::event;\n").is_empty());
        assert!(check("a.rs", b"pub const MAGIC: &[u8; 8] = b\"BOXREC03\";\n").is_empty());
        assert!(
            check(
                "a.rs",
                b"const V2: &[u8; 8] = &[0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0x30, 0x32];\n"
            )
            .is_empty()
        );
    }

    /// INVARIANT (#267): the writer (`boxon-gpu-vk`, Windows-only) and the reader (`boxrec`) name
    /// the same magic literal, and it is the Boxon-named `03` one.
    #[test]
    fn capture_magic_sites_agree() {
        let root = crate::workspace_root();
        let literal = |rel: &str| {
            let text = std::fs::read_to_string(root.join(rel)).unwrap();
            let line = text
                .lines()
                .find(|l| l.starts_with("pub const MAGIC: &[u8; 8] = b\""))
                .unwrap_or_else(|| panic!("no `pub const MAGIC` in {rel}"));
            line.split('"').nth(1).unwrap().to_owned()
        };
        let writer = literal("crates/boxon-gpu-vk/src/record.rs");
        let reader = literal("greenfield/boxrec/src/event.rs");
        assert_eq!(writer, reader, "writer and reader magic must agree");
        assert_eq!(reader, "BOXREC03");
    }

    #[test]
    fn rejects_data_smuggled_into_text() {
        let blob = format!("const DATA: &str = \"{}\";", "A1".repeat(400));
        assert!(!check("src/blob.rs", blob.as_bytes()).is_empty());
    }

    #[test]
    fn enforces_pit_wall_slint_token_rules() {
        assert!(
            check(
                "crates/boxon-ui/ui/tokens/palette.slint",
                b"out property <color> signal: #f59e0b;\n"
            )
            .is_empty()
        );
        assert!(
            check(
                "crates/boxon-ui/ui/kit/card.slint",
                b"// #f59e0b in comment is fine\nRectangle { background: Surface.plate; border-radius: 4px; }\n"
            )
            .is_empty()
        );
        assert!(
            !check(
                "crates/boxon-ui/ui/kit/bad.slint",
                b"Rectangle { background: #11151e; }\n"
            )
            .is_empty()
        );
        assert!(
            !check(
                "crates/boxon-ui/ui/shells/bad.slint",
                b"Rectangle { background: @linear-gradient(90deg, Surface.plate 0%, Surface.ground 100%); }\n"
            )
            .is_empty()
        );
        assert!(
            !check(
                "crates/boxon-ui/ui/kit/shadow.slint",
                b"Rectangle { drop-shadow-blur: 12px; }\n"
            )
            .is_empty()
        );
        assert!(
            !check(
                "crates/boxon-ui/ui/kit/round.slint",
                b"Rectangle { border-radius: 8px; }\n"
            )
            .is_empty()
        );
    }

    #[test]
    fn only_the_listed_brand_fonts_are_exempt() {
        // INVARIANT (#405): the OFL brand faces are exempt by exact path, each with its licence
        // beside it; any other font file, anywhere, is still refused.
        let fonts: Vec<&str> = EXCEPTIONS
            .iter()
            .filter(|(p, _)| p.ends_with(".ttf"))
            .map(|(p, _)| *p)
            .collect();
        assert_eq!(fonts.len(), 7);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        for font in &fonts {
            assert!(font.starts_with("crates/boxon-ui/ui/fonts/"), "{font}");
            let family = font
                .rsplit('/')
                .next()
                .and_then(|n| n.split('-').next())
                .expect("family");
            let licence = root.join(format!("crates/boxon-ui/ui/fonts/{family}-OFL.txt"));
            let text = std::fs::read_to_string(&licence).expect("licence beside the font");
            assert!(
                text.contains("SIL Open Font License, Version 1.1"),
                "{family}"
            );
        }
        assert!(!check("crates/boxon-ui/ui/fonts/Other.ttf", b"\0\x01\0\0").is_empty());
    }
}

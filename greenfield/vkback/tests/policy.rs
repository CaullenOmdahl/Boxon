//! Mechanical checks of AGENTS.md (greenfield/AGENTS.md in the Custom Software Runtime until the
//! branch root has it): rule 4 (file size, including `greenfield/vkshader/src`), rule 2 (every env
//! toggle is registered), rule 25 (the tape), rule 3 for the unix call codes
//! (`unix_call_codes_come_from_codes_rs`), cross-crate wire contracts (`wire_contracts_lockstep`),
//! and module-doc headers (`module_doc_headers_present`).
//!
//! Both `file_size` and `toggles_registered` run over the Rust sources of `ROOTS` (`file_size` also
//! walks `greenfield/vkshader/src`; `toggles_registered` skips `vkshader` because its switches live
//! in `BOXON_SHADER_SWITCHES` via `vkshader/build.rs`). Their data lives in `greenfield/tools/policy/`:
//! - `oversize.txt`: files over the 1,500-line limit, each with the count it had when listed.
//!   A listed file fails when it grows past that count, an unlisted one when it passes 1,500.
//!   Files over 800 lines are printed as a warning (`cargo test --test policy -- --nocapture`).
//! - `toggles.txt`: every environment variable the code reads. An unlisted one fails, and so
//!   does an entry no code reads any more. An entry marked `runtime` (third word) must be a
//!   runtime switch (`vkback::switches::all()`, settable through `<shot>.toggle`) and the reverse.
//!
//! Both leave out tests (rule 4): files under a `tests/` directory, `tests.rs` files and inline
//! `#[cfg(test)] mod … { … }` blocks. A variable only tests read is not a toggle.
//!
//! A toggle is seen as a string literal `"BOXON_…"`, `"VKB_…"` or `"UMEM_…"` anywhere,
//! or the literal name in `env::var("…")`, `env::var_os("…")`, `envc!("…")` or `getenv("…")`. A
//! variable with another prefix read through a helper (`env("BIG_CARD")`) is not seen: new
//! toggles take one of the three prefixes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Source trees the checks cover, relative to the repository root.
const ROOTS: &[&str] = &["greenfield", "crates/boxon-gpu-vk"];
const WARN_LINES: usize = 800;
const FAIL_LINES: usize = 1500;
const PREFIXES: &[&str] = &["BOXON_", "VKB_", "UMEM_"];
const READERS: &[&str] = &["env::var(\"", "env::var_os(\"", "envc!(\"", "getenv(\""];
/// The kinds a registry entry may have (see the head of toggles.txt).
const KINDS: &[&str] = &["mode", "debug", "ab", "tune", "path", "test", "external", "gpu", "option"];

fn repo_root() -> PathBuf {
    let raw = env!("CARGO_MANIFEST_DIR");
    #[cfg(windows)]
    let manifest = if raw.starts_with('/') {
        PathBuf::from(format!("Z:{}", raw.replace('/', "\\")))
    } else {
        PathBuf::from(raw)
    };
    #[cfg(not(windows))]
    let manifest = PathBuf::from(raw);
    manifest.join("../..").canonicalize().unwrap()
}

fn policy_file(name: &str) -> String {
    let p = repo_root().join("greenfield/tools/policy").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Non-empty lines of a policy file without `#` comments.
fn entries(text: &str) -> impl Iterator<Item = &str> {
    text.lines().map(|l| l.split('#').next().unwrap().trim()).filter(|l| !l.is_empty())
}

fn sources() -> Vec<(String, String)> {
    sources_with(false)
}

fn sources_with(include_vkshader: bool) -> Vec<(String, String)> {
    fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if name != "target" && name != "vkshader" && !name.starts_with('.') {
                    walk(&p, root, out);
                }
            } else if name.ends_with(".rs") {
                let rel = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                out.push((rel, std::fs::read_to_string(&p).unwrap_or_default()));
            }
        }
    }
    let root = repo_root();
    let mut out = vec![];
    for r in ROOTS {
        walk(&root.join(r), &root, &mut out);
    }
    if include_vkshader {
        walk(&root.join("greenfield/vkshader/src"), &root, &mut out);
    }
    out.sort();
    out
}

/// The lines of `text` that are not tests.
fn non_test<'a>(rel: &str, text: &'a str) -> Vec<&'a str> {
    if rel.contains("/tests/") || rel.ends_with("/tests.rs") || rel.ends_with("_tests.rs") {
        return vec![];
    }
    let lines: Vec<&str> = text.lines().collect();
    let (mut out, mut i) = (vec![], 0);
    while i < lines.len() {
        if lines[i].trim() == "#[cfg(test)]" {
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim().is_empty() {
                j += 1;
            }
            let m = lines.get(j).map_or("", |l| l.trim_start());
            let m = m.strip_prefix("pub(crate) ").or_else(|| m.strip_prefix("pub ")).unwrap_or(m);
            if m.starts_with("mod ") && m.contains('{') {
                // The braces of the test module, counted naively (format strings balance).
                let mut depth = 0i64;
                let mut k = j;
                while k < lines.len() {
                    depth += lines[k].matches('{').count() as i64 - lines[k].matches('}').count() as i64;
                    if depth <= 0 {
                        break;
                    }
                    k += 1;
                }
                i = k + 1;
                continue;
            }
        }
        out.push(lines[i]);
        i += 1;
    }
    out
}

fn code_lines(rel: &str, text: &str) -> usize {
    non_test(rel, text).len()
}

#[test]
fn file_size() {
    let listed: BTreeMap<String, usize> = entries(&policy_file("oversize.txt"))
        .map(|l| {
            let (n, p) = l.split_once(char::is_whitespace).unwrap_or_else(|| panic!("oversize.txt: bad line {l:?}"));
            (p.trim().to_owned(), n.parse().unwrap_or_else(|_| panic!("oversize.txt: bad count in {l:?}")))
        })
        .collect();
    let mut failures = vec![];
    let mut seen = BTreeSet::new();
    let mut sizes: Vec<(usize, String)> = sources_with(true).iter().map(|(rel, t)| (code_lines(rel, t), rel.clone())).collect();
    sizes.sort_by(|a, b| b.cmp(a));
    for (n, rel) in &sizes {
        if let Some(&max) = listed.get(rel) {
            seen.insert(rel.clone());
            if *n > max {
                failures.push(format!("{rel}: {n} lines, grew past its listed {max} (split it: AGENTS.md rule 4)"));
            } else if *n <= FAIL_LINES {
                eprintln!("policy: {rel} is down to {n} lines: remove it from oversize.txt");
            } else if *n < max {
                eprintln!("policy: {rel} is down to {n} lines: lower its count in oversize.txt");
            }
        } else if *n > FAIL_LINES {
            failures.push(format!("{rel}: {n} lines, over the {FAIL_LINES}-line limit (AGENTS.md rule 4)"));
        }
        if *n > WARN_LINES {
            eprintln!("policy: warning: {rel}: {n} lines (over {WARN_LINES})");
        }
    }
    for rel in listed.keys().filter(|p| !seen.contains(*p)) {
        failures.push(format!("oversize.txt lists {rel}, which is not a source file any more"));
    }
    assert!(failures.is_empty(), "file size policy:\n  {}", failures.join("\n  "));
}

/// Names of the environment variables `text` reads (see the module head).
fn toggles_in(text: &str, out: &mut BTreeMap<String, BTreeSet<String>>, rel: &str) {
    let name_char = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_';
    let mut add = |name: &str| {
        out.entry(name.to_owned()).or_default().insert(rel.to_owned());
    };
    for (at, _) in text.match_indices('"') {
        let before = text[..at].trim_end();
        if before.ends_with("env!(") || before.ends_with("option_env!(") {
            continue;
        }
        let rest = &text[at + 1..];
        let len = rest.find(|c: char| !name_char(c)).unwrap_or(rest.len());
        let name = &rest[..len];
        if rest[len..].starts_with('"') && PREFIXES.iter().any(|p| name.starts_with(p) && name.len() > p.len()) {
            add(name);
        }
    }
    for r in READERS {
        for (at, _) in text.match_indices(r) {
            let rest = &text[at + r.len()..];
            let len = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
            if len > 0 && rest[len..].starts_with('"') {
                add(&rest[..len]);
            }
        }
    }
}

#[test]
fn toggles_registered() {
    let registry = policy_file("toggles.txt");
    let mut listed = BTreeSet::new();
    let mut runtime = BTreeSet::new();
    let mut failures = vec![];
    for l in entries(&registry) {
        let mut f = l.split_whitespace();
        let (Some(name), Some(kind)) = (f.next(), f.next()) else {
            failures.push(format!("toggles.txt: {l:?} needs a name and a kind"));
            continue;
        };
        if !KINDS.contains(&kind) {
            failures.push(format!("toggles.txt: {name}: unknown kind {kind:?} (one of {KINDS:?})"));
        }
        if !listed.insert(name.to_owned()) {
            failures.push(format!("toggles.txt: {name} listed twice"));
        }
        if f.next() == Some("runtime") {
            runtime.insert(name.to_owned());
        }
    }
    let switches: BTreeSet<String> = vkback::switches::all().iter().flat_map(|a| a.iter()).map(|s| s.name.to_owned()).collect();
    for n in switches.difference(&runtime) {
        failures.push(format!("{n} is a runtime switch (switches ALL): mark it `runtime` in toggles.txt"));
    }
    for n in runtime.difference(&switches) {
        failures.push(format!("toggles.txt marks {n} `runtime`, but it is in no switches ALL list (umem/src/switches.rs says how to add it)"));
    }
    let mut read = BTreeMap::new();
    for (rel, text) in sources() {
        toggles_in(&non_test(&rel, &text).join("\n"), &mut read, &rel);
    }
    for (name, files) in &read {
        if !listed.contains(name) {
            let files: Vec<_> = files.iter().cloned().collect();
            failures.push(format!("{name} (read in {}) is not in greenfield/tools/policy/toggles.txt (AGENTS.md rule 2)", files.join(", ")));
        }
    }
    for name in listed.iter().filter(|n| !read.contains_key(*n)) {
        failures.push(format!("toggles.txt lists {name}, which no code reads any more: remove the entry"));
    }
    assert!(failures.is_empty(), "toggle policy:\n  {}", failures.join("\n  "));
}

#[test]
fn line_count_leaves_out_tests() {
    let text = "fn a() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() { let _ = format!(\"{}\", 1); }\n}\nfn b() {}\n";
    assert_eq!(code_lines("greenfield/x/src/a.rs", text), 2);
    assert_eq!(code_lines("greenfield/x/tests/a.rs", text), 0);
    assert_eq!(code_lines("greenfield/vkshader/src/emit/valu_tests.rs", text), 0);
    let text = "#[cfg(test)]\nmod tests;\nfn a() {}\n";
    assert_eq!(code_lines("greenfield/x/src/a.rs", text), 3);
}

#[test]
fn toggle_scan_finds_reads() {
    // Built with format! so that this file's own source holds none of the names.
    let text = format!(
        r#"let a = envc!("{k}A"); std::env::var_os("{h}"); x("{u}B"); y("{bx}C"); z("{u}"); w("{k}lower")"#,
        k = "VKB_",
        u = "UMEM_",
        bx = "BOXON_",
        h = "HO\x4dE"
    );
    let mut m = BTreeMap::new();
    toggles_in(&text, &mut m, "f");
    assert_eq!(m.keys().cloned().collect::<Vec<_>>(), ["BOXON_C", "HOME", "UMEM_B", "VKB_A"]);
}

/// Every vkCmd* on a command buffer that may be a list's goes through the tape (tape.rs): a direct
/// call on a virtual (taped) command buffer would reach the driver with a handle that is no Vulkan
/// object. `d.dev.cmd_*` inside a `record_setup`/`one_shot` closure (a `&Dev`, setup or one-shot
/// buffers, always real) and the presenter's own buffers stay direct.
#[test]
fn list_commands_go_through_the_tape() {
    let direct = ["self.d.dev.cmd_", "self.mesh.cmd_", "self.dbx.cmd_", "m5.cmd_", "be.d.dev.cmd_"];
    let mut failures = vec![];
    for (rel, text) in sources() {
        if !rel.starts_with("greenfield/vkback/src/") || rel.ends_with("/tape.rs") || rel.contains("/present") {
            continue;
        }
        for (i, l) in non_test(&rel, &text).iter().enumerate() {
            if let Some(d) = direct.iter().find(|d| l.contains(*d)) {
                // be.d.dev at backend start (query pool resets in one_shot, before any list) is real.
                if *d == "be.d.dev.cmd_" && l.contains("one_shot") {
                    continue;
                }
                failures.push(format!("{rel}:{}: {d}... records past the tape (use self.vk)", i + 1));
            }
            // An alias of the device (`let dev = &self.d.dev;`) followed by `dev.cmd_*` records past the tape
            // too (texback.rs did, found 2026-11-28).
            let t = l.trim_start();
            if let Some(rest) = t.strip_prefix("let ")
                && let Some((name, rhs)) = rest.split_once(" = ")
                    && rhs.trim_end().trim_end_matches(';') == "&self.d.dev" {
                        let call = format!("{}.cmd_", name.trim());
                        let lines = non_test(&rel, &text);
                        for (j, m) in lines.iter().enumerate().skip(i + 1).take(80) {
                            if m.contains(&call) {
                                failures.push(format!("{rel}:{}: {call}... via an alias of self.d.dev records past the tape (use self.vk)", j + 1));
                            }
                        }
                    }
        }
    }
    assert!(failures.is_empty(), "direct vkCmd calls:\n  {}", failures.join("\n  "));
}

/// The unix calls' codes have one definition, greenfield/wine/codes.rs, which both sides include
/// (rule 3). boxon-hle's umem.rs kept a hand copy of eleven of them until flatimpl renumbered
/// codes.rs (2026-11-29): the copy would have sent OP_STATS to OP_GPU_COPY. Fails on a
/// `const OP_<name>: u32 = <number>` of a codes.rs name anywhere else.
#[test]
fn unix_call_codes_come_from_codes_rs() {
    let root = repo_root();
    let codes = std::fs::read_to_string(root.join("greenfield/wine/codes.rs")).unwrap();
    let names: BTreeSet<String> = codes
        .lines()
        .filter_map(|l| l.trim().strip_prefix("pub const OP_"))
        .filter_map(|l| l.split(':').next())
        .map(|n| format!("OP_{n}"))
        .collect();
    assert!(names.len() > 20, "codes.rs read: {names:?}");
    let mut files = sources();
    let mut hle = vec![];
    fn walk(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, root, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push((p.strip_prefix(root).unwrap().to_string_lossy().into_owned(), std::fs::read_to_string(&p).unwrap_or_default()));
            }
        }
    }
    walk(&root.join("crates/boxon-hle/src"), &root, &mut hle);
    files.extend(hle);
    let mut failures = vec![];
    for (rel, text) in files {
        if rel.ends_with("wine/codes.rs") {
            continue;
        }
        for (i, l) in text.lines().enumerate() {
            if let Some(name) = hand_copied_op_const(l, &names) {
                failures.push(format!("{rel}:{}: {name} copied by hand (include greenfield/wine/codes.rs)", i + 1));
            }
        }
    }
    assert!(failures.is_empty(), "unix call codes outside codes.rs:\n  {}", failures.join("\n  "));
}

fn hand_copied_op_const<'a>(line: &'a str, names: &BTreeSet<String>) -> Option<&'a str> {
    let mut t = line.trim_start();
    if let Some(rest) = t.strip_prefix("pub") {
        let after_vis = rest.trim_start();
        if let Some(in_parens) = after_vis.strip_prefix('(')
            && let Some(close) = in_parens.find(')')
        {
            t = in_parens[close + 1..].trim_start();
        } else if rest.starts_with(char::is_whitespace) {
            t = after_vis;
        }
    }
    let rest = t.strip_prefix("const ")?;
    let (lhs, rhs) = rest.split_once('=')?;
    let (name_raw, ty_raw) = lhs.split_once(':')?;
    let name = name_raw.trim();
    if ty_raw.trim() != "u32" || !names.contains(name) {
        return None;
    }
    is_u32_literal(rhs).then_some(name)
}

fn is_u32_literal(raw: &str) -> bool {
    let s = raw.split("//").next().unwrap_or("").trim().trim_end_matches(';').trim();
    let clean = s.replace('_', "");
    let clean = clean.strip_suffix("u32").unwrap_or(&clean);
    if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
        !hex.is_empty() && u32::from_str_radix(hex, 16).is_ok()
    } else {
        !clean.is_empty() && clean.parse::<u32>().is_ok()
    }
}

#[test]
fn op_code_scanner_handles_hex_and_whitespace() {
    let names = BTreeSet::from(["OP_HELLO".to_owned(), "OP_STATS".to_owned()]);
    assert_eq!(hand_copied_op_const("const OP_HELLO : u32 = 0x10 ;", &names), Some("OP_HELLO"));
    assert_eq!(hand_copied_op_const("pub(crate) const OP_STATS: u32 = 0X00_2A;", &names), Some("OP_STATS"));
    assert_eq!(hand_copied_op_const("pub const OP_HELLO : u32 = 1_23_u32; // note", &names), Some("OP_HELLO"));
    assert_eq!(hand_copied_op_const("const OP_HELLO: u64 = 0x10;", &names), None);
    assert_eq!(hand_copied_op_const("const OP_OTHER: u32 = 0x10;", &names), None);
}

/// INVARIANT (audit-A24, #137): Every non-test `BOXON_*` switch read in `vkshader` must go
/// through `crate::env_var`/`env_var_os` (never `std::env::var` or bogus `VKB_*` names),
/// and `boxon-gpu-vk/src/shader_cache.rs` must key on `translation_fingerprint()` instead of
/// a hand-maintained switch allowlist.
#[test]
fn vkshader_env_switches_and_shader_cache_fingerprint_are_tracked() {
    fn walk_vkshader(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk_vkshader(&p, root, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                let rel = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                out.push((rel, std::fs::read_to_string(&p).unwrap_or_default()));
            }
        }
    }
    let root = repo_root();
    let mut files = Vec::new();
    walk_vkshader(&root.join("greenfield/vkshader/src"), &root, &mut files);
    assert!(!files.is_empty());

    let bx_pat = concat!("\"", "BOXON_");
    let vkb_pat = concat!("env_var", "(\"", "VKB_");
    let vkb_os_pat = concat!("env_var_os", "(\"", "VKB_");
    let mut failures = Vec::new();
    for (rel, text) in &files {
        if rel == "greenfield/vkshader/src/lib.rs" {
            continue;
        }
        let non_t = non_test(rel, text).join("\n");
        for needle in ["std::env::var(", "std::env::var_os("] {
            let mut rest = non_t.as_str();
            while let Some(at) = rest.find(needle) {
                let tail = &rest[at + needle.len()..];
                if tail.trim_start().starts_with(bx_pat) {
                    failures.push(format!("{rel}: reads {bx_pat}* via {needle} instead of crate::env_var"));
                }
                rest = tail;
            }
        }
        if non_t.contains(vkb_pat) || non_t.contains(vkb_os_pat) {
            failures.push(format!("{rel}: calls crate::env_var* with VKB_* (prefixes BOXON_)"));
        }
    }
    let sc_text = std::fs::read_to_string(root.join("crates/boxon-gpu-vk/src/shader_cache.rs")).unwrap();
    let sc_non_t = non_test("crates/boxon-gpu-vk/src/shader_cache.rs", &sc_text).join("\n");
    if !sc_non_t.contains("translation_fingerprint(") {
        failures.push("crates/boxon-gpu-vk/src/shader_cache.rs must key on translation_fingerprint()".to_owned());
    }
    assert!(failures.is_empty(), "shader switch/cache policy:\n  {}", failures.join("\n  "));
}

/// Mechanical check of AGENTS.md Rules 11–16: the in-repo wiki ledgers and hard diagnosis/refactor/execution
/// rules must remain present, and key cross-crate `SLOT_STRIDES`/`RAW_TWIN` constants stay aligned.
#[test]
fn wiki_ledgers_and_hard_rules_present() {
    let root = repo_root();
    let agents = std::fs::read_to_string(root.join("AGENTS.md")).expect("AGENTS.md");
    for needle in [
        "Evidence-First Diagnosis & Unknowns Discipline",
        "Obligation-Led Refactoring & Differential Parity",
        "Inline Rustdoc & Wiki Sync on Every Touch",
        "Full-Scope Completion & Issue-Closure Gate",
        "End-to-End Wiring (No No-Op Flags, Stubs, or Dead Controls)",
        "Artifact Freshness & Process Hygiene Before Hand-Off",
        "docs/wiki/unknowns.md",
        "docs/wiki/obligations.md",
    ] {
        assert!(agents.contains(needle), "AGENTS.md missing required hard rule: {needle}");
    }
    for rel in [
        "docs/wiki/Home.md",
        "docs/wiki/obligations.md",
        "docs/wiki/unknowns.md",
        "docs/wiki/diagnosis-and-visual-gates.md",
    ] {
        let p = root.join(rel);
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("missing {rel}: {e}"));
        assert!(text.len() > 200, "{rel} appears empty or truncated");
    }
    assert_eq!(vkback::RAW_TWIN, boxon_vkshader::emit::VKBACK_RAW_VIEWS);
    assert_eq!(vkback::fmt::VIEW_INTEGER, boxon_vkshader::emit::VIEW_INTEGER);
    assert_eq!(vkback::fmt::VIEW_SIGNED, boxon_vkshader::emit::VIEW_SIGNED);
    assert_eq!(vkback::fmt::VIEW_RAW_TWIN, boxon_vkshader::emit::VIEW_RAW_TWIN);
}

/// `BOXON_CCD` placement (#268, docs/wiki/obligations.md O43): every worker thread of the two groups places
/// itself (`ccd::pin` / `ccd::placed`, the very first thing it does, because Linux threads inherit their creator's
/// mask and `vkback-live` is created from a title-side call), and the pools that sized themselves from
/// `available_parallelism()` (which follows the calling thread's mask) size from `ccd::parallelism` instead.
/// A pass that adds or moves a worker without the pin, or puts `available_parallelism()` back, fails here.
#[test]
fn worker_threads_place_themselves_268() {
    let root = repo_root();
    let read = |rel: &str| std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
    let mut failures = vec![];
    // (file, needle, how many times it must appear)
    let wants: &[(&str, &str, usize)] = &[
        ("greenfield/vkback/src/xlate.rs", "ccd::placed(ccd::Group::Offload", 1),
        ("greenfield/vkback/src/xlate.rs", "ccd::parallelism(ccd::Group::Offload)", 1),
        ("greenfield/vkback/src/pipejob.rs", "ccd::pin(ccd::Group::Offload)", 1),
        ("greenfield/vkback/src/pipejob.rs", "ccd::parallelism(ccd::Group::Offload)", 1),
        ("greenfield/vkback/src/live/slotprep.rs", "ccd::pin(ccd::Group::Renderer)", 1),
        ("greenfield/vkback/src/live/slotprep.rs", "ccd::parallelism(ccd::Group::Renderer)", 1),
        ("greenfield/vkback/src/live/slots.rs", "ccd::parallelism(ccd::Group::Renderer)", 1),
        ("greenfield/vkback/src/descjob.rs", "ccd::pin(ccd::Group::Renderer)", 2),
        ("greenfield/vkback/src/live/execpool.rs", "ccd::pin(ccd::Group::Renderer)", 1),
        ("greenfield/vkback/src/tape.rs", "ccd::pin(ccd::Group::Renderer)", 1),
        ("greenfield/vkback/src/submit.rs", "ccd::pin(ccd::Group::Renderer)", 1),
        ("greenfield/wine/vkback-bridge/src/lib.rs", "ccd::pin(ccd::Group::Renderer)", 2),
        ("greenfield/wine/vkback-bridge/src/lib.rs", "ccd::pin(ccd::Group::Offload)", 1),
        ("greenfield/wine/vkback-bridge/src/lib.rs", "ccd::announce(log_line)", 1),
        ("crates/boxon-hle/src/modules/vk_hle/dstorage.rs", "pin_worker_ccd(Group::Offload)", 1),
        ("crates/boxon-hle/src/modules/vk_hle/dstorage.rs", "affinity::parallelism(Group::Offload)", 1),
        ("crates/boxon-hle/src/modules/audio.rs", "pin_worker_ccd(boxon_core::affinity::Group::Offload)", 1),
    ];
    for (rel, needle, n) in wants {
        let found = read(rel).matches(needle).count();
        if found != *n {
            failures.push(format!("{rel}: expected {n} x `{needle}`, found {found} (#268)"));
        }
    }
    for rel in ["xlate.rs", "pipejob.rs", "live/slotprep.rs", "live/slots.rs"] {
        let text = read(&format!("greenfield/vkback/src/{rel}"));
        if non_test(rel, &text).iter().any(|l| !l.trim_start().starts_with("//") && l.contains("available_parallelism")) {
            failures.push(format!("{rel}: sizes a pool from available_parallelism(), which follows the creating thread's mask; use ccd::parallelism (#268)"));
        }
    }
    assert!(failures.is_empty(), "BOXON_CCD placement:\n  {}", failures.join("\n  "));
}

/// Cross-crate wire contracts (#190): `umem`, `vkback`, and `boxon-vkshader` must agree on
/// title address bits, `SLOT_STRIDES` bitflags/layout, `RAW_TWIN`, and `flatviews` constants.
#[test]
fn wire_contracts_lockstep() {
    use boxon_vkshader::emit as e;
    assert_eq!(umem::TITLE_ADDRESS_BITS, e::TITLE_ADDRESS_BITS);
    assert_eq!(vkback::fmt::VIEW_AS, e::VIEW_AS);
    assert_eq!(vkback::fmt::VIEW_INTEGER, e::VIEW_INTEGER);
    assert_eq!(vkback::fmt::VIEW_SIGNED, e::VIEW_SIGNED);
    assert_eq!(vkback::fmt::VIEW_RAW_TWIN, e::VIEW_RAW_TWIN);
    assert_eq!(vkback::RAW_TWIN, e::VKBACK_RAW_VIEWS);

    assert_eq!(e::FLAT_SLICE_BITS, 31);
    assert_eq!(e::FLAT_VIEWS, 1 << (umem::TITLE_ADDRESS_BITS - e::FLAT_SLICE_BITS));
    assert_eq!(e::FLAT_PAST, e::FLAT_VIEWS + 1);
    assert_eq!(e::FLAT_PAST_TABLE, 64);
    assert_eq!(e::FLAT_PAST_ENTRIES, 1024);
    assert_eq!(e::FLAT_VIEW_BYTES, (1 << e::FLAT_SLICE_BITS) + (1 << 16));
    assert_eq!(e::SLOT_STRIDES_COUNT, vkback::RAW_TWIN);
    assert_eq!(e::VIEW_ADDRESSES, e::SLOT_STRIDES_COUNT * 4);
    assert_eq!(e::SLOT_STRIDES_BYTES, e::VIEW_ADDRESSES + e::SLOT_STRIDES_COUNT * 8);
}

fn has_module_doc_header(text: &str) -> bool {
    let mut in_block_comment = false;
    let mut inner_attr_depth: i64 = 0;
    for line in text.lines() {
        let mut s = line.trim();
        if in_block_comment {
            if let Some((_, after)) = s.split_once("*/") {
                in_block_comment = false;
                s = after.trim();
                if s.is_empty() {
                    continue;
                }
            } else {
                continue;
            }
        }
        if inner_attr_depth > 0 {
            inner_attr_depth += s.matches('[').count() as i64 - s.matches(']').count() as i64;
            continue;
        }
        if s.is_empty() {
            continue;
        }
        if s.starts_with("//!") || s.starts_with("/*!") {
            return true;
        }
        if s.starts_with("//") {
            continue;
        }
        if s.starts_with("/*") {
            if !s.contains("*/") {
                in_block_comment = true;
            }
            continue;
        }
        if s.starts_with("#![") {
            inner_attr_depth = s.matches('[').count() as i64 - s.matches(']').count() as i64;
            continue;
        }
        return false;
    }
    false
}

/// Every non-test `.rs` file under `greenfield/*/src` (including `vkshader` and `greenfield/wine/*`)
/// and `crates/boxon-gpu-vk/src` must carry a leading `//!` module doc comment before the first
/// Rust item (AGENTS.md Rule 13).
#[test]
fn module_doc_headers_present() {
    fn walk_rs(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if name != "target" && !name.starts_with('.') {
                    walk_rs(&p, root, out);
                }
            } else if name.ends_with(".rs") {
                let rel = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                if rel.contains("/src/")
                    && !rel.ends_with("_tests.rs")
                    && !rel.ends_with("/tests.rs")
                    && !rel.contains("/tests/")
                {
                    out.push((rel, std::fs::read_to_string(&p).unwrap_or_default()));
                }
            }
        }
    }
    let root = repo_root();
    let mut files = Vec::new();
    for r in ROOTS {
        walk_rs(&root.join(r), &root, &mut files);
    }
    files.sort();
    assert!(!files.is_empty());

    let mut failures = Vec::new();
    for (rel, text) in &files {
        if !has_module_doc_header(text) {
            failures.push(format!("{rel}: missing leading `//!` module doc comment before first item"));
        }
    }
    assert!(failures.is_empty(), "missing module doc headers:\n  {}", failures.join("\n  "));
}

#[test]
fn module_doc_header_scanner_handles_headers_and_attrs() {
    assert!(has_module_doc_header("//! Doc.\nfn f() {}\n"));
    assert!(has_module_doc_header("\n// Copyright\n\n#![cfg(unix)]\n//! Doc.\nfn f() {}\n"));
    assert!(has_module_doc_header("#![allow(\n    dead_code,\n)]\n//! Doc.\n"));
    assert!(!has_module_doc_header("// Just a normal comment\npub const X: u32 = 1;\n"));
    assert!(!has_module_doc_header("#![cfg(unix)]\n#[no_mangle]\npub static X: u32 = 1;\n"));
    assert!(!has_module_doc_header("fn main() {}\n"));
}

/// Post-translation SPIR-V passes must live under `src/spv_pass/` and `pipejob.rs` must key
/// `VkPipelineCache` filenames on build-time `VKB_POST_SPV_HASH` (#196).
#[test]
fn pipejob_spirv_passes_live_in_spv_pass() {
    let root = repo_root();
    let pipejob = std::fs::read_to_string(root.join("greenfield/vkback/src/pipejob.rs")).expect("pipejob.rs");
    let non_t = non_test("greenfield/vkback/src/pipejob.rs", &pipejob).join("\n");
    for legacy in ["crate::coherent::", "crate::dualsrc::", "crate::valdump::"] {
        assert!(
            !non_t.contains(legacy),
            "pipejob.rs must reference post-translation passes via crate::spv_pass::*, found {legacy}"
        );
    }
    assert!(
        non_t.contains("env!(\"VKB_POST_SPV_HASH\")"),
        "pipejob.rs must key post_translation_pass_hash() on env!(\"VKB_POST_SPV_HASH\")"
    );
}

/// Every option `probe.cpp` sets on dxil-spirv, with what the renderer's device (`umem`
/// `Memory::new`) must contain to back it. `&[]`: nothing to enable (a translation choice, an
/// advertisement of "unsupported", or core features the device turns on with all it queries).
const PROBE_OPTIONS: &[(&str, &[&str])] = &[
    ("physical_storage_buffer", &["buffer_device_address(true)"]),
    ("ssbo_alignment", &[]),
    ("shader_demote_to_helper", &["PhysicalDeviceVulkan13Features"]),
    ("typed_uav_read_without_format", &["PhysicalDeviceFeatures2"]),
    ("scalar_block_layout", &["PhysicalDeviceVulkan12Features"]),
    ("barycentric_khr", &["ash::khr::fragment_shader_barycentric::NAME"]),
    ("subgroup_properties", &[]),
    ("compute_shader_derivatives", &["derivatives::NAME", "ComputeDerivatives::query", "compute_derivatives.features()"]),
    ("denorm_preserve_support", &[]),
    ("quad_control_reconvergence", &["ash::khr::shader_quad_control::NAME", "ash::khr::shader_maximal_reconvergence::NAME"]),
    ("min_precision_native_16bit", &[]),
    ("shader_i8_dot", &["PhysicalDeviceVulkan13Features"]),
    ("float_controls_2", &[]),
    ("vulkan_memory_model", &["PhysicalDeviceVulkan12Features"]),
    ("shader_quirk", &[]),
];

/// INVARIANT (#266): what `dxil-probe` advertises to dxil-spirv and what the Vulkan devices enable
/// stay in step, and every renderer path tells the probe what its GPU lacks of compute derivatives.
#[test]
fn probe_advertisements_match_enabled_device_extensions() {
    let root = repo_root();
    let read = |rel: &str| std::fs::read_to_string(root.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
    let probe = read("greenfield/vkback/tools/probe.cpp");
    let umem = read("greenfield/umem/src/device.rs");
    let advertised: BTreeSet<&str> = probe
        .split("OPT(dxil_spv_option_")
        .skip(1)
        .filter_map(|s| s.split(',').next())
        .collect();
    let listed: BTreeSet<&str> = PROBE_OPTIONS.iter().map(|(name, _)| *name).collect();
    assert_eq!(advertised, listed, "probe.cpp's options and PROBE_OPTIONS differ: say what the device enables for each");
    for (name, needs) in PROBE_OPTIONS {
        for need in *needs {
            assert!(umem.contains(need), "probe.cpp advertises {name}, but umem device.rs has no `{need}`");
        }
    }
    // The tools' own device builds pipelines from the same translations.
    let dev = read("greenfield/vkback/src/dev.rs");
    for need in ["ComputeDerivatives::query", "umem::derivatives::NAME", "compute_derivatives.features()"] {
        assert!(dev.contains(need), "dev.rs `Dev::new` lacks `{need}`");
    }
    for flag in ["--no-compute-derivatives", "--no-mesh-derivatives"] {
        assert!(probe.contains(&format!("!strcmp(argv[i], \"{flag}\")")), "probe.cpp does not read {flag}");
    }
    // Every `Tools` a renderer or store tool translates with says what its GPU has.
    for rel in ["greenfield/wine/vkback-bridge/src/lib.rs", "greenfield/vkback/src/bin/vk-store.rs", "greenfield/vkback/src/bin/vk-replay.rs"] {
        let text = read(rel);
        let code = non_test(rel, &text).join("\n");
        let made = code.matches("Tools::offline(").count() + code.matches("Tools::live(").count();
        assert!(made > 0, "{rel}: no Tools made here any more: update this test");
        assert_eq!(code.matches(".with_derivatives(").count(), made, "{rel}: a Tools without .with_derivatives()");
        // INVARIANT (#261): and of what vendor it is (`F16STEP` is AMD's only).
        assert_eq!(code.matches(".with_vendor(").count(), made, "{rel}: a Tools without .with_vendor()");
    }
}

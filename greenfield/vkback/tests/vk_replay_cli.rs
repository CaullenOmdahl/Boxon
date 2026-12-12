use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

fn replay_bin() -> PathBuf {
    let raw = env!("CARGO_BIN_EXE_vk-replay");
    #[cfg(windows)]
    if raw.starts_with('/') {
        return PathBuf::from(format!("Z:{}", raw.replace('/', "\\")));
    }
    PathBuf::from(raw)
}

fn missing_path(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("vk-replay-cli-{}-{name}", std::process::id()));
    assert!(
        !path.exists(),
        "test path already exists: {}",
        path.display()
    );
    path
}

fn check_error(output: Output, code: i32, message: &str) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(code), "{stderr}");
    assert!(stderr.contains(message), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
    stderr.into_owned()
}

#[test]
fn help_lists_the_required_shader_directory() {
    let output = Command::new(replay_bin()).arg("--help").output().unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("<capture> --containers DIR"));
}

#[test]
fn missing_shader_directory_is_reported_before_opening_the_capture() {
    let capture = missing_path("capture");
    let output = Command::new(replay_bin()).arg(&capture).output().unwrap();
    let stderr = check_error(output, 2, "missing required --containers DIR");
    assert!(stderr.contains("Usage: vk-replay"));

    for args in [
        &["--containers"][..],
        &["--containers", "--present", "1"],
        &["--containers", ""],
    ] {
        let output = Command::new(replay_bin())
            .arg(&capture)
            .args(args)
            .output()
            .unwrap();
        check_error(output, 2, "--containers requires a directory path");
    }
}

#[test]
fn missing_path_and_regular_file_are_rejected_as_shader_directories() {
    let capture = missing_path("capture");
    let unavailable = missing_path("shaders");
    let replay = replay_bin();
    for containers in [unavailable.as_path(), replay.as_path()] {
        let output = Command::new(&replay)
            .arg(&capture)
            .arg("--containers")
            .arg(containers)
            .output()
            .unwrap();
        let stderr = check_error(output, 2, "cannot open shader container directory");
        assert!(stderr.contains(&*containers.to_string_lossy()), "{stderr}");
    }
}

#[test]
fn valid_shader_directory_reaches_capture_handling() {
    let capture = missing_path("capture");
    let output = Command::new(replay_bin())
        .arg(&capture)
        .arg("--containers")
        .arg(std::env::temp_dir())
        .output()
        .unwrap();
    check_error(output, 1, "cannot open capture");
}

/// The capture's `events.bin` magic as bytes: the current `03`, and the pre-rename `02` (same
/// body, read-only compatibility, `INVARIANT (#267)`); built from bytes so the old name is not
/// text in the tree.
fn magics() -> [(&'static str, Vec<u8>); 2] {
    [
        ("v03", boxrec::event::MAGIC.to_vec()),
        ("v02", vec![0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0x30, 0x32]),
    ]
}

#[test]
fn an_explicit_shader_directory_allows_a_dry_run() {
    for (version, magic) in magics() {
        dry_run(version, &magic);
    }
}

fn dry_run(version: &str, magic: &[u8]) {
    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    let dir = missing_path(&format!("dry-run-{version}"));
    fs::create_dir(&dir).unwrap();
    let scratch = Scratch(dir);
    let capture = scratch.0.join("capture");
    let containers = scratch.0.join("shader containers");
    let out = scratch.0.join("output");
    fs::create_dir(&capture).unwrap();
    fs::create_dir(&containers).unwrap();

    // A synthetic frame with no calls, objects, views or memory blocks.
    use boxrec::event;
    let mut events = magic.to_vec();
    let frame = 1u64.to_le_bytes();
    let start = [1u8, 0, 0, 0, 0, 0, 0, 0, 1];
    for (seq, (kind, payload)) in [
        (event::START, start.as_slice()),
        (event::FRAME, &frame),
        (event::END, &frame),
    ]
    .into_iter()
    .enumerate()
    {
        events.push(kind);
        events.extend_from_slice(&(seq as u64 + 1).to_le_bytes());
        events.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        events.extend_from_slice(payload);
    }
    fs::write(capture.join("events.bin"), events).unwrap();
    // A `03` capture carries `BOXMEM03`; a `02` one the pre-rename `memory.bin` magic (as bytes).
    let memory_magic: &[u8] = if version == "v02" {
        &[0x56, 0x49, 0x43, 0x4D, 0x45, 0x4D, 0x30, 0x32]
    } else {
        b"BOXMEM03"
    };
    fs::write(capture.join("memory.bin"), memory_magic).unwrap();
    fs::write(capture.join("views.bin"), [0; 12]).unwrap();
    fs::write(capture.join("regions.txt"), "").unwrap();

    let output = Command::new(replay_bin())
        .arg(&capture)
        .arg("--containers")
        .arg(&containers)
        .args(["--present", "1", "--out"])
        .arg(&out)
        .env("VKB_DRY", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("shaders: 0 wanted, 0 translated"));
    assert!(out.is_dir());
}

/// Format `01` and an unknown magic are refused before any replay work, with the reader's own
/// message (`INVARIANT (#267)`).
#[test]
fn unsupported_capture_magics_are_refused() {
    for (name, magic, message) in [
        (
            "v01",
            vec![0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0x30, 0x31],
            "format 01 is not supported",
        ),
        ("unknown", b"BOXREC04".to_vec(), "bad magic"),
    ] {
        let dir = missing_path(&format!("refused-{name}"));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("events.bin"), &magic).unwrap();
        fs::write(dir.join("memory.bin"), b"BOXMEM03").unwrap();
        fs::write(dir.join("views.bin"), [0; 12]).unwrap();
        fs::write(dir.join("regions.txt"), "").unwrap();
        let output = Command::new(replay_bin())
            .arg(&dir)
            .arg("--containers")
            .arg(std::env::temp_dir())
            .env("VKB_DRY", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let _ = fs::remove_dir_all(&dir);
        assert!(!output.status.success(), "{name}: {stderr}");
        assert!(stderr.contains(message), "{name}: {stderr}");
        assert!(!stderr.contains("panicked"), "{name}: {stderr}");
    }
}

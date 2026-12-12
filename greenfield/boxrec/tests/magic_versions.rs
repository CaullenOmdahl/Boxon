//! `events.bin` and `memory.bin` magic versions through the tools (`#267`): `boxrec-stat` and
//! `boxrec-restore` read a synthetic `03` capture and a synthetic `02` one (same body, pre-rename
//! magic built from bytes) and give the same report; `01` and unknown magics are refused. The same
//! for `memory.bin` (`BOXMEM03`, `02`, `01`). Offline: the folders are built here from bytes (no
//! real capture data), in the temp directory.

use boxrec::event;
use boxrec::restore::{Counting, restore};
use std::path::PathBuf;
use std::process::{Command, Output};

/// The pre-rename magic as bytes, with the given version digits.
fn old_magic(version: &[u8; 2]) -> [u8; 8] {
    let mut m = [0x56, 0x49, 0x43, 0x52, 0x45, 0x43, 0, 0];
    m[6..].copy_from_slice(version);
    m
}

struct Folder(PathBuf);
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A capture folder with two presents and `magic` on its `events.bin`.
fn folder(name: &str, magic: &[u8; 8]) -> Folder {
    let dir = std::env::temp_dir().join(format!("boxrec-magic-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let mut events = magic.to_vec();
    let mut start = 1u64.to_le_bytes().to_vec();
    start.push(1);
    let (f1, f2) = (1u64.to_le_bytes(), 2u64.to_le_bytes());
    for (seq, (kind, payload)) in [
        (event::START, start.as_slice()),
        (event::FRAME, &f1),
        (event::FRAME, &f2),
        (event::END, &f2),
    ]
    .into_iter()
    .enumerate()
    {
        events.push(kind);
        events.extend_from_slice(&(seq as u64 + 1).to_le_bytes());
        events.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        events.extend_from_slice(payload);
    }
    std::fs::write(dir.join("events.bin"), events).unwrap();
    std::fs::write(dir.join("memory.bin"), boxrec::memfile::MAGIC).unwrap();
    std::fs::write(dir.join("regions.txt"), "").unwrap();
    Folder(dir)
}

fn run(bin: &str, f: &Folder, extra: &[&str]) -> Output {
    Command::new(bin).arg(&f.0).args(extra).output().unwrap()
}

/// The report without the folder line (it names the temp folder) and the format line.
fn body(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.starts_with("== ") && !l.starts_with("events.bin format"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn stat_reads_v03_and_v02_and_reports_the_same() {
    let bin = env!("CARGO_BIN_EXE_boxrec-stat");
    let (v3, v2) = (
        folder("stat3", event::MAGIC),
        folder("stat2", &old_magic(b"02")),
    );
    let (o3, o2) = (run(bin, &v3, &[]), run(bin, &v2, &[]));
    assert!(
        o3.status.success() && o2.status.success(),
        "{}{}",
        String::from_utf8_lossy(&o3.stderr),
        String::from_utf8_lossy(&o2.stderr)
    );
    assert!(String::from_utf8_lossy(&o3.stdout).contains("events.bin format: 03"));
    assert!(String::from_utf8_lossy(&o2.stdout).contains("events.bin format: 02"));
    assert_eq!(body(&o3), body(&o2));
    assert!(
        body(&o3).contains("window starts at frame 1"),
        "{}",
        body(&o3)
    );
}

#[test]
fn stat_refuses_v01_and_unknown_magics() {
    let bin = env!("CARGO_BIN_EXE_boxrec-stat");
    for (name, magic, msg) in [
        (
            "stat1",
            old_magic(b"01"),
            "recording format 01 is not supported",
        ),
        ("statx", *b"BOXREC04", "not a Boxon recording (bad magic)"),
    ] {
        let f = folder(name, &magic);
        let out = run(bin, &f, &[]);
        assert!(!out.status.success(), "{name}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(msg),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn restore_reads_v03_and_v02_and_refuses_the_rest() {
    let reports: Vec<_> = [("res3", *event::MAGIC), ("res2", old_magic(b"02"))]
        .into_iter()
        .map(|(name, magic)| {
            let f = folder(name, &magic);
            let r = restore(&f.0, &mut Counting::default(), None).unwrap();
            (
                r.frames_in_capture,
                r.frames_applied,
                r.snapshot_blocks,
                r.write_failures,
            )
        })
        .collect();
    assert_eq!(reports[0], reports[1]);
    assert_eq!(reports[0].0, 2);
    for (name, magic) in [("res1", old_magic(b"01")), ("resx", *b"BOXREC04")] {
        let f = folder(name, &magic);
        assert!(
            restore(&f.0, &mut Counting::default(), None).is_err(),
            "{name}"
        );
    }
}

#[test]
fn restore_binary_reads_both_versions() {
    let bin = env!("CARGO_BIN_EXE_boxrec-restore");
    for (name, magic) in [("bin3", *event::MAGIC), ("bin2", old_magic(b"02"))] {
        let f = folder(name, &magic);
        let out = run(bin, &f, &["--dry"]);
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("of 2 (upto)"),
            "{name}"
        );
    }
}

#[test]
fn shaders_binary_reads_both_versions_and_refuses_v01() {
    let bin = env!("CARGO_BIN_EXE_boxrec-shaders");
    for (name, magic, ok) in [
        ("sh3", *event::MAGIC, true),
        ("sh2", old_magic(b"02"), true),
        ("sh1", old_magic(b"01"), false),
    ] {
        let f = folder(name, &magic);
        let out_dir = f.0.join("out");
        let out = Command::new(bin).arg(&f.0).arg(&out_dir).output().unwrap();
        assert_eq!(
            out.status.success(),
            ok,
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out_dir.join("index.tsv").exists(), ok, "{name}");
    }
}

/// The pre-rename `memory.bin` magic as bytes, with the given version digits.
fn old_memory_magic(version: &[u8; 2]) -> [u8; 8] {
    let mut m = [0x56, 0x49, 0x43, 0x4D, 0x45, 0x4D, 0, 0];
    m[6..].copy_from_slice(version);
    m
}

/// `memory.bin` of `03` / `02`: one plain data record (`4` bytes at `0x1000`).
fn memory_records() -> Vec<u8> {
    let mut b = vec![1u8];
    b.extend_from_slice(&0x1000u64.to_le_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(b"ABCD");
    b
}

/// `memory.bin` of `01`: addr, len, plain bytes.
fn memory_plain() -> Vec<u8> {
    let mut b = 0x1000u64.to_le_bytes().to_vec();
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(b"ABCD");
    b
}

fn with_memory(name: &str, magic: &[u8; 8], body: &[u8]) -> Folder {
    let f = folder(name, event::MAGIC);
    let mut bytes = magic.to_vec();
    bytes.extend_from_slice(body);
    std::fs::write(f.0.join("memory.bin"), bytes).unwrap();
    f
}

/// INVARIANT (#267): a `memory.bin` of the new `BOXMEM03` magic, of the pre-rename `02` (same
/// body) and of `01` (plain body) restore the same snapshot; any other magic is refused.
#[test]
fn restore_reads_memory_bin_v03_v02_and_v01_and_refuses_the_rest() {
    for (name, magic, body) in [
        ("mem3", *boxrec::memfile::MAGIC, memory_records()),
        ("mem2", old_memory_magic(b"02"), memory_records()),
        ("mem1", old_memory_magic(b"01"), memory_plain()),
    ] {
        let f = with_memory(name, &magic, &body);
        let r = restore(&f.0, &mut Counting::default(), None).unwrap();
        assert_eq!(
            (r.snapshot_blocks, r.snapshot_bytes, r.write_failures),
            (1, 4, 0),
            "{name}"
        );
    }
    for (name, magic) in [
        ("memx4", *b"BOXMEM04"),
        ("memx0", [0u8; 8]),
        ("memxnew2", *b"BOXMEM02"),
        ("memxhost", *b"BOXHST03"),
    ] {
        let f = with_memory(name, &magic, &memory_records());
        let err = restore(&f.0, &mut Counting::default(), None).unwrap_err();
        assert_eq!(err.to_string(), "not a Boxon memory snapshot", "{name}");
    }
}

#[test]
fn restore_binary_reads_memory_bin_of_both_magics() {
    let bin = env!("CARGO_BIN_EXE_boxrec-restore");
    for (name, magic) in [
        ("membin3", *boxrec::memfile::MAGIC),
        ("membin2", old_memory_magic(b"02")),
    ] {
        let f = with_memory(name, &magic, &memory_records());
        let out = run(bin, &f, &["--dry"]);
        assert!(
            out.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("snapshot (memory.bin): 1 blocks"),
            "{name}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
}

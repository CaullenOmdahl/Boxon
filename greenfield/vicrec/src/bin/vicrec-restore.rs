//! `vicrec-restore <folder> [--upto N] [--hold]`: rebuilds the title memory
//! at the recorded addresses in this process and reports.
//! `--upto N`: apply events up to the N-th present (0 = window start; the
//! default is the start of the last present's window). `--hold` keeps the
//! process alive (for inspecting `/proc/<pid>/maps`).
use std::path::PathBuf;
use vicrec::restore::{AnonMmap, Clip, Counting, MemoryBackend, restore};

fn main() -> std::io::Result<()> {
    let mut folder = None;
    let mut upto = None;
    let mut hold = false;
    let mut dry = false;
    let mut window: Option<(u64, u64)> = None;
    let mut a = std::env::args().skip(1);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--upto" => upto = a.next().and_then(|v| v.parse().ok()),
            "--hold" => hold = true,
            "--dry" => dry = true,
            "--window" => {
                let v = a.next().unwrap_or_default();
                let h = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok();
                window = v.split_once("..").and_then(|(s, e)| Some((h(s)?, h(e)?)));
            }
            _ => folder = Some(PathBuf::from(x)),
        }
    }
    let folder = folder.expect("usage: vicrec-restore <folder> [--upto N] [--hold]");
    let t = std::time::Instant::now();
    let mut backend: Box<dyn MemoryBackend> = if dry { Box::new(Counting::default()) } else { Box::new(AnonMmap::new()) };
    if let Some((start, end)) = window {
        backend = Box::new(Clip { inner: backend, start, end });
    }
    let r = restore(&folder, backend.as_mut(), upto)?;
    let mib = |b: u64| format!("{:.1} MiB", b as f64 / 1048576.0);
    println!("restored {} in {:.1} s", folder.display(), t.elapsed().as_secs_f64());
    println!("regions: {} requested (merged T spans), {} reserved, {} failed", r.regions_requested, r.regions_reserved, r.reserve_failures.len());
    for (s, e, why) in &r.reserve_failures {
        println!("  failed {s:#x}..{e:#x} ({}): {why}", mib(e - s));
    }
    println!("collisions with this process's mappings: {}", r.collisions.len());
    for c in &r.collisions {
        println!("  span {:#x}..{:#x} overlaps {:#x}..{:#x} {}", c.span.0, c.span.1, c.with.start, c.with.end, c.with.name);
    }
    println!("snapshot (memory.bin): {} blocks, {}", r.snapshot_blocks, mib(r.snapshot_bytes));
    println!("events applied: presents {} of {} (upto), MEMORY {} ({}), SAME {} ({})", r.frames_applied, r.frames_in_capture, r.event_memory, mib(r.event_memory_bytes), r.event_same, mib(r.event_same_bytes));
    println!("written outside the listed regions (mapped on demand): {} granules of 64 KiB", r.auto_reserved_granules);
    println!("SAME hash check: {} match, {} mismatch, {} not checkable", r.same_matched, r.same_mismatched, r.same_unverifiable);
    println!("same.bin bytes that do not match their SAME hash: {}", r.same_file_bad);
    for (a, l, f) in &r.first_same_mismatches {
        println!("  SAME mismatch at {a:#x}+{l:#x} (after {f} presents)");
    }
    println!("write failures: {}", r.write_failures);
    for (a, l, why) in &r.first_write_failures {
        println!("  {a:#x}+{l:#x}: {why}");
    }
    println!("distinct bytes written: {} in {} ranges; committed (64 KiB granules): {}", mib(r.written.total()), r.written.len(), mib(r.committed_bytes));
    if hold {
        println!("pid {} holding; ^C to exit", std::process::id());
        loop {
            std::thread::sleep(std::time::Duration::from_secs(3600));
        }
    }
    Ok(())
}

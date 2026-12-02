//! `frame-replay <capture> --present N [--backend stats|log] [--log-limit N]`
//!
//! Walks present N (1-based) of a VICREC02 capture and drives a backend
//! (`stats`: counts and validates; `log`: prints a trace). `--present 0` or
//! `--all` replays the three presents in order.

use frame::addr::AddrIndex;
use frame::replay::Replayer;
use frame::scan::Scan;
use frame::stats::StatsBackend;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut folder = None;
    let (mut present, mut backend, mut limit) = (3u32, "stats".to_owned(), 200usize);
    let mut all = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--present" => present = args.next().and_then(|v| v.parse().ok()).expect("--present N"),
            "--all" => all = true,
            "--backend" => backend = args.next().expect("--backend stats|log"),
            "--log-limit" => limit = args.next().and_then(|v| v.parse().ok()).expect("--log-limit N"),
            "-h" | "--help" => {
                eprintln!("usage: frame-replay <capture> [--present N | --all] [--backend stats|log] [--log-limit N]");
                return;
            }
            p => folder = Some(PathBuf::from(p)),
        }
    }
    let Some(folder) = folder else {
        eprintln!("usage: frame-replay <capture> [--present N | --all] [--backend stats|log] [--log-limit N]");
        std::process::exit(2);
    };
    let t = Instant::now();
    let scan = Scan::open(&folder).unwrap_or_else(|e| {
        eprintln!("scan failed: {e}");
        std::process::exit(1);
    });
    println!("capture {}", folder.display());
    println!(
        "scanned in {:.1} s: {} calls, {} creates, {} gone, {} slot reads, {} presents, {} objects ever made ({} shader containers by content)",
        t.elapsed().as_secs_f64(),
        scan.counts.calls,
        scan.counts.creates,
        scan.counts.gone,
        scan.counts.slot_reads,
        scan.presents.len(),
        scan.objects.by_id.values().map(|v| v.len()).sum::<usize>(),
        scan.objects.shaders.len()
    );
    println!("decode errors: {} calls, {} creates {:?}", scan.counts.call_errors, scan.counts.create_errors, scan.counts.first_errors);
    let t = Instant::now();
    let mut rep = Replayer::new(&scan).unwrap_or_else(|e| {
        eprintln!("memory.bin walk failed: {e}");
        std::process::exit(1);
    });
    println!(
        "memory.bin walked in {:.1} s: snapshot {} MiB in {} ranges; sparse restore holds {} KiB for {} render target/depth handles",
        t.elapsed().as_secs_f64(),
        rep.snapshot_ranges.total() >> 20,
        rep.snapshot_ranges.len(),
        rep.mem.resident_bytes() >> 10,
        scan.target_handles.len()
    );
    let presents: Vec<u32> = if all || present == 0 { (0..scan.presents.len() as u32).collect() } else { vec![present - 1] };
    let last = *presents.last().unwrap();
    if last as usize >= scan.presents.len() {
        eprintln!("the capture has {} presents", scan.presents.len());
        std::process::exit(2);
    }
    let addr = AddrIndex::new(&scan, rep.snapshot_ranges.clone(), last);
    let t = Instant::now();
    match backend.as_str() {
        "stats" => {
            let mut be = StatsBackend::new(&scan, &addr);
            for &p in &presents {
                rep.run(p, &mut be);
            }
            println!("replayed present(s) {:?} in {:.1} s", presents.iter().map(|p| p + 1).collect::<Vec<_>>(), t.elapsed().as_secs_f64());
            let s = &rep.stats;
            println!(
                "replayer: {} device/queue calls forwarded, {} lists replayed ({} list calls), {} executes, {} lists skipped, {} state-pass calls",
                s.calls_forwarded, s.lists_replayed, s.list_calls_replayed, s.executes, s.lists_skipped, s.state_pass_calls
            );
            println!(
                "          {} lists ({} calls) closed in the replayed present and not executed by its end (recorded a frame ahead)",
                s.recorded_not_executed_lists, s.recorded_not_executed_calls
            );
            println!(
                "          {} slot reads ({} writes forwarded), {} targets resolved / {} not, {} objects made known, {} destroyed",
                s.slot_reads, s.slot_writes_forwarded, s.targets_resolved, s.targets_unresolved, s.objects_created, s.objects_destroyed
            );
            println!("slot reads that are no view record, by class: {:?} ({} with the full 32 bytes)", s.raw_by_class, s.raw_with_full);
            println!("slot reads by class:");
            for (k, v) in &s.slots_by_class {
                println!("  {k:<36} {v}");
            }
            println!("calls by entry:");
            for (k, v) in &s.calls_by_entry {
                println!("  {k:<24} {v}");
            }
            print!("{}", be.report());
            let mut issues = std::mem::take(&mut rep.issues);
            let total_replayer = issues.total();
            issues.merge(std::mem::take(&mut be.issues));
            println!("\nUNRESOLVED ({} total; {} found by the replayer, {} by the backend):", issues.total(), total_replayer, issues.total() - total_replayer);
            if issues.by_cat.is_empty() {
                println!("  none");
            }
            for (k, (n, ex)) in &issues.by_cat {
                println!("  {n:>8}  {k}");
                for e in ex.iter().filter(|e| !e.is_empty()) {
                    println!("            e.g. {e}");
                }
            }
        }
        "log" => {
            let out = std::io::stdout();
            let mut be = frame::logb::LogBackend::new(out.lock(), limit);
            for &p in &presents {
                rep.run(p, &mut be);
            }
            println!("{} trace lines", be.lines);
        }
        other => {
            eprintln!("unknown backend {other}");
            std::process::exit(2);
        }
    }
}

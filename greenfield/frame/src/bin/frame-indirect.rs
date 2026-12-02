//! `frame-indirect <capture> --present N`: signatures, the indirect calls of
//! a present, their argument records (where restored or recorded) and the
//! state changes between them.

use frame::addr::AddrIndex;
use frame::indirect::*;
use frame::memrestore::{Probe, restore_probes};
use frame::replay::Replayer;
use frame::scan::Scan;
use std::collections::{BTreeMap, BTreeSet};

fn pct(a: usize, b: usize) -> String {
    format!("{a} of {b} ({:.0}%)", 100.0 * a as f64 / b.max(1) as f64)
}

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut folder, mut present) = (None, 3u32);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--present" => present = a.next().unwrap().parse().unwrap(),
            p => folder = Some(std::path::PathBuf::from(p)),
        }
    }
    let scan = Scan::open(&folder.expect("usage: frame-indirect <capture> [--present N]")).unwrap();
    println!("SIGNATURES ({}):", signatures(&scan).len());
    for s in signatures(&scan) {
        println!("  {:#x}: stride {} bytes, argument types {:?} -> {:?}, root signature {:#x}", s.id, s.stride, s.types, s.kinds, s.root);
    }
    let mut rep = Replayer::new(&scan).unwrap();
    let addr = AddrIndex::new(&scan, rep.snapshot_ranges.clone(), present - 1);
    let mut log = IndirectLog::new(&scan);
    rep.run(present - 1, &mut log);
    let calls = log.calls;
    println!("\npresent {present}: {} ExecuteIndirect calls ({} raster, {} compute)", calls.len(), calls.iter().filter(|c| c.raster).count(), calls.iter().filter(|c| !c.raster).count());
    let mut by: BTreeMap<(u64, bool), usize> = BTreeMap::new();
    for c in &calls {
        *by.entry((c.signature, c.raster)).or_default() += 1;
    }
    println!("by signature and pipeline type:");
    for ((sig, raster), n) in &by {
        let c = calls.iter().find(|c| c.signature == *sig && c.raster == *raster).unwrap();
        println!("  sig {sig:#x} {:?} stride {} {}: {n} calls", c.kind, c.stride, if *raster { "raster pipelines" } else { "compute pipelines" });
    }
    let mut maxes: BTreeMap<u32, usize> = BTreeMap::new();
    let mut counted = 0;
    for c in &calls {
        *maxes.entry(c.max).or_default() += 1;
        counted += usize::from(c.count != 0);
    }
    println!("max_count values: {maxes:?}; calls with a count buffer: {counted}");
    // Walking: consecutive calls of one args buffer, offset advancing by one record.
    let mut walk = 0;
    let mut steps: BTreeMap<i64, usize> = BTreeMap::new();
    let mut last: BTreeMap<u64, u64> = BTreeMap::new();
    for c in &calls {
        if let Some(&p) = last.get(&c.args) {
            let d = c.args_offset as i64 - p as i64;
            *steps.entry(d.clamp(-1, 4096)).or_default() += 1;
            walk += usize::from(d == i64::from(c.stride));
        }
        last.insert(c.args, c.args_offset);
    }
    println!("args buffers: {} distinct; consecutive calls on a buffer whose offset advances by exactly one record: {walk}; offset steps (clamped) {:?}", last.len(), steps.iter().take(8).collect::<Vec<_>>());
    println!("pipelines: {} distinct; calls whose pipeline changed since the previous indirect call: {}", calls.iter().map(|c| c.pipeline).collect::<BTreeSet<_>>().len(), calls.iter().filter(|c| c.changes.pipeline > 0).count());
    for (name, raster) in [("raster", true), ("compute", false)] {
        let cs: Vec<&IndirectCall> = calls.iter().filter(|c| c.raster == raster).collect();
        let f = |g: fn(&frame::indirect::StateChanges) -> u32| cs.iter().filter(|c| g(&c.changes) > 0).count();
        println!("state changed between consecutive {name} indirect calls (n={}): pipeline {}, root constants {}, tables {}, root views {}, vertex/index {}, targets {}", cs.len(), pct(f(|s| s.pipeline), cs.len()), pct(f(|s| s.constants), cs.len()), pct(f(|s| s.tables), cs.len()), pct(f(|s| s.views), cs.len()), pct(f(|s| s.vertex_index), cs.len()), pct(f(|s| s.targets), cs.len()));
        let avg = |g: fn(&frame::indirect::StateChanges) -> u32| cs.iter().map(|c| g(&c.changes) as f64).sum::<f64>() / cs.len().max(1) as f64;
        println!("  mean per call: constants {:.1} tables {:.1} views {:.1}", avg(|s| s.constants), avg(|s| s.tables), avg(|s| s.views));
    }
    // Argument records at call time.
    let probes: Vec<Probe> = calls.iter().filter_map(|c| c.args_address.map(|a| Probe { seq: c.seq, addr: a, len: u64::from(c.stride.max(4)) * u64::from(c.max.max(1)).min(4096) })).collect();
    let idx: Vec<usize> = calls.iter().enumerate().filter(|(_, c)| c.args_address.is_some()).map(|(i, _)| i).collect();
    let data = restore_probes(&scan, &probes).unwrap();
    println!("\nARGUMENT RECORDS at call time (title memory: memory.bin + MEMORY/SAME events; GPU writes are not recorded):");
    println!("  calls with an argument address: {}", pct(idx.len(), calls.len()));
    let mut recorded = 0;
    let mut nonzero = 0;
    let mut sane = 0;
    let mut garbage = 0;
    let mut vals: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (k, &i) in idx.iter().enumerate() {
        let c = &calls[i];
        let p = &probes[k];
        let rec = addr.is_restored(p.addr, p.len);
        recorded += usize::from(rec);
        let Some(bytes) = &data[k] else { continue };
        let Some(r) = Record::parse(c.kind, bytes) else { continue };
        let (is_zero, big, v): (bool, bool, Vec<u64>) = match r {
            Record::Draw { vertices, instances, .. } => (vertices == 0 || instances == 0, vertices >= 1 << 23 || instances > 1 << 24, vec![u64::from(vertices), u64::from(instances)]),
            Record::DrawIndexed { indices, instances, .. } => (indices == 0 || instances == 0, indices >= 1 << 23 || instances > 1 << 24, vec![u64::from(indices), u64::from(instances)]),
            Record::Groups { x, y, z } => (x == 0 || y == 0 || z == 0, x > 65535 || y > 65535 || z > 65535, vec![u64::from(x), u64::from(y), u64::from(z)]),
        };
        if !is_zero {
            nonzero += 1;
            if big {
                garbage += 1;
            } else {
                sane += 1;
                vals.entry(format!("{:?} {}", c.kind, c.raster)).or_default().extend(v);
            }
        }
    }
    println!("  argument memory recorded (in the snapshot or a MEMORY/SAME block): {}", pct(recorded, idx.len()));
    println!("  first record non-empty: {} ; plausible {} ; implausible (huge / all ones, a slot the title has not filled): {}", pct(nonzero, idx.len()), sane, garbage);
    for (k, v) in &mut vals {
        v.sort();
        let med = v[v.len() / 2];
        println!("  {k}: first-record values median {med}, max {}, over {} numbers", v[v.len() - 1], v.len());
    }
}

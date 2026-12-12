//! Summary of a capture folder: `boxrec-stat <folder> [--all-ranges]`.
use boxrec::event::{Entry, Parsed, Reader};
use boxrec::pipeline;
use boxrec::regions;
use boxrec::restore::RangeSet;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

fn mib(b: u64) -> String {
    format!("{:.1} MiB", b as f64 / 1048576.0)
}

#[derive(Default)]
struct Present {
    calls: u64,
    draws: u64,
    draws_indexed: u64,
    dispatches: u64,
    mesh: u64,
    indirect: u64,
    executes: u64,
    mem_events: u64,
    mem_bytes: u64,
    frame: u64,
}

fn name(n: u16) -> String {
    Entry::from_u16(n).map_or(format!("#{n}"), |e| format!("{e:?}"))
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let folder = PathBuf::from(args.next().expect("usage: boxrec-stat <folder> [--all-ranges]"));
    let all = args.any(|a| a == "--all-ranges");
    let regs = regions::load(&folder.join("regions.txt")).unwrap_or_default();

    let mut kinds: BTreeMap<u8, (u64, u64)> = BTreeMap::new();
    let mut calls: HashMap<u16, u64> = HashMap::new();
    let mut creates_before: HashMap<u16, u64> = HashMap::new();
    let mut creates_in: HashMap<u16, u64> = HashMap::new();
    let mut gone = 0u64;
    let mut started = false;
    let mut presents = vec![Present::default()];
    let mut start_frame = 0;
    let mut touched = RangeSet::default();
    let (mut slot_events, mut slot_bytes, mut block_events, mut block_bytes) = (0u64, 0u64, 0u64, 0u64);
    let (mut same_events, mut same_bytes) = (0u64, 0u64);
    let mut by_kind: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut by_region: BTreeMap<(u64, u64, String), u64> = BTreeMap::new();
    let mut outside: BTreeMap<u64, u64> = BTreeMap::new();
    // Pipelines.
    let (mut pipelines, mut with_gfx, mut gfx_bytes, mut containers, mut container_bytes) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut unique: HashSet<String> = HashSet::new();
    let mut unique_bytes = 0u64;
    let mut by_stage: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut combos: BTreeMap<String, u64> = BTreeMap::new();
    let mut bad_pipelines = 0u64;
    let (mut min_seq, mut max_seq) = (u64::MAX, 0u64);

    let mut touch = |addr: u64, len: u64, p: &mut Present| {
        p.mem_events += 1;
        p.mem_bytes += len;
        touched.insert(addr, addr + len);
        match regs.title.iter().find(|r| addr >= r.base && addr < r.base + r.size) {
            Some(reg) => {
                let k = by_kind.entry(reg.kind.clone()).or_default();
                k.0 += 1;
                k.1 += len;
                *by_region.entry((reg.base, reg.size, reg.kind.clone())).or_default() += len;
            }
            None => {
                let k = by_kind.entry("(outside T regions)".into()).or_default();
                k.0 += 1;
                k.1 += len;
                *outside.entry(addr & !0xfffff).or_default() += len;
            }
        }
    };
    let mut r = Reader::open(&folder.join("events.bin"))?;
    let format = r.format;
    r.for_each(|e| {
        let k = kinds.entry(e.kind).or_default();
        k.0 += 1;
        k.1 += e.payload.len() as u64;
        min_seq = min_seq.min(e.seq);
        max_seq = max_seq.max(e.seq);
        let cur = presents.len() - 1;
        match e.parse() {
            Parsed::Call { entry, .. } => {
                *calls.entry(entry).or_default() += 1;
                let p = &mut presents[cur];
                p.calls += 1;
                match Entry::from_u16(entry) {
                    Some(Entry::Draw) => p.draws += 1,
                    Some(Entry::DrawIndexed) => p.draws_indexed += 1,
                    Some(Entry::Dispatch | Entry::DispatchX) => p.dispatches += 1,
                    Some(Entry::DispatchMesh | Entry::DispatchMeshX) => p.mesh += 1,
                    Some(Entry::ExecuteIndirect) => p.indirect += 1,
                    Some(Entry::Execute) => p.executes += 1,
                    _ => {}
                }
            }
            Parsed::Create { entry, args, .. } => {
                *(if started { &mut creates_in } else { &mut creates_before }).entry(entry).or_default() += 1;
                if entry == Entry::CreatePipeline as u16 {
                    pipelines += 1;
                    match pipeline::parse(args) {
                        Some(d) => {
                            if let Some(g) = d.graphics {
                                with_gfx += 1;
                                gfx_bytes += g.len() as u64;
                            }
                            let mut combo: Vec<&str> = d.shaders.iter().map(|s| s.0).collect();
                            combo.sort();
                            *combos.entry(combo.join("+")).or_default() += 1;
                            for (stage, code) in d.shaders {
                                containers += 1;
                                container_bytes += code.len() as u64;
                                let s = by_stage.entry(stage.to_owned()).or_default();
                                s.0 += 1;
                                s.1 += code.len() as u64;
                                if unique.insert(pipeline::hash_hex(code)) {
                                    unique_bytes += code.len() as u64;
                                }
                            }
                        }
                        None => bad_pipelines += 1,
                    }
                }
            }
            Parsed::Gone(_) => gone += 1,
            Parsed::Start { frame, .. } => {
                started = true;
                start_frame = frame;
            }
            Parsed::Frame(f) => {
                presents[cur].frame = f;
                presents.push(Present::default());
            }
            Parsed::Memory { addr, data } => {
                if e.payload.len() == 20 {
                    slot_events += 1;
                    slot_bytes += data.len() as u64;
                } else {
                    block_events += 1;
                    block_bytes += data.len() as u64;
                }
                touch(addr, data.len() as u64, &mut presents[cur]);
            }
            Parsed::Same { addr, len, .. } => {
                same_events += 1;
                same_bytes += len as u64;
                touch(addr, len as u64, &mut presents[cur]);
            }
            _ => {}
        }
        true
    })?;

    let kname = |k: u8| match k {
        1 => "CALL",
        2 => "FRAME",
        3 => "START",
        4 => "END",
        5 => "CREATE",
        6 => "GONE",
        7 => "MEMORY",
        8 => "SAME",
        _ => "?",
    };
    println!("== {} ==", folder.display());
    println!("events.bin format: {:02}", format.number());
    println!("events by kind (count, payload bytes):");
    for (k, (n, b)) in &kinds {
        println!("  {:<7}{n:>10}  {}", kname(*k), mib(*b));
    }
    println!("sequence numbers {min_seq}..{max_seq}; window starts at frame {start_frame}");

    let table = |title: &str, m: &HashMap<u16, u64>| {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        println!("{title} ({} kinds, {} total):", v.len(), v.iter().map(|x| *x.1).sum::<u64>());
        for (n, c) in v {
            println!("  {:>3} {:<24}{c:>9}", n, name(*n));
        }
    };
    table("calls by kind", &calls);
    table("objects created before the window, by kind", &creates_before);
    table("objects created inside the window, by kind", &creates_in);
    println!("objects gone: {gone}");

    println!("pipelines: {pipelines} created ({with_gfx} with a graphics-state blob, {} total; {bad_pipelines} unparsable)", mib(gfx_bytes));
    println!("shader containers: {containers} ({}), unique by content {} ({})", mib(container_bytes), unique.len(), mib(unique_bytes));
    for (s, (n, b)) in &by_stage {
        println!("  stage {s:<14}{n:>8}  {}", mib(*b));
    }
    println!("pipeline shapes (stage combinations):");
    for (c, n) in &combos {
        println!("  {c:<40}{n:>8}");
    }

    println!("per present (calls before each FRAME event; the last row is after the last present):");
    println!("  {:>3} {:>6} {:>9} {:>6} {:>8} {:>7} {:>5} {:>9} {:>9} {:>10} {:>11}", "#", "frame", "calls", "draws", "drawsIdx", "dispatch", "mesh", "indirect", "executes", "mem events", "mem bytes");
    for (i, p) in presents.iter().enumerate() {
        println!("  {:>3} {:>6} {:>9} {:>6} {:>8} {:>7} {:>5} {:>9} {:>9} {:>10} {:>11}", i + 1, p.frame, p.calls, p.draws, p.draws_indexed, p.dispatches, p.mesh, p.indirect, p.executes, p.mem_events, mib(p.mem_bytes));
    }

    println!("memory-read events: {slot_events} slot reads ({slot_bytes} B), {block_events} blocks ({}), SAME {same_events} ({})", mib(block_bytes), mib(same_bytes));
    println!("union of touched bytes: {} in {} exact ranges", mib(touched.total()), touched.len());
    println!("memory-read bytes by region kind:");
    for (k, (n, b)) in &by_kind {
        println!("  {k:<22}{n:>9} events  {}", mib(*b));
    }
    let mut regv: Vec<_> = by_region.iter().collect();
    regv.sort_by(|a, b| b.1.cmp(a.1));
    println!("memory-read bytes by title region (top {}):", if all { regv.len() } else { 25.min(regv.len()) });
    for ((base, size, kind), b) in regv.iter().take(if all { usize::MAX } else { 25 }) {
        println!("  {base:#014x} +{size:#011x} {kind:<16}{}", mib(**b));
    }
    if !outside.is_empty() {
        println!("memory reads outside the T regions (by MiB bucket):");
        for (a, b) in &outside {
            println!("  {a:#014x}  {}", mib(*b));
        }
    }
    // Page-merged ranges (4 KiB), gaps under 64 KiB joined for readability.
    let mut merged = RangeSet::default();
    for (s, e) in touched.iter() {
        merged.insert(s & !0xfff, e.next_multiple_of(0x1000));
    }
    let mut joined: Vec<(u64, u64)> = Vec::new();
    for (s, e) in merged.iter() {
        match joined.last_mut() {
            Some(l) if s - l.1 < 0x10000 => l.1 = e,
            _ => joined.push((s, e)),
        }
    }
    let mut by_size = joined.clone();
    by_size.sort_by_key(|r| std::cmp::Reverse(r.1 - r.0));
    println!("touched ranges (4 KiB pages, gaps < 64 KiB joined): {} ranges, {} spanned", joined.len(), mib(joined.iter().map(|r| r.1 - r.0).sum()));
    let shown: Vec<_> = if all { joined.clone() } else { { let mut s = by_size.iter().take(40).copied().collect::<Vec<_>>(); s.sort(); s } };
    if !all {
        println!("  (largest 40; --all-ranges for every one)");
    }
    for (s, e) in shown {
        let kind = regs.kind_of(s).map_or("-", |r| r.kind.as_str());
        println!("  {s:#014x}..{e:#014x}  {:>12}  {kind}", mib(e - s));
    }
    Ok(())
}

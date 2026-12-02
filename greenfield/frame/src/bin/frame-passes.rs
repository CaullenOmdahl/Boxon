//! `frame-passes <capture> --present N [--dot FILE] [--top K]`
//!
//! Cuts the lists executed in present N into passes (raster / compute / copy
//! / clear), prints their dependencies, a suggested widening sequence, the
//! first geometry pass and textures whose `host.bin` window-start contents
//! can serve as a reference for what a pass writes.

use frame::addr::AddrIndex;
use frame::passes::*;
use frame::replay::Replayer;
use frame::scan::Scan;
use frame::texture::TexKey;
use std::collections::BTreeMap;

fn main() {
    let mut a = std::env::args().skip(1);
    let (mut folder, mut present, mut dot_path, mut top) = (None, 3u32, None, 20usize);
    while let Some(x) = a.next() {
        match x.as_str() {
            "--present" => present = a.next().unwrap().parse().unwrap(),
            "--dot" => dot_path = Some(a.next().unwrap()),
            "--top" => top = a.next().unwrap().parse().unwrap(),
            p => folder = Some(std::path::PathBuf::from(p)),
        }
    }
    let folder = folder.expect("usage: frame-passes <capture> [--present N] [--dot FILE] [--top K]");
    let scan = Scan::open(&folder).unwrap();
    let mut rep = Replayer::new(&scan).unwrap();
    let addr = AddrIndex::new(&scan, rep.snapshot_ranges.clone(), present - 1);
    let mut b = PassBuilder::new(&scan, &addr);
    rep.run(present - 1, &mut b);
    let placed = b.placed.clone();
    let g = Graph::build(b, &rep.textures);
    let tex = &rep.textures;
    let name = |r: Res| -> String {
        let info = match r {
            Res::Obj(id) => tex.get(&TexKey::Object(id)),
            Res::Placed(_) => placed.get(&r).and_then(|k| tex.get(k)),
            Res::Mem(_) => None,
        };
        match (r, info) {
            (Res::Obj(id), Some(t)) => format!("tex {id:#x} {}x{} f{}", t.width, t.height, t.format),
            (Res::Obj(id), None) => match scan.objects.latest(id).map(|o| &o.kind) {
                Some(frame::objects::Kind::Resource(ri)) => format!("buf {id:#x} {}B", ri.size),
                _ => format!("obj {id:#x}"),
            },
            (Res::Placed(a), Some(t)) => format!("placed {a:#x} {}x{} f{}", t.width, t.height, t.format),
            (Res::Placed(a), None) => format!("placed {a:#x}"),
            (Res::Mem(a), _) => format!("mem {a:#x}"),
        }
    };
    let mut by_kind: BTreeMap<&str, (usize, u32, u32, u32)> = BTreeMap::new();
    for p in &g.passes {
        let e = by_kind.entry(p.kind.name()).or_default();
        e.0 += 1;
        e.1 += p.draws;
        e.2 += p.dispatches + p.indirects;
        e.3 += p.copies + p.clears;
    }
    let lists: std::collections::BTreeSet<u64> = g.passes.iter().map(|p| p.list).collect();
    println!("present {present}: {} passes in {} lists, {} queue executes", g.passes.len(), lists.len(), g.passes.iter().map(|p| p.submit).max().map_or(0, |m| m + 1));
    for (k, (n, d, c, o)) in &by_kind {
        println!("  {k:8} {n:4} passes  draws {d:5}  dispatch+indirect {c:5}  copies+clears {o:4}");
    }
    let bindless: u32 = g.passes.iter().map(|p| p.bindless_calls).sum();
    println!("  bindless calls (slot reads > {BINDLESS}, views not counted): {bindless}; passes with a dependency on an earlier pass: {}", g.deps.iter().filter(|d| !d.from.is_empty()).count());
    let ext: BTreeMap<&str, usize> = g.deps.iter().flat_map(|d| d.external.iter()).fold(BTreeMap::new(), |mut m, (_, k)| {
        *m.entry(match k { Input::HostBin => "host.bin", Input::Memory => "memory", Input::None(_) => "none" }).or_default() += 1;
        m
    });
    println!("  external inputs (reads no earlier pass made): {ext:?}");
    println!("  passes the presented image depends on (through drawn edges): {} of {}", g.contributes.iter().filter(|c| **c).count(), g.passes.len());
    println!("\nWIDENING SEQUENCE (top {top}; self-contained first, then passes whose producers are done):");
    println!("{:>3} {:>5} {:7} {:>9} {:>13} {:>5} {:>4} {:>4}  deps / external", "#", "pass", "kind", "list", "calls", "work", "rd", "wr");
    for (rank, &i) in g.order.iter().take(top).enumerate() {
        let p = &g.passes[i];
        let d = &g.deps[i];
        let mut ex: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, k) in &d.external {
            *ex.entry(match k { Input::HostBin => "host", Input::Memory => "mem", Input::None(_) => "NONE" }).or_default() += 1;
        }
        println!(
            "{:>3} {:>5} {:7} {:>9x} {:>6}..{:<6} {:>5} {:>4} {:>4}  from {:?} ext {:?}{}{}",
            rank + 1,
            p.id,
            p.kind.name(),
            p.list,
            p.first_call,
            p.last_call,
            p.draws + p.dispatches + p.indirects + p.copies + p.clears,
            p.reads.len(),
            p.writes.len(),
            d.from.keys().collect::<Vec<_>>(),
            ex,
            if Some(i) == g.first_geometry { "  <== FIRST GEOMETRY" } else if g.contributes[i] { "  (contributes to present)" } else { "" },
            if p.bindless_calls > 0 { "  (bindless)" } else { "" }
        );
        let w: Vec<String> = p.writes.iter().take(3).map(|r| name(*r)).collect();
        let r: Vec<String> = p.reads.iter().take(3).map(|r| name(*r)).collect();
        println!("          writes {w:?}  reads {r:?}  pipelines {}", p.pipelines.len());
    }
    if let Some(i) = g.first_geometry {
        let p = &g.passes[i];
        println!("\nFIRST GEOMETRY PASS: #{i} list {:#x} calls {}..{}: {} draws, {} pipelines", p.list, p.first_call, p.last_call, p.draws, p.pipelines.len());
        println!("  colour targets {:?}\n  depth {:?}", p.targets.iter().map(|r| name(*r)).collect::<Vec<_>>(), p.depth.map(name));
        println!("  after sequence position {}", g.order.iter().position(|&x| x == i).unwrap() + 1);
        let from: Vec<_> = g.deps[i].from.iter().map(|(w, rs)| (*w, rs.len())).collect();
        println!("  depends on passes {from:?}; external inputs {:?}", g.deps[i].external.iter().map(|(r, k)| (name(*r), format!("{k:?}"))).take(6).collect::<Vec<_>>());
    }
    if let Some(t) = g.first_geometry {
        let c = g.closure(t);
        let mut k: BTreeMap<&str, usize> = BTreeMap::new();
        for &i in &c {
            *k.entry(g.passes[i].kind.name()).or_default() += 1;
        }
        println!("\nPATH TO THE FIRST GEOMETRY PASS #{t}: {} passes {k:?}; in order (first {top}):", c.len());
        for &i in c.iter().take(top) {
            let p = &g.passes[i];
            println!("  #{:<4} {:7} L{:x} calls {}..{} work {} from {:?} ext {:?}", i, p.kind.name(), p.list, p.first_call, p.last_call, p.draws + p.dispatches + p.indirects + p.copies + p.clears, g.deps[i].from.keys().collect::<Vec<_>>(), g.deps[i].external.iter().map(|(_, k)| match k { Input::HostBin => "host", Input::Memory => "mem", Input::None(_) => "NONE" }).collect::<Vec<_>>());
        }
    }
    println!("\nREFERENCE PAIRS (host.bin window-start contents of textures that a pass of present {present} writes):");
    println!("  {} textures; presented first, then pure outputs (not read before written), largest first", g.reference.len());
    for r in g.reference.iter().take(30) {
        println!(
            "  {} {:<36} written by passes {:?}{} read after by {:?}{}",
            if r.presented { "PRESENT" } else { "       " },
            name(r.res),
            &r.writers[..r.writers.len().min(4)],
            if r.writers.len() > 4 { "+" } else { "" },
            &r.readers_after[..r.readers_after.len().min(4)],
            if r.read_before_write { "  (read before written: feedback)" } else { "" }
        );
    }
    println!("presented resources: {:?}", g.presented.iter().map(|r| name(*r)).collect::<Vec<_>>());
    if let Some(p) = dot_path {
        std::fs::write(&p, dot(&g)).unwrap();
        println!("\nDOT written to {p}");
    }
}

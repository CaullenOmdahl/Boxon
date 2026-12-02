//! Dumps the decoded calls of one list recording: dumplist <capture> <list hex> <first call idx> <last call idx>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    let list = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let (f, l): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let rep = frame::replay::Replayer::new(&scan).unwrap();
    for i in f..=l {
        let c = scan.log.calls[i];
        if c.this != list { continue; }
        let r = scan.log.decode(&c).unwrap();
        let mut s = format!("{:?}", r.call);
        if s.len() > 300 { s.truncate(300); s.push_str("..."); }
        if let frame::decode::Call::Targets { handles, depth, .. } = &r.call {
            for &h in handles.iter().chain(depth.iter()) {
                let mut b = [0u8; 40];
                if rep.mem.read(h, &mut b) { if let Some(t) = frame::views::TargetRecord::parse(&b) {
                    let d = match scan.objects.latest(t.resource).map(|o| &o.kind) { Some(frame::objects::Kind::Resource(r)) => format!("{:?}", r.desc), _ => "?".into() };
                    s.push_str(&format!("\n      target {h:#x} -> {:#x} {:?} desc {:?} :: {d}", t.resource, t.desc, t.described));
                } }
            }
        }
        println!("[{i}] seq {} slots {} {s}", c.seq, c.slots.1);
        for sr in scan.log.slot_reads(&c).iter().take(6) { println!("      slot {:#x} {:x?} -> {:?}", sr.addr, sr.words, rep.resolver.resolve(sr.addr, sr.words)); }
    }
}

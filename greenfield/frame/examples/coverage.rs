fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    let rep = frame::replay::Replayer::new(&scan).unwrap();
    let idx = frame::addr::AddrIndex::new(&scan, rep.snapshot_ranges.clone(), 2);
    let start = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).unwrap();
    let len: u64 = a[3].parse().unwrap();
    let (mut snap, mut ev, mut none, mut n) = (0, 0, 0, 0);
    let mut p = start & !0xfff;
    while p < start + len {
        let s = idx.snapshot.0.range(..=p).next_back().is_some_and(|(_, &e)| e >= p + 4096);
        let e = idx.events.0.range(..=p).next_back().is_some_and(|(_, &e)| e >= p + 4096);
        if s { snap += 1 } else if e { ev += 1 } else { none += 1 }
        n += 1;
        p += 4096;
    }
    println!("{n} pages: snapshot {snap}, events-only {ev}, neither {none}");
}

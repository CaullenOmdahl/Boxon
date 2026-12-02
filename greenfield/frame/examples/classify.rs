fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scan = frame::scan::Scan::open(std::path::Path::new(&a[1])).unwrap();
    let rep = frame::replay::Replayer::new(&scan).unwrap();
    let idx = frame::addr::AddrIndex::new(&scan, rep.snapshot_ranges.clone(), 2);
    for x in &a[2..] {
        let ad = u64::from_str_radix(x.trim_start_matches("0x"), 16).unwrap();
        println!("{ad:#x}: {:?} snapshot {} events {}", idx.classify(ad, 16, u64::MAX), idx.snapshot.0.range(..=ad).next_back().is_some_and(|(_, &e)| e > ad), idx.events.0.range(..=ad).next_back().is_some_and(|(_, &e)| e > ad));
    }
}

use std::collections::BTreeMap;
use frame::objects::Kind;
fn main() {
    let folder = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let s = frame::scan::Scan::open(&folder).unwrap();
    let t = frame::views::ViewTable::parse(&std::fs::read(folder.join("views.bin")).unwrap()).unwrap();
    let rep = frame::replay::Replayer::new(&s).unwrap();
    let ai = frame::addr::AddrIndex::new(&s, rep.snapshot_ranges.clone(), 2);
    let mut cls: BTreeMap<String, u64> = BTreeMap::new();
    let mut ex = vec![];
    for c in s.log.calls.iter().filter(|c| c.entry == 31 && c.present == 1) {
        for rd in s.log.slot_reads(c) {
            if !matches!(t.resolve(rd.words), frame::views::Resolved::NotAView(x) if x != 0) { continue }
            let inheap = rd.addr >= 0xa9b0000 && rd.addr < 0xa9b0000 + 1245184*32;
            let k = match ai.classify(rd.addr, 12, c.seq) {
                frame::addr::AddrClass::Resource(id) | frame::addr::AddrClass::ResourceEstimate(id) => { let o = s.objects.get(id, c.seq).unwrap(); let Kind::Resource(r) = &o.kind else { unreachable!() }; format!("resource size {} {}", r.size, r.desc.map_or(0, |d| d.dimension)) }
                x => format!("{x:?}") };
            *cls.entry(format!("heap {inheap}: {k}")).or_default() += 1;
            if ex.len() < 4 { ex.push((rd.addr, rd.words)); }
        }
    }
    let mut v: Vec<_> = cls.into_iter().collect(); v.sort_by_key(|x| std::cmp::Reverse(x.1));
    for (k, n) in v.iter().take(12) { println!("{n:6} {k}"); }
    println!("{ex:x?}");
}

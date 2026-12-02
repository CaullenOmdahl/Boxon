//! Classifies root-view addresses that fall in reserved regions with nothing
//! restored: which region, and whether a GPU write earlier in the replay
//! (UAV view, copy destination, Write32/64, CopyMemory, query resolve)
//! covers them.
use frame::addr::{AddrClass, AddrIndex};
use frame::backend::*;
use frame::objects::Kind;
use frame::replay::Replayer;
use frame::views::{Resolved, View};
use std::collections::BTreeMap;

struct B<'a> {
    scan: &'a frame::scan::Scan,
    ai: &'a AddrIndex,
    seq: u64,
    written: BTreeMap<u64, (u64, &'static str)>,
    res: BTreeMap<String, (u64, u64)>,
    examples: Vec<String>,
    seen_pages: std::collections::HashMap<u64, &'static str>,
}
impl B<'_> {
    fn add(&mut self, a: u64, len: u64, why: &'static str) { if a != 0 { let e = self.written.entry(a).or_insert((a, why)); e.0 = e.0.max(a + len.max(1)); } }
    fn res_range(&self, id: u64) -> Option<(u64, u64)> {
        let o = self.scan.objects.get(id, self.seq)?;
        if let Kind::Resource(r) = &o.kind { Some((r.address.or(o.addresses.first().copied())?, r.size)) } else { None }
    }
    fn covered(&self, a: u64) -> Option<&'static str> {
        self.written.range(..=a).rev().take(64).find(|(_, v)| a < v.0).map(|(_, v)| v.1)
    }
}
impl Backend for B<'_> {
    fn tick(&mut self, s: u64) { self.seq = s; }
    fn write_view(&mut self, v: &SlotView) {
        if let Resolved::View(view) = &v.resolved {
            let (a, k) = match view { View::Placed { unordered, .. } => (view.placed_address().unwrap_or(0), if *unordered { "placed UAV page" } else { "placed SRV page" }), View::Constant { address, .. } => (*address, "CBV page"), _ => (0, "") };
            if a != 0 { self.seen_pages.entry(a >> 12).or_insert(k); }
            match view {
            View::Unordered { resource, .. } => { if let Some((a, n)) = self.res_range(*resource) { self.add(a, n, "UAV on resource"); } }
            View::Placed { unordered: true, resource, .. } => { let a = view.placed_address().unwrap_or(0); self.add(a, if resource[0] == 1 { u64::from(resource[4]).max(256) } else { 1 << 20 }, "placed UAV"); }
            _ => {} } }
    }
    fn copy_buffer_region(&mut self, d: Id, off: u64, _s: Id, _so: u64, l: u64) { if let Some((a, _)) = self.res_range(d) { self.add(a + off, l, "copy dst"); } }
    fn copy_resource(&mut self, d: Id, _s: Id) { if let Some((a, n)) = self.res_range(d) { self.add(a, n, "copy dst"); } }
    fn write_value(&mut self, a: u64, _v: u64, bits: u8) { self.add(a, u64::from(bits / 8), "Write32/64"); }
    fn copy_memory(&mut self, d: u64, _s: u64, l: u64, _f: u32) { self.add(d, l, "CopyMemory"); }
    fn resolve_queries(&mut self, _h: Id, _k: u32, _f: u32, c: u32, b: Id, o: u64) { if let Some((a, _)) = self.res_range(b) { self.add(a + o, u64::from(c) * 8, "query resolve"); } }
    fn set_root_view(&mut self, _s: Stage, _slot: u32, a: u64) {
        if a == 0 { return }
        if self.ai.classify(a, 1, self.seq) != AddrClass::RegionOnly { return }
        let r = self.scan.regions.kind_of(a).map_or("none".to_string(), |r| format!("{} {:#x}+{:#x}", r.kind, r.base, r.size));
        let why = self.covered(a).or_else(|| self.seen_pages.get(&(a >> 12)).copied()).unwrap_or("no GPU write or view seen");
        let e = self.res.entry(format!("{r} | {why}")).or_default(); e.0 += 1;
        if self.examples.len() < 5 { self.examples.push(format!("{a:#x}")); }
    }
}
fn main() {
    let folder = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
    let present: u32 = std::env::args().nth(2).map_or(3, |v| v.parse().unwrap()) - 1;
    let s = frame::scan::Scan::open(&folder).unwrap();
    let mut rep = Replayer::new(&s).unwrap();
    let ai = AddrIndex::new(&s, rep.snapshot_ranges.clone(), present);
    let mut b = B { scan: &s, ai: &ai, seq: 0, written: BTreeMap::new(), res: BTreeMap::new(), examples: vec![], seen_pages: Default::default() };
    // earlier presents first so earlier writes count
    for p in 0..=present { rep.run(p, &mut b); }
    let mut tot = 0;
    for (k, v) in &b.res { println!("{:5}  {k}", v.0); tot += v.0; }
    println!("total {tot}; examples {:?}", b.examples);
}
